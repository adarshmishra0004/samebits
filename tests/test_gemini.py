"""Tests for the guarded Gemini client. No test here ever touches the network or the real ledger:
every call goes through httpx.MockTransport and a tmp_path budget."""
from __future__ import annotations

import json
import logging
import os
import pickle
import threading
from pathlib import Path

import httpx
import pytest

from samebits import gemini
from samebits.gemini import (
    Budget, BudgetExceeded, GeminiError, GeminiHTTPError, GuardedGemini, KeyNotFound,
    messages_to_contents, parse_response, redact, resolve_key, sanitize_schema, tools_to_declarations,
)

FAKE_KEY = "AIza" + "SyTESTONLY0000000000000000000000000"   # not a real key
MSGS = [{"role": "system", "content": "You are a customer."}, {"role": "user", "content": "Hello, how can I help?"}]


def ok_body(text="hi", tin=100, tout=20, **extra):
    d = {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
         "usageMetadata": {"promptTokenCount": tin, "candidatesTokenCount": tout, "totalTokenCount": tin + tout}}
    d.update(extra)
    return d


class Net:
    """httpx transport that records requests and replays scripted responses."""

    def __init__(self, *responses):
        self.requests: list[httpx.Request] = []
        self.responses = list(responses) or [httpx.Response(200, json=ok_body())]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        r = self.responses[min(len(self.requests) - 1, len(self.responses) - 1)]
        return r

    @property
    def transport(self):
        return httpx.MockTransport(self)


def make_budget(tmp_path: Path, **over) -> Budget:
    raw = {"provider": "gemini", "model": "gemini-test-1", "temperature": 0, "max_output_tokens": 512,
           "thinking_level": "minimal",
           "caps_usd": {"dev_smoke": 0.25, "pilot": 2.0, "main": None},
           "pricing_usd_per_million_tokens": {"input": 0.30, "output": 2.50},
           "cache": {"dir": "cache/gemini", "reuse_across_configs": True}, "ledger": "runs/api_ledger.jsonl"}
    raw.update(over)
    return Budget.from_dict(raw, root=tmp_path)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for v in ("SAMEBITS_SIM", "SAMEBITS_API_PHASE", "GEMINI_API_KEY", "SAMEBITS_ROOT"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)


def real(tmp_path, net: Net, phase="dev_smoke", **kw) -> GuardedGemini:
    budget = kw.pop("budget", None) or make_budget(tmp_path)
    return GuardedGemini(budget, mode="gemini", phase=phase, root=tmp_path, transport=net.transport,
                         retry_sleep=0, **kw)


def ledger(tmp_path) -> list[dict]:
    p = tmp_path / "runs" / "api_ledger.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


# ------------------------------------------------------------------ mode handling
def test_default_mode_is_mock_and_makes_no_network_call(tmp_path):
    def boom(request):
        raise AssertionError("network must not be touched in mock mode")

    g = GuardedGemini(make_budget(tmp_path), root=tmp_path, transport=httpx.MockTransport(boom))
    assert g.mode == "mock"
    r = g.generate(MSGS)
    assert r.mock and r.cost_usd == 0.0
    assert g.stats.calls == 1 and g.stats.real_calls == 0
    assert not (tmp_path / "runs").exists() and not (tmp_path / "cache").exists()   # mock writes nothing


def test_mock_env_var_and_custom_responder(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMEBITS_SIM", "mock")
    g = GuardedGemini(make_budget(tmp_path), root=tmp_path,
                      mock_responder=lambda m, t: {"text": f"saw {len(m)} messages", "tool_calls": []})
    assert g.generate(MSGS).text == "saw 2 messages"


def test_scripted_mock_user_ends_with_stop_token():
    sys_msg = {"role": "system", "content": "rules <scenario>Domain: retail\nReason for call: Cancel order #W1\n\nKnown info: x</scenario>"}
    out = [gemini.scripted_user_reply([sys_msg] + [{"role": "assistant", "content": "a"}] * n)["text"] for n in range(6)]
    assert out[0] == "Cancel order #W1"
    assert out[1] == "Yes, please go ahead."
    assert out[-1] == "###STOP###"


def test_real_mode_requires_a_valid_phase(tmp_path):
    with pytest.raises(GeminiError, match="SAMEBITS_API_PHASE"):
        GuardedGemini(make_budget(tmp_path), mode="gemini", root=tmp_path)
    with pytest.raises(GeminiError, match="SAMEBITS_API_PHASE"):
        GuardedGemini(make_budget(tmp_path), mode="gemini", phase="whatever", root=tmp_path)


def test_unknown_mode_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMEBITS_SIM", "yolo")
    with pytest.raises(GeminiError):
        GuardedGemini(make_budget(tmp_path), root=tmp_path)


def test_floating_alias_rejected(tmp_path):
    with pytest.raises(GeminiError, match="pin"):
        make_budget(tmp_path, model="gemini-flash-latest")


# ------------------------------------------------------------------ the cap
def test_cap_refuses_a_call_and_sends_nothing(tmp_path):
    net = Net()
    g = real(tmp_path, net, budget=make_budget(tmp_path, caps_usd={"dev_smoke": 0.000001}))
    with pytest.raises(BudgetExceeded, match="would cross"):
        g.generate(MSGS)
    assert net.requests == []
    assert ledger(tmp_path) == []


def test_cap_counts_prior_spend_in_the_ledger(tmp_path):
    (tmp_path / "runs").mkdir()
    # $0.2499 already spent (by any phase): the worst case of one more call no longer fits under $0.25
    (tmp_path / "runs" / "api_ledger.jsonl").write_text(
        json.dumps({"phase": "pilot", "cost_usd": 0.2499, "cache_hit": False}) + "\n")
    net = Net()
    g = real(tmp_path, net)
    with pytest.raises(BudgetExceeded):
        g.generate(MSGS)
    assert net.requests == []


def test_cache_hits_in_the_ledger_do_not_count_as_spend(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "api_ledger.jsonl").write_text(
        json.dumps({"phase": "pilot", "cost_usd": 0.0, "cache_hit": True, "tokens_in": 10 ** 9}) + "\n")
    net = Net()
    assert real(tmp_path, net).generate(MSGS).text == "hi"


def test_null_cap_and_null_pricing_refuse_real_calls(tmp_path):
    net = Net()
    with pytest.raises(BudgetExceeded, match="no cap"):
        real(tmp_path, net, phase="main").generate(MSGS)
    nopr = make_budget(tmp_path, pricing_usd_per_million_tokens={"input": None, "output": None})
    with pytest.raises(BudgetExceeded, match="pricing"):
        real(tmp_path, net, budget=nopr).generate(MSGS)
    assert net.requests == []


def test_cap_cannot_be_crossed_by_concurrent_callers(tmp_path):
    """Five threads race for a cap that fits ~2 worst-case calls; the lock serialises check+call+ledger."""
    net = Net(httpx.Response(200, json=ok_body(tin=10, tout=2000)))   # each real call costs ~ $0.005
    b = make_budget(tmp_path, caps_usd={"dev_smoke": 0.0075}, max_output_tokens=1000)   # worst case ~ $0.005/call
    g = real(tmp_path, net, budget=b)
    results: list[str] = []

    def work(i):
        try:
            g.generate([{"role": "user", "content": f"distinct prompt {i}"}])
            results.append("ok")
        except BudgetExceeded:
            results.append("refused")

    ts = [threading.Thread(target=work, args=(i,)) for i in range(5)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert results.count("ok") == len(net.requests) == 1
    assert results.count("refused") == 4
    assert sum(r["cost_usd"] for r in ledger(tmp_path)) <= 0.0075


# ------------------------------------------------------------------ cache + ledger
def test_cache_hit_makes_no_call_and_is_free(tmp_path):
    net = Net()
    g = real(tmp_path, net)
    first = g.generate(MSGS)
    assert not first.cache_hit and first.cost_usd > 0
    second = g.generate(MSGS)
    assert second.cache_hit and second.text == first.text and second.cost_usd == 0.0
    assert len(net.requests) == 1
    assert g.stats.cache_hits == 1 and g.stats.real_calls == 1
    # a brand-new client (another process / config) hits the same on-disk cache
    g2 = real(tmp_path, net)
    assert g2.generate(MSGS).cache_hit and len(net.requests) == 1


def test_cache_key_depends_on_model_params_messages_and_tools(tmp_path):
    net = Net()
    real(tmp_path, net).generate(MSGS)
    real(tmp_path, net).generate(MSGS + [{"role": "user", "content": "more"}])
    real(tmp_path, net, budget=make_budget(tmp_path, model="gemini-test-2")).generate(MSGS)
    real(tmp_path, net, budget=make_budget(tmp_path, max_output_tokens=256)).generate(MSGS)
    real(tmp_path, net).generate(MSGS, tools=[{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}])
    assert len(net.requests) == 5


def test_cache_can_be_disabled(tmp_path):
    net = Net()
    b = make_budget(tmp_path, cache={"dir": "cache/gemini", "reuse_across_configs": False})
    g = real(tmp_path, net, budget=b)
    g.generate(MSGS)
    g.generate(MSGS)
    assert len(net.requests) == 2


def test_ledger_is_appended_for_calls_and_cache_hits(tmp_path):
    net = Net(httpx.Response(200, json=ok_body(tin=1000, tout=100)))
    g = real(tmp_path, net)
    g.generate(MSGS)
    g.generate(MSGS)
    a, b = ledger(tmp_path)
    assert a["phase"] == "dev_smoke" and a["model"] == "gemini-test-1"
    assert a["tokens_in"] == 1000 and a["tokens_out"] == 100 and a["cache_hit"] is False
    assert a["cost_usd"] == pytest.approx((1000 * 0.30 + 100 * 2.50) / 1e6)
    assert a["worst_case_usd"] >= a["cost_usd"]
    assert b["cache_hit"] is True and b["cost_usd"] == 0.0
    assert g.spend_usd() == pytest.approx(a["cost_usd"])


def test_thinking_tokens_are_billed_as_output(tmp_path):
    body = ok_body(tin=100, tout=10)
    body["usageMetadata"]["thoughtsTokenCount"] = 40
    g = real(tmp_path, Net(httpx.Response(200, json=body)))
    r = g.generate(MSGS)
    assert r.tokens_out == 50


# ------------------------------------------------------------------ the key
def test_key_goes_in_the_header_only(tmp_path):
    net = Net()
    real(tmp_path, net).generate(MSGS)
    req = net.requests[0]
    assert req.headers["x-goog-api-key"] == FAKE_KEY
    assert FAKE_KEY not in str(req.url) and "key=" not in str(req.url)
    assert FAKE_KEY not in req.content.decode()
    assert req.url.path.endswith("/models/gemini-test-1:generateContent")


def test_key_never_leaks_into_files_logs_repr_or_pickle(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    net = Net()
    g = real(tmp_path, net)
    g.generate(MSGS)
    for p in tmp_path.rglob("*"):
        if p.is_file():
            assert FAKE_KEY not in p.read_text(errors="ignore"), p
    assert FAKE_KEY not in caplog.text
    assert FAKE_KEY not in repr(g) and FAKE_KEY not in str(g.stats)
    plain = GuardedGemini(make_budget(tmp_path), mode="gemini", phase="dev_smoke", root=tmp_path)  # no test transport
    assert plain._get_key() == FAKE_KEY            # the key is loaded ...
    assert FAKE_KEY.encode() not in pickle.dumps(plain)   # ... but never survives pickling


@pytest.mark.parametrize("status", [400, 401, 403, 404, 500])
def test_key_never_appears_in_exceptions_even_if_the_server_echoes_it(tmp_path, caplog, status):
    caplog.set_level(logging.DEBUG)
    net = Net(httpx.Response(status, text=f"bad key {FAKE_KEY} for request"))
    g = real(tmp_path, net, max_retries=0)
    with pytest.raises(GeminiHTTPError) as ei:
        g.generate(MSGS)
    assert FAKE_KEY not in str(ei.value) and "***" in str(ei.value)
    assert FAKE_KEY not in repr(ei.value) and FAKE_KEY not in caplog.text
    assert ledger(tmp_path) == []          # a failed call is not billed and writes no ledger line


def test_key_never_appears_in_network_errors(tmp_path):
    def boom(request):
        raise httpx.ConnectError(f"cannot reach host with {FAKE_KEY}")

    g = GuardedGemini(make_budget(tmp_path), mode="gemini", phase="dev_smoke", root=tmp_path,
                      transport=httpx.MockTransport(boom), retry_sleep=0, max_retries=1)
    with pytest.raises(GeminiError) as ei:
        g.generate(MSGS)
    assert FAKE_KEY not in str(ei.value) and FAKE_KEY not in repr(ei.value)
    assert ei.value.__cause__ is None and ei.value.__suppress_context__


def test_redact_helper():
    assert FAKE_KEY not in redact(f"x {FAKE_KEY} y", FAKE_KEY)
    assert "AIza" not in redact("leak AIza" + "SyABCDEFGHIJKLMNOPQRSTUVWXYZ012345 here", None)


def test_env_key_wins_over_env_local(tmp_path, monkeypatch):
    (tmp_path / ".env.local").write_text("SAMEBITS_GEMINI_ENV_FILE=/nonexistent\nSAMEBITS_GEMINI_KEY_VAR=X\n")
    assert resolve_key(tmp_path) == FAKE_KEY


def test_key_resolved_through_env_local_pointer(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    keyfile = tmp_path / "elsewhere.env"
    keyfile.write_text("# comment\nOTHER_SECRET=nope\nexport MY_VAR='from-file-key'  \n")
    (tmp_path / ".env.local").write_text(f"SAMEBITS_GEMINI_ENV_FILE={keyfile}\nSAMEBITS_GEMINI_KEY_VAR=MY_VAR\n")
    assert resolve_key(tmp_path) == "from-file-key"


@pytest.mark.parametrize("local", [None, "SAMEBITS_GEMINI_ENV_FILE=/nope\nSAMEBITS_GEMINI_KEY_VAR=V\n", "A=1\n"])
def test_missing_key_gives_clear_error_without_secrets(tmp_path, monkeypatch, local):
    monkeypatch.delenv("GEMINI_API_KEY")
    if local is not None:
        (tmp_path / ".env.local").write_text(local)
    with pytest.raises(KeyNotFound):
        resolve_key(tmp_path)


def test_key_variable_missing_from_the_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    keyfile = tmp_path / "k.env"
    keyfile.write_text("SOMETHING_ELSE=abc\n")
    (tmp_path / ".env.local").write_text(f"SAMEBITS_GEMINI_ENV_FILE={keyfile}\nSAMEBITS_GEMINI_KEY_VAR=WANTED\n")
    with pytest.raises(KeyNotFound, match="WANTED"):
        resolve_key(tmp_path)


def test_key_is_not_read_in_mock_mode(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    g = GuardedGemini(make_budget(tmp_path), mode="mock", root=tmp_path)
    g.generate(MSGS)
    assert g._key is None


# ------------------------------------------------------------------ transport behaviour
def test_retries_transient_errors_only_then_succeeds(tmp_path):
    net = Net(httpx.Response(503, text="busy"), httpx.Response(200, json=ok_body("later")))
    r = real(tmp_path, net).generate(MSGS)
    assert r.text == "later" and len(net.requests) == 2 and len(ledger(tmp_path)) == 1


def test_permanent_errors_are_not_retried(tmp_path):
    net = Net(httpx.Response(404, text="no such model"))
    with pytest.raises(GeminiHTTPError) as ei:
        real(tmp_path, net).generate(MSGS)
    assert ei.value.status == 404 and len(net.requests) == 1


def test_signature_400_is_resent_once_with_the_dummy_signature(tmp_path):
    err = httpx.Response(400, text="Function call is missing a thought_signature in functionCall parts")
    net = Net(err, httpx.Response(200, json=ok_body("ok")))
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"x": 1}'}]
    assert real(tmp_path, net).generate(msgs).text == "ok"
    assert "thoughtSignature" not in net.requests[0].content.decode()
    assert gemini.DUMMY_SIGNATURE in net.requests[1].content.decode()


def test_list_models_is_a_get_with_header_key(tmp_path):
    net = Net(httpx.Response(200, json={"models": [{"name": "models/gemini-test-1"}, {"name": "models/other"}]}))
    ids = real(tmp_path, net).list_models()
    assert ids == ["gemini-test-1", "other"]
    req = net.requests[0]
    assert req.method == "GET" and req.headers["x-goog-api-key"] == FAKE_KEY and FAKE_KEY not in str(req.url)


# ------------------------------------------------------------------ request / response mapping
def test_messages_map_to_gemini_contents():
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "u1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a1", "tool_calls": [{"id": "c9", "type": "function", "function": {"name": "get", "arguments": '{"id": 7}'}}]},
        {"role": "tool", "tool_call_id": "c9", "content": '{"ok": true}'},
        {"role": "tool", "tool_call_id": "c9", "content": "plain text"},
    ]
    system, contents = messages_to_contents(msgs)
    assert system == "SYS"
    assert contents[0] == {"role": "user", "parts": [{"text": "u1"}, {"text": "u2"}]}
    assert contents[1]["role"] == "model"
    assert contents[1]["parts"][1] == {"functionCall": {"name": "get", "args": {"id": 7}}}
    assert contents[2]["role"] == "user"
    assert contents[2]["parts"][0] == {"functionResponse": {"name": "get", "response": {"ok": True}}}
    assert contents[2]["parts"][1] == {"functionResponse": {"name": "get", "response": {"result": "plain text"}}}


def test_conversation_starting_with_the_model_gets_a_user_opener():
    _, contents = messages_to_contents([{"role": "assistant", "content": "hi"}])
    assert contents[0]["role"] == "user" and contents[1]["role"] == "model"


def test_unknown_role_is_rejected():
    with pytest.raises(GeminiError):
        messages_to_contents([{"role": "wizard", "content": "x"}])


def test_tool_schema_is_reduced_to_the_gemini_subset():
    s = sanitize_schema({"type": "object", "additionalProperties": False, "$schema": "x", "title": "T",
                         "properties": {"a": {"type": "string", "default": "z", "enum": ["p", "q"]},
                                        "b": {"type": "array", "items": {"type": "integer", "exclusiveMinimum": 0}}},
                         "required": ["a"]})
    assert "additionalProperties" not in s and "$schema" not in s
    assert s["properties"]["a"] == {"type": "string", "enum": ["p", "q"]}
    assert s["properties"]["b"]["items"] == {"type": "integer"}
    decl = tools_to_declarations([{"type": "function", "function": {"name": "n", "description": "d", "parameters": {"type": "object", "properties": {}}}}])
    assert decl == [{"functionDeclarations": [{"name": "n", "description": "d"}]}]
    assert tools_to_declarations(None) is None


def test_function_call_response_is_parsed_without_thought_parts():
    body = {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True},
        {"text": "Sure."},
        {"functionCall": {"name": "toggle_airplane_mode", "args": {"on": False}}}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3}}
    r = parse_response(body)
    assert r.text == "Sure."
    assert r.tool_calls[0]["name"] == "toggle_airplane_mode" and r.tool_calls[0]["arguments"] == {"on": False}
    assert r.tool_calls[0]["id"].startswith("call_")
    assert parse_response(body).tool_calls[0]["id"] == r.tool_calls[0]["id"]      # deterministic -> cacheable


def test_blocked_prompt_does_not_crash():
    r = parse_response({"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 4}})
    assert r.text == "" and r.finish_reason == "BLOCKED:SAFETY"


def test_real_api_budget_yaml_parses_and_pins_a_model():
    b = Budget.load()   # the repo's own configs/api_budget.yaml
    assert b.model and "latest" not in b.model and b.temperature == 0
    assert set(b.caps_usd) >= {"dev_smoke", "pilot", "main"}


def test_arm_loads_the_key_then_scrubs_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "other")
    monkeypatch.setenv("COPY_OF_KEY", FAKE_KEY)
    g = GuardedGemini(make_budget(tmp_path), mode="gemini", phase="dev_smoke", root=tmp_path)
    removed = g.arm()
    assert {"GEMINI_API_KEY", "GOOGLE_API_KEY", "COPY_OF_KEY"} <= set(removed) and FAKE_KEY not in " ".join(removed)
    assert not gemini.environment_is_clean(FAKE_KEY) and "GEMINI_API_KEY" not in os.environ
    assert g._key == FAKE_KEY                    # the client still has it for its own calls


def test_arm_in_mock_mode_reads_no_key_but_still_scrubs(tmp_path):
    g = GuardedGemini(make_budget(tmp_path), mode="mock", root=tmp_path)
    g.arm()
    assert g._key is None and "GEMINI_API_KEY" not in os.environ


# ------------------------------------------------------------------ pinned thinking level
def test_thinking_level_is_sent_in_generation_config_and_logged(tmp_path):
    net = Net()
    real(tmp_path, net).generate(MSGS)
    gen = json.loads(net.requests[0].content)["generationConfig"]
    assert gen["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert gen["temperature"] == 0 and gen["maxOutputTokens"] == 512
    assert ledger(tmp_path)[0]["thinking_level"] == "minimal"


def test_thinking_level_is_part_of_the_cache_key(tmp_path):
    net = Net()
    real(tmp_path, net).generate(MSGS)
    real(tmp_path, net, budget=make_budget(tmp_path, thinking_level="low")).generate(MSGS)
    assert len(net.requests) == 2                        # a different level never reuses the other's reply
    real(tmp_path, net).generate(MSGS)
    assert len(net.requests) == 2                        # the same level does


def test_thinking_level_absent_means_nothing_is_sent(tmp_path):
    net = Net()
    b = make_budget(tmp_path, thinking_level=None)
    real(tmp_path, net, budget=b).generate(MSGS)
    assert "thinkingConfig" not in json.loads(net.requests[0].content)["generationConfig"]
    assert ledger(tmp_path)[0]["thinking_level"] is None


def test_repo_budget_pins_a_thinking_level():
    assert Budget.load().thinking_level == "minimal"
