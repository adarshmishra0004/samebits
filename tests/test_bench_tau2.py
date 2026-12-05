"""tau2 adapter tests. Unit tests run in .venv; the integration tests need tau2 (.venv-bench) and are
skipped elsewhere. No test touches a real model, the network or the Gemini API (mock simulator only)."""
from __future__ import annotations

import json
import os

import httpx
import pytest

from samebits.bench import tau2_adapter as ta
from samebits.bench.common import Episode, ProxyClient, ProxyError, ResultsWriter, set_episode
from samebits.gemini import GuardedGemini

FAKE_KEY = "AIza" + "SyTESTONLY0000000000000000000000000"


# ------------------------------------------------------------------ environment hygiene
def test_sanitize_environment_removes_keys_and_reports_names_only(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("SOME_RANDOM_NAME", FAKE_KEY)        # value equals the key
    monkeypatch.setenv("HARMLESS", "1")
    removed = ta.sanitize_environment(FAKE_KEY)
    assert {"GEMINI_API_KEY", "GOOGLE_API_KEY", "SOME_RANDOM_NAME"} <= set(removed)
    assert FAKE_KEY not in " ".join(removed)
    assert "HARMLESS" in os.environ
    ta.assert_environment_clean(FAKE_KEY)


def test_assert_environment_clean_raises_when_a_key_is_present(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    with pytest.raises(RuntimeError) as ei:
        ta.assert_environment_clean(FAKE_KEY)
    assert FAKE_KEY not in str(ei.value)


# ------------------------------------------------------------------ dispatcher blocks everything else
def test_dispatcher_blocks_unknown_models_without_any_call():
    def boom(request):
        raise AssertionError("no network")

    proxy = ProxyClient("http://x", transport=httpx.MockTransport(boom))
    d = ta.Dispatcher(proxy, GuardedGemini(mode="mock"))
    for model in ("gpt-4.1", "gemini/gemini-3.5-flash-lite", "vertex_ai/gemini-3", "openai/gpt-5.4-mini", None):
        with pytest.raises(ta.BlockedModelError):
            d(model=model, messages=[{"role": "user", "content": "hi"}])


# ------------------------------------------------------------------ headers + infra retries
def _ok(text="hi"):
    return httpx.Response(200, json={"choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                  "finish_reason": "stop"}], "usage": {}})


def test_proxy_client_sends_contract_headers_with_increasing_turns():
    seen = []

    def handler(request):
        seen.append(request.headers)
        return _ok()

    proxy = ProxyClient("http://x/v1", transport=httpx.MockTransport(handler))
    ep = Episode(run_id="R", bench="tau2", item_id="retail/3", seed=2)
    for _ in range(3):
        proxy.chat({"messages": []}, ep)
    assert [h["x-samebits-turn"] for h in seen] == ["0", "1", "2"]
    h = seen[0]
    assert (h["x-samebits-run"], h["x-samebits-bench"], h["x-samebits-item"], h["x-samebits-episode"]) == (
        "R", "tau2", "retail/3", "tau2:retail/3:s2")
    assert ep.n_model_calls == 3


def test_proxy_client_retries_only_infrastructure_failures_and_logs_them():
    ep = Episode("R", "tau2", "i", 0)
    answers = [httpx.Response(503, text="busy"), _ok("later")]
    proxy = ProxyClient("http://x", retry_sleep=0, transport=httpx.MockTransport(lambda r: answers.pop(0)))
    assert proxy.chat({"messages": []}, ep)["choices"][0]["message"]["content"] == "later"
    assert ep.infra_retries and ep.infra_retries[0]["reason"] == "http_503"

    # a 400/500 is the proxy answering about the content, never retried
    calls = []
    proxy = ProxyClient("http://x", retry_sleep=0, transport=httpx.MockTransport(
        lambda r: calls.append(1) or httpx.Response(400, text="bad request")))
    with pytest.raises(ProxyError):
        proxy.chat({"messages": []}, ep)
    assert len(calls) == 1


def test_results_writer_validates_contract_and_resumes(tmp_path):
    rec = {"episode_id": "tau2:a:s0", "item_id": "a", "category": "retail", "seed": 0, "official": {"reward": 1.0},
           "success": True, "n_model_calls": 3, "expected": {}, "sim_calls": 1, "sim_cache_hits": 0, "sim_cost_usd": 0.0}
    w = ResultsWriter(tmp_path / "r.jsonl", "tau2")
    w.write(rec)
    assert ResultsWriter(tmp_path / "r.jsonl", "tau2").done == {"tau2:a:s0"}
    bad = {k: v for k, v in rec.items() if k != "sim_calls"}
    with pytest.raises(ValueError, match="sim_calls"):
        w.write(bad)
    with pytest.raises(ValueError, match="bool"):
        w.write({**rec, "success": 1})
