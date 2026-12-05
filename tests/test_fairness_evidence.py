"""The fairness-audit fixes 3 to 10 (docs/briefs/p2-pilot-fixes.md, PREREGISTRATION decision 18).

Fix 1 (sampler order) and fix 2 (stop set) are in tests/test_fairness_sampler.py.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import zstandard
from fastapi.testclient import TestClient

from samebits import canary as canary_mod
from samebits import gemini, ledger, procinfo, proxy as proxy_mod, replay, runner as runner_mod, score
from samebits import verify as verify_mod
from samebits.backends.base import ContextTooLong, SamplingParams
from samebits.backends.llamacpp import LlamaCppBackend
from samebits.backends.mock import MockBackend
from samebits.bench.common import ProxyBadRequest
from samebits.chat import ChatRenderer
from samebits.errors import exit_code_for, is_infrastructure_exception
from samebits.ledger import (LedgerEntry, append_ledger, canonical, check_ledger_chain, event_hash, parse_ledger, read_trace,
                             sha256_file)
from samebits.manifest import read_json, write_json
from samebits.proxy import ProxyConfig, create_app, derive_seed
from samebits.runner import BatchAborted, LocalLauncher, ProcessServer, proxy_args
from samebits.verify import verify

from .conftest import FakeTokenizer
from .test_runner import (CONFIG_GGUF, CONFIG_MLX, DRIFT, ITEMS, FakeAdapter, copy_repo, make_repo, make_spec, run)

REPO = Path(__file__).resolve().parents[1]
GEMINI_SIM = {"provider": "gemini", "model": "m", "temperature": 0.0, "thinking_level": "low", "max_output_tokens": 512}
MOCK_SIM = {"provider": "mock", "model": "scripted_user_reply", "temperature": 0.0, "thinking_level": None, "max_output_tokens": None}


@pytest.fixture(scope="module")
def closed(tmp_path_factory):
    """One closed GGUF run of three items on the mock backend. Read-only: copy before changing."""
    DRIFT["on"] = False
    layout = make_repo(tmp_path_factory.mktemp("fair") / "r", items=ITEMS[:3])
    res = run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0]))
    score.write_items(layout)
    return layout, res.ran[0]


def meta_of(layout, rid):
    return read_json(layout.run_dir(rid) / "run.json")


def failures(report) -> str:
    return " | ".join(e for c in report.checks for e in c.errors)


# ------------------------------------------------------------------ 3: the simulator guard
class SimAdapter(FakeAdapter):
    def __init__(self, simulator):
        self.simulator = simulator

    def run(self, endpoint, items, seed, run_id, out_dir):
        super().run(endpoint, items, seed, run_id, out_dir)
        return {"simulator": self.simulator}


def tau2_spec(simulator):
    return make_spec(configs=[CONFIG_GGUF], seeds=[0], benches=["tau2"], items={"tau2": "data/items/fake.json"},
                     adapters={"tau2": SimAdapter(simulator)})


def test_a_tau2_batch_without_the_real_simulator_selected_runs_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(gemini.ENV_SIM, raising=False)
    layout = make_repo(tmp_path / "r", items=ITEMS[:2])
    before = len(FakeAdapter.calls)
    with pytest.raises(BatchAborted, match="Nothing was run"):
        run(layout, tau2_spec(GEMINI_SIM))
    assert len(FakeAdapter.calls) == before and parse_ledger(layout.ledger) == []


def test_a_tau2_run_that_reports_another_simulator_is_not_closed(tmp_path, monkeypatch):
    monkeypatch.setenv(gemini.ENV_SIM, "gemini")          # the pre-batch check passes; the run itself says otherwise
    layout = make_repo(tmp_path / "r", items=ITEMS[:2])
    with pytest.raises(BatchAborted, match="user simulator was 'mock'"):
        run(layout, tau2_spec(MOCK_SIM))
    (d,) = layout.run_dirs()
    assert read_json(d / "run.json")["status"] == "aborted" and parse_ledger(layout.ledger) == []


def test_mock_allows_a_mock_user_but_a_real_batch_refuses_to_build_on_that_run(tmp_path, monkeypatch):
    monkeypatch.setenv(gemini.ENV_SIM, "gemini")
    layout = make_repo(tmp_path / "r", items=ITEMS[:2])
    assert len(run(layout, tau2_spec(MOCK_SIM), mock=True).ran) == 1
    with pytest.raises(BatchAborted, match="user simulator was 'mock'"):
        run(layout, tau2_spec(GEMINI_SIM))


def fake_run_dirs(tmp_path, *simulators):
    dirs = []
    for i, sim in enumerate(simulators):
        d = tmp_path / f"run{i}"
        d.mkdir(exist_ok=True)
        (d / "run.json").write_text(json.dumps({"bench": "tau2", "simulator": sim}))
        dirs.append(d)
    return dirs


@pytest.mark.parametrize("change", [{"provider": "mock"}, {"model": "other"}, {"temperature": 0.5}, {"thinking_level": "high"},
                                    {"max_output_tokens": 1024}], ids=lambda c: next(iter(c)))
def test_verify_wants_one_simulator_per_root(tmp_path, change):
    same = verify_mod.Check("runs")
    verify_mod._check_simulators(fake_run_dirs(tmp_path, GEMINI_SIM, dict(GEMINI_SIM)), same)
    assert same.ok and "one tau2 simulator in 2 run(s)" in same.notes[0]
    differ = verify_mod.Check("runs")
    verify_mod._check_simulators(fake_run_dirs(tmp_path, GEMINI_SIM, {**GEMINI_SIM, **change}), differ)
    assert not differ.ok and "2 different simulators" in differ.errors[0]


def test_verify_reports_a_tau2_run_without_a_simulator_and_old_runs_without_the_limits(tmp_path):
    chk = verify_mod.Check("runs")
    verify_mod._check_simulators(fake_run_dirs(tmp_path, None), chk)
    assert "without a recorded simulator" in chk.errors[0]
    old = verify_mod.Check("runs")
    verify_mod._check_simulators(fake_run_dirs(tmp_path, {"provider": "gemini", "model": "m", "temperature": 0.0}), old)
    assert old.ok and "not recorded by these runs" in old.notes[0]


def test_the_simulator_record_carries_the_thinking_level_and_the_output_limit():
    from samebits.bench.tau2_adapter import simulator_info

    budget = SimpleNamespace(model="m", temperature=0.0, thinking_level="low", max_output_tokens=512)
    assert simulator_info(SimpleNamespace(mode="live", budget=budget)) == GEMINI_SIM
    assert simulator_info(SimpleNamespace(mode="mock", budget=budget)) == MOCK_SIM
    assert set(GEMINI_SIM) == set(verify_mod.SIMULATOR_KEYS)


# ------------------------------------------------------------------ 4: a crash in our decoder or parser is not infrastructure
def parser_that_crashes_on_calls(monkeypatch, exc):
    real = proxy_mod.toolparse.parse

    def parse(text, *a, **k):
        if "<tool_call>" in text:
            raise exc
        return real(text, *a, **k)

    monkeypatch.setattr(proxy_mod.toolparse, "parse", parse)


def ask_once(tmp_path, reply="<tool_call>x</tool_call>"):
    tok = FakeTokenizer()
    app = create_app(MockBackend(tok, lambda p: reply), ChatRenderer(tok),
                     ProxyConfig(config_id="test/mock", trace_path=str(tmp_path / "trace.jsonl")))
    client = TestClient(app, raise_server_exceptions=False)
    return client.post("/v1/chat/completions", json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})


def test_a_parser_crash_is_answered_422_harness_error_and_logged(tmp_path, monkeypatch, caplog):
    parser_that_crashes_on_calls(monkeypatch, KeyError("boom"))
    r = ask_once(tmp_path)
    assert r.status_code == 422 and r.json()["error"]["type"] == "harness_error" and "boom" in r.json()["error"]["message"]
    assert "harness error after generation" in caplog.text
    # a 4xx is a ProxyBadRequest to every adapter: exit 1, never 75
    assert not is_infrastructure_exception(ProxyBadRequest("422")) and exit_code_for(ProxyBadRequest("422")) == 1


@pytest.mark.parametrize("exc", [MemoryError(), OSError("disk full")], ids=["memory", "disk"])
def test_running_out_of_the_machine_stays_infrastructure(tmp_path, monkeypatch, exc):
    parser_that_crashes_on_calls(monkeypatch, exc)
    assert ask_once(tmp_path).status_code == 500


def test_a_parser_crash_stops_the_batch_without_a_retry_or_a_ledger_line(tmp_path, monkeypatch):
    parser_that_crashes_on_calls(monkeypatch, ValueError("a parser bug"))
    DRIFT["on"] = False
    layout = make_repo(tmp_path / "r", items=ITEMS[:3])
    before = len(FakeAdapter.calls)
    with pytest.raises(httpx.HTTPStatusError, match="422"):
        run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0, 1]))
    assert len(FakeAdapter.calls) == before + 1 and parse_ledger(layout.ledger) == []
    (d,) = layout.run_dirs()
    meta = read_json(d / "run.json")
    assert meta["status"] == "failed" and meta["retries"] == []


# ------------------------------------------------------------------ 5: verify's event checks, and a turn answered twice
def run_events(layout, rid):
    return read_trace(layout.run_dir(rid) / "trace.jsonl.zst")


def checked(layout, rid, events):
    tally: Counter[str] = Counter()
    got = verify_mod._Events(meta_of(layout, rid), verify_mod.study_renderers(layout), tally)
    for e in events:
        got.add(e)
    errors, warnings = [], []
    got.report(errors.append, warnings.append)
    return " | ".join(errors), " | ".join(warnings), tally


def first_item_event(events):
    return next(i for i, e in enumerate(events) if e["bench"] != canary_mod.BENCH)


def test_the_events_of_an_honest_run_pass_and_every_prompt_is_rebuilt(closed):
    layout, rid = closed
    events = run_events(layout, rid)
    errors, warnings, tally = checked(layout, rid, events)
    assert errors == "" and warnings == ""
    assert tally["rebuilt"] == tally["trace2_events"] == len(events) == tally["cache_n0"]


@pytest.mark.parametrize("change, message", [
    ({"config": "qwen35-4b/gguf/BF16"}, "another config than the run's"),
    ({"backend_prompt_tokens": 1}, "backend_prompt_tokens != prompt_tokens"),
    ({"sampling": "temperature"}, "not sampled with the run's pinned sampler"),
    ({"sampling": "seed"}, "seed derived from the run seed and the prompt"),
    ({"cache_n": 12}, "cache_n == 0"),
    ({"cache_n": None}, "cache_n == 0"),
    ({"prompt_sha256": "0" * 64}, "do not rebuild to the traced prompt"),
    ({"request": "messages_json"}, "request as sent that differs"),
    ({"request": "drop"}, "lack request.messages_json"),
])
def test_verify_reports_an_event_that_breaks_a_rule(closed, change, message):
    layout, rid = closed
    events = run_events(layout, rid)
    e = events[first_item_event(events)]
    (key, value), = change.items()
    if key == "sampling":
        e["sampling"] = {**e["sampling"], value: e["sampling"][value] + 1}
    elif key == "request":
        req = dict(e["request"])
        if value == "drop":
            del req["messages_json"]
        else:
            req["messages_json"] = json.dumps([{"role": "user", "content": "something else"}])
        e["request"] = req
    else:
        e[key] = value
    assert message in checked(layout, rid, events)[0]


def test_prompt_n_that_differs_from_prompt_tokens_is_a_warning(closed):
    layout, rid = closed
    events = run_events(layout, rid)
    events[first_item_event(events)]["prompt_n"] = 1
    errors, warnings, _ = checked(layout, rid, events)
    assert errors == "" and "prompt_n != prompt_tokens" in warnings


def test_a_turn_in_the_trace_twice_is_an_error(closed):
    layout, rid = closed
    events = run_events(layout, rid)
    twice = events + [events[first_item_event(events)]]
    assert "occur more than once" in checked(layout, rid, twice)[0]
    assert ledger.repeated_turns(events) == [] and len(ledger.repeated_turns(twice)) == 1


class TwiceAdapter(FakeAdapter):
    """The first attempt sends one turn twice, as a client does when it retries a request the proxy had answered."""

    attempts = 0

    def run(self, endpoint, items, seed, run_id, out_dir):
        type(self).attempts += 1
        if type(self).attempts == 1:
            headers = {"X-Samebits-Run": run_id, "X-Samebits-Bench": "fake", "X-Samebits-Item": items[0]["id"],
                       "X-Samebits-Episode": f"fake:{items[0]['id']}:s{seed}", "X-Samebits-Turn": "0"}
            httpx.post(f"{endpoint}/chat/completions", headers=headers, timeout=30,
                       json={"model": "x", "messages": [{"role": "user", "content": f"KIND={items[0]['kind']}"}]}).raise_for_status()
        return super().run(endpoint, items, seed, run_id, out_dir)


def test_the_runner_redoes_a_run_whose_trace_has_a_turn_twice(tmp_path):
    TwiceAdapter.attempts = 0
    DRIFT["on"] = False
    layout = make_repo(tmp_path / "r", items=ITEMS[:2])
    res = run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0], adapters={"fake": TwiceAdapter()}))
    meta = meta_of(layout, res.ran[0])
    assert TwiceAdapter.attempts == 2 and meta["status"] == "closed"
    assert len(meta["retries"]) == 1 and "in the trace twice" in meta["retries"][0]["reason"]
    assert len(parse_ledger(layout.ledger)) == 1


# ------------------------------------------------------------------ 6: one context ceiling for both runtimes
def test_mlx_refuses_at_the_same_ceiling_and_the_same_way_as_llama_cpp():
    pytest.importorskip("mlx.core")
    from samebits.backends.mlx_backend import MLXBackend

    mlx = object.__new__(MLXBackend)          # the check needs no model
    mlx.n_ctx = 1000
    mlx.check_context(800, 200)               # exactly fits, as for llama-server (tests/test_study_spec.py)
    with pytest.raises(ContextTooLong, match="do not fit"):
        mlx.check_context(801, 200)
    with pytest.raises(ContextTooLong, match="do not fit"):      # generate() checks before it touches the model
        mlx.generate(list(range(900)), SamplingParams(max_tokens=200), frozenset({0}))


def test_an_mlx_proxy_cannot_be_started_without_a_ceiling():
    sampling = {"sampling": "override", "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 256, "run_seed": 0}
    kw = dict(sampling=sampling, trace_path=Path("t.jsonl"), port=1, tokenizer=Path("tok"))
    with pytest.raises(ValueError, match="token ceiling"):
        proxy_args(CONFIG_MLX, mlx_model=Path("m"), **kw)
    args = proxy_args(CONFIG_MLX, mlx_model=Path("m"), ctx=69632, **kw)
    assert args[args.index("--ctx") + 1] == "69632"
    with pytest.raises(SystemExit, match="needs --ctx"):
        proxy_mod.build_backend(SimpleNamespace(backend="mlx", ctx=None), None)


class FakePopen:
    started: list = []

    def __init__(self, cmd, **kw):
        self.cmd, self.pid, self.returncode = cmd, os.getpid(), None
        type(self).started.append(cmd)

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    kill = terminate

    def wait(self, timeout=None):
        self.returncode = 0
        return 0


def test_the_launcher_uses_the_configs_window_and_a_fresh_llama_server_per_run(tmp_path, monkeypatch):
    FakePopen.started = []
    monkeypatch.setattr(runner_mod.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(runner_mod, "wait_http", lambda *a, **k: None)
    monkeypatch.setattr(runner_mod, "_terminate", lambda p, grace=20.0: None)
    launcher = LocalLauncher(make_repo(tmp_path / "r"), log=lambda *_: None)
    monkeypatch.setattr(launcher, "model_path", lambda c: Path("weights.gguf"))
    launcher.prepare(CONFIG_MLX, 36864)
    assert launcher.ctx_of(CONFIG_MLX) == 36864 and FakePopen.started == []
    launcher.prepare(CONFIG_GGUF, 69632)
    launcher.prepare(CONFIG_GGUF, 69632)                     # started and not used yet: kept
    assert len(FakePopen.started) == 1 and FakePopen.started[0][-1] == "69632"
    launcher._llama_served = True                            # what start() does
    launcher.prepare(CONFIG_GGUF, 69632)                     # its peak memory belongs to the run it served
    assert len(FakePopen.started) == 2


# ------------------------------------------------------------------ 7: trace/2, the ledger chain, the sampled canary
def write_trace_file(path, schemas):
    prev, lines = ledger.ZERO_HASH, []
    for seq, schema in enumerate(schemas):
        e = {"schema": schema, "seq": seq, "prev_hash": prev, "x": seq}
        e["hash"] = prev = event_hash(e)
        lines.append(canonical(e))
    lines.append(canonical(ledger.close_record(len(schemas), prev)))
    path.write_bytes(zstandard.ZstdCompressor().compress(("\n".join(lines) + "\n").encode()))
    return path


def test_trace_1_is_still_read_and_one_file_never_mixes_schemas(tmp_path):
    assert len(read_trace(write_trace_file(tmp_path / "old.jsonl.zst", ["trace/1", "trace/1"]))) == 2
    assert len(read_trace(write_trace_file(tmp_path / "new.jsonl.zst", ["trace/2", "trace/2"]))) == 2
    with pytest.raises(ledger.TraceError, match="in a 'trace/1' trace"):
        read_trace(write_trace_file(tmp_path / "mixed.jsonl.zst", ["trace/1", "trace/2"]))


def test_llama_cpp_timings_are_recorded_as_prompt_n_and_cache_n():
    got = LlamaCppBackend.parse_response({"tokens": [5], "stop_type": "limit", "timings": {"prompt_n": 9, "cache_n": 0}},
                                         SamplingParams(), frozenset({0}))
    assert (got.prompt_n, got.cache_n) == (9, 0)
    old = LlamaCppBackend.parse_response({"tokens": [5], "stop_type": "limit", "timings": {}}, SamplingParams(), frozenset({0}))
    assert (old.prompt_n, old.cache_n) == (None, None)       # not reported is not zero


def chained_ledger(tmp_path, n=3):
    path = tmp_path / "LEDGER.md"
    for i in range(n):
        append_ledger(path, LedgerEntry(f"run-{i}", "a" * 64, "2026-12-03", i, "b" * 64, "c" * 64))
    return path


def test_each_ledger_line_chains_to_the_one_before(tmp_path):
    entries = parse_ledger(chained_ledger(tmp_path))
    assert check_ledger_chain(entries) == ([], 0) and entries[0].prev_line_sha256 == ledger.ZERO_HASH
    assert entries[1].prev_line_sha256 == ledger.line_sha256(entries[0])


@pytest.mark.parametrize("damage", ["edit", "delete", "swap"])
def test_editing_deleting_or_reordering_a_ledger_line_breaks_the_chain(tmp_path, damage):
    path = chained_ledger(tmp_path)
    lines = path.read_text().splitlines(keepends=True)
    rows = [i for i, x in enumerate(lines) if x.startswith("| run-")]
    if damage == "edit":
        lines[rows[0]] = lines[rows[0]].replace("2026-12-03", "2026-12-04")
    elif damage == "delete":
        del lines[rows[1]]
    else:
        lines[rows[1]], lines[rows[2]] = lines[rows[2]], lines[rows[1]]
    path.write_text("".join(lines))
    assert "chain is broken" in " ".join(check_ledger_chain(parse_ledger(path))[0])


def test_unchained_ledger_lines_may_only_come_first(tmp_path):
    chained = parse_ledger(chained_ledger(tmp_path))
    old = LedgerEntry("pilot", "a" * 64, "2026-12-02")
    assert check_ledger_chain([old]) == ([], 1)
    assert "no prev_line_sha256 after the chain began" in check_ledger_chain(chained + [old])[0][0]


def test_every_run_has_a_sampled_canary_at_both_ends_drawn_with_the_study_sampler(closed):
    layout, rid = closed
    meta = meta_of(layout, rid)
    start, end = meta["canary_start"]["sampled"], meta["canary_end"]["sampled"]
    assert start["passed"] and end["passed"] and start["hash"] == end["hash"]
    sampler = start["sampler"]
    assert (sampler["temperature"], sampler["top_p"], sampler["top_k"], sampler["min_p"], sampler["seed"]) == (0.7, 0.8, 20, 0.0, 20261203)
    drawn = [e for e in run_events(layout, rid) if e["bench"] == canary_mod.BENCH and e["turn"] in canary_mod.SAMPLED_TURN.values()]
    assert [e["turn"] for e in drawn] == [canary_mod.SAMPLED_TURN["start"], canary_mod.SAMPLED_TURN["end"]]
    assert all(e["sampling"]["temperature"] == 0.7 and e["sampling"]["seed"] == 20261203 for e in drawn)
    assert meta["canary_expected_sha256"] == sha256_file(layout.canary_expected)


def test_the_study_sampler_of_the_sampled_canary_is_the_study_specs_sampler():
    import yaml

    study = yaml.safe_load((REPO / "configs" / "study.yaml").read_text())["sampling"]
    drawn = canary_mod.load_canaries(REPO / "configs" / "canaries.yaml").sampled
    assert all(drawn.sampler[k] == study[k] for k in ("temperature", "top_p", "top_k", "min_p"))


def test_the_proxy_refuses_a_sampled_canary_that_does_not_name_its_sampler(tmp_path):
    tok = FakeTokenizer()
    app = create_app(MockBackend(tok, lambda p: "x"), ChatRenderer(tok), ProxyConfig(config_id="test/mock"))
    r = TestClient(app).post("/v1/chat/completions", headers={"X-Samebits-Bench": canary_mod.BENCH,
                                                              canary_mod.SAMPLED_HEADER: canary_mod.SAMPLED},
                             json={"model": "x", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.7})
    assert r.status_code == 400 and "must name" in r.json()["error"]["message"]


def test_the_expected_file_a_run_saw_stays_provable_after_more_entries_are_added(closed, tmp_path):
    layout = copy_repo(closed[0], tmp_path / "r")
    res = run(layout, make_spec(configs=[CONFIG_MLX], seeds=[0]))          # appends two expectations
    score.write_items(layout)
    assert meta_of(layout, closed[1])["canary_expected_sha256"] != sha256_file(layout.canary_expected)
    rep = verify(layout)
    assert rep.ok and len(res.ran) == 1, rep.render()
    assert "canary_expected.json unchanged for 2/2 runs" in rep.render()


def test_reordering_or_editing_the_expectations_a_run_saw_fails_verify(closed, tmp_path):
    layout = copy_repo(closed[0], tmp_path / "r")
    data = json.loads(layout.canary_expected.read_text())
    data["entries"][0]["created_utc"] = "2020-01-01T00:00:00Z"            # the hashes of the outputs stay as they were
    layout.canary_expected.write_text(canary_mod.ExpectedStore._text(data))
    assert "no longer contains, unchanged" in failures(verify(layout))


# ------------------------------------------------------------------ 8: the prompt rebuilds only from the request as sent
class OrderTokenizer(FakeTokenizer):
    """Like the Qwen template: tool schemas and call arguments are printed in their key order."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, enable_thinking=None, **kw):
        out = [json.dumps(t) for t in tools or []]
        for m in messages:
            out.append(f"{m['role']}: {m.get('content')}")
            out += [json.dumps(tc["function"]["arguments"]) for tc in m.get("tool_calls", [])]
        return "\n".join(out + ["assistant:"])


UNSORTED_TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object",
                   "properties": {"zeta": {"type": "string"}, "alpha": {"type": "string"}}}}}]
UNSORTED_MESSAGES = [{"role": "user", "content": "go"},
                     {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                      "function": {"name": "f", "arguments": {"zeta": "1", "alpha": "2"}}}]},
                     {"role": "tool", "tool_call_id": "c1", "content": "ok"}]


def order_event(tmp_path):
    tok = OrderTokenizer()
    app = create_app(MockBackend(tok, lambda p: "done"), ChatRenderer(tok),
                     ProxyConfig(config_id="test/gguf/q", trace_path=str(tmp_path / "trace.jsonl")))
    client = TestClient(app)
    client.post("/v1/chat/completions", json={"model": "x", "messages": UNSORTED_MESSAGES, "tools": UNSORTED_TOOLS}).raise_for_status()
    client.post("/samebits/trace/close").raise_for_status()
    (event,) = read_trace(ledger.zst_path(tmp_path / "trace.jsonl"))
    return event, ChatRenderer(tok)


def test_the_trace_keeps_the_request_in_the_order_it_was_sent(tmp_path):
    event, renderer = order_event(tmp_path)
    req = event["request"]
    assert json.dumps(json.loads(req["tools_json"])) == json.dumps(UNSORTED_TOOLS)
    assert json.dumps(json.loads(req["messages_json"])) == json.dumps(UNSORTED_MESSAGES)
    assert json.dumps(req["messages"]) != json.dumps(UNSORTED_MESSAGES)       # the canonical line sorted the logged object
    how, tools = replay.rebuild_prompt(event, renderer)
    assert how == "as_sent" and json.dumps(tools) == json.dumps(UNSORTED_TOOLS)
    old = {**event, "request": {k: v for k, v in req.items() if k not in ("messages_json", "tools_json")}}
    assert replay.rebuild_prompt(old, renderer)[0] == "unrebuildable"          # what trace/1 could not do


def test_replay_sends_the_messages_and_tools_in_the_order_they_were_sent(tmp_path):
    event, renderer = order_event(tmp_path)
    how, tools = replay.rebuild_prompt(event, renderer)
    call = replay.Call("r", "test/gguf/q", "bfcl", 0, 0, {}, None, event, "bfcl-single-turn", how, tools)
    body, _ = replay.request_of(call)
    assert json.dumps(body["messages"]) == json.dumps(UNSORTED_MESSAGES) and json.dumps(body["tools"]) == json.dumps(UNSORTED_TOOLS)
    assert renderer.render(body["messages"], body["tools"]).sha256 == event["prompt_sha256"]


def test_the_real_qwen_template_needs_the_order_as_sent(qwen_tokenizer_dir, tmp_path):
    renderer = ChatRenderer.from_pretrained(str(qwen_tokenizer_dir))
    sent = renderer.render(UNSORTED_MESSAGES, UNSORTED_TOOLS)
    request = {"messages": json.loads(canonical(UNSORTED_MESSAGES)), "tools": json.loads(canonical(UNSORTED_TOOLS)),
               "messages_json": proxy_mod.as_sent(UNSORTED_MESSAGES), "tools_json": proxy_mod.as_sent(UNSORTED_TOOLS)}
    event = {"request": request, "prompt_sha256": sent.sha256}
    assert replay.rebuild_prompt(event, renderer)[0] == "as_sent"
    del request["messages_json"], request["tools_json"]
    assert replay.rebuild_prompt(event, renderer)[0] == "unrebuildable"
    assert derive_seed(0, sent.ids) == derive_seed(0, renderer.render(UNSORTED_MESSAGES, UNSORTED_TOOLS).ids)


# ------------------------------------------------------------------ 9: peak memory
@pytest.mark.skipif(sys.platform != "darwin", reason="proc_pid_rusage is macOS")
def test_the_peak_footprint_of_a_process_keeps_what_it_has_freed():
    # mmap, not a bytearray: closing it hands the pages straight back to the kernel
    code = ("import mmap, sys\nx = mmap.mmap(-1, 300 << 20)\nfor i in range(0, len(x), 4096): x[i] = 1\nx.close()\n"
            "print(1, flush=True)\nsys.stdin.read()")
    child = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline()
        peak, now = procinfo.peak_footprint(child.pid), procinfo.rusage(child.pid)["ri_phys_footprint"]
        assert peak >= 300_000_000 and now < 150_000_000
        rec = procinfo.memory_record(("llama-server", child.pid), os.getpid())
        assert rec["measure"] == "ri_lifetime_max_phys_footprint"
        assert rec["model_process"] == {"process": "llama-server", "peak_bytes": peak} and rec["proxy"]["peak_bytes"] > 0
        server = ProcessServer(SimpleNamespace(pid=os.getpid()), 1, child)       # GGUF: llama-server holds the model
        assert server.memory()["model_process"] == {"process": "llama-server", "peak_bytes": peak}
        mlx = ProcessServer(child, 1, None)                                      # MLX: the proxy does
        assert mlx.memory() == {"measure": procinfo.MEASURE, "model_process": {"process": "proxy", "peak_bytes": peak}, "proxy": None}
    finally:
        child.communicate(b"", timeout=10)


MEMORY = {"measure": procinfo.MEASURE, "model_process": {"process": "llama-server", "peak_bytes": 8_123_000_000},
          "proxy": {"process": "proxy", "peak_bytes": 210_000_000}}


def test_the_memory_columns_come_from_the_run_record():
    assert score.run_memory({"memory": MEMORY}, "gguf") == {"peak_mem_gb": 8.123, "proxy_peak_mem_gb": 0.21}
    mlx = {**MEMORY, "proxy": None}
    assert score.run_memory({"memory": mlx}, "mlx") == {"peak_mem_gb": 8.123, "proxy_peak_mem_gb": None}
    unmeasured = {**MEMORY, "model_process": {"process": "llama-server", "peak_bytes": None}}
    assert score.run_memory({"memory": unmeasured}, "gguf")["peak_mem_gb"] is None       # never another measure instead
    assert score.run_memory({}, "mlx") == {} == score.run_memory({"memory": None}, "mlx")   # older runs keep the event peak


def test_scoring_puts_the_runs_peaks_on_every_episode(closed, tmp_path):
    layout = copy_repo(closed[0], tmp_path / "r")
    run_json = layout.run_dir(closed[1]) / "run.json"
    write_json(run_json, {**read_json(run_json), "memory": MEMORY})
    rows = score.score_run(layout, layout.run_dir(closed[1])).rows
    assert len(rows) == 3 and {(r["peak_mem_gb"], r["proxy_peak_mem_gb"]) for r in rows} == {(8.123, 0.21)}


def test_verify_wants_the_memory_record_on_a_trace_2_run(closed, tmp_path):
    layout, rid = closed
    assert "memory" in meta_of(layout, rid)                   # in-process mock server: recorded as not measurable
    rep = verify(layout)
    assert rep.ok and "peak memory was not measured" in rep.render()
    broken = copy_repo(layout, tmp_path / "r")
    meta = meta_of(broken, rid)
    del meta["memory"], meta["canary_expected_sha256"]
    write_json(broken.run_dir(rid) / "run.json", meta)
    text = failures(verify(broken))
    assert "does not record peak memory" in text and "does not record canary_expected_sha256" in text


# ------------------------------------------------------------------ 10: a dead server leaves its cause
def test_the_server_script_logs_warnings_and_errors():
    text = (REPO / "scripts" / "serve_llamacpp.sh").read_text()
    command = [x for x in text.splitlines() if not x.lstrip().startswith("#")]
    assert any("--log-verbosity 2" in x for x in command) and not any("--log-disable" in x for x in command)
    assert any("--load-mode none" in x for x in command)      # decision 18: the footprint must include the weights


def ended(code):
    p = subprocess.Popen([sys.executable, "-c", code])
    p.wait(30)
    return p


def test_how_a_process_ended_is_described():
    assert procinfo.describe_exit(None) == "never started"
    assert procinfo.describe_exit(ended("raise SystemExit(3)")) == "exited with code 3"
    killed = ended("import os, signal; os.kill(os.getpid(), signal.SIGKILL)")
    assert procinfo.describe_exit(killed) == f"killed by signal {signal.SIGKILL.value} (SIGKILL)"
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert procinfo.describe_exit(live) == "running"
    finally:
        live.kill()
        live.wait()


class DyingServerAdapter(FakeAdapter):
    """First attempt: the model server is gone in the middle of the run."""

    attempts = 0

    def run(self, endpoint, items, seed, run_id, out_dir):
        type(self).attempts += 1
        if type(self).attempts == 1:
            raise runner_mod.InfrastructureError("adapter exited 75")
        return super().run(endpoint, items, seed, run_id, out_dir)


def test_the_retry_reason_says_how_llama_server_and_the_proxy_ended(tmp_path, monkeypatch):
    killed = ended("import os, signal; os.kill(os.getpid(), signal.SIGTERM)")
    alive = SimpleNamespace(poll=lambda: None, pid=os.getpid())
    report = ProcessServer(alive, 1, killed).exit_report()
    assert report == f"llama-server killed by signal {signal.SIGTERM.value} (SIGTERM), proxy running"
    monkeypatch.setattr(runner_mod.InProcessServer, "exit_report", lambda self: report)
    DyingServerAdapter.attempts = 0
    DRIFT["on"] = False
    layout = make_repo(tmp_path / "r", items=ITEMS[:2])
    res = run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0], adapters={"fake": DyingServerAdapter()}))
    (retry,) = meta_of(layout, res.ran[0])["retries"]
    assert retry["reason"].startswith(f"[{report}]") and "adapter exited 75" in retry["reason"]


def test_tau2_step_limit_is_taus_own_default():
    """Decision 20: the adapter, configs/benchmarks.yaml and the pinned tau2 package agree on the step limit."""
    import re

    adapter = (REPO / "src/samebits/bench/tau2_adapter.py").read_text()
    ours = int(re.search(r"^MAX_STEPS = (\d+)", adapter, re.M).group(1))
    theirs = int(re.search(r"^DEFAULT_MAX_STEPS = (\d+)", (REPO / "third_party/tau2-bench/src/tau2/config.py").read_text(), re.M).group(1))
    config = int(re.search(r"^  max_steps: (\d+)", (REPO / "configs/benchmarks.yaml").read_text(), re.M).group(1))
    assert ours == theirs == config == 200
