"""Canary prompts: loading, hashing from trace events, the stored expectation, and drift detection."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from samebits import canary
from samebits.canary import (CanaryError, CanaryMismatch, ExpectedStore, check_end, check_start, canary_hash, load_canaries,
                             run_canaries, tail_lines)
from samebits.ledger import check_trace, read_trace, zst_path
from samebits.runner import InProcessServer, free_port

from .test_runner import DRIFT, REPO, app_factory, make_spec

CANARIES = REPO / "configs" / "canaries.yaml"


def serve(tmp_path: Path, seed: int = 0, temperature: float | None = None, name: str = "trace.jsonl"):
    sampling = make_spec().sampling_for(seed)
    if temperature is not None:
        sampling["temperature"] = temperature
    trace = tmp_path / name
    return InProcessServer(app_factory("qwen35-4b/gguf/Q4_K_M", sampling, trace), free_port()), trace


@pytest.fixture(autouse=True)
def no_drift():
    DRIFT["on"] = False
    yield
    DRIFT["on"] = False


# ------------------------------------------------------------------ the prompt set
def test_there_are_five_fixed_prompts_with_tools_resolved():
    cs = load_canaries(CANARIES)
    assert [p.id for p in cs.prompts] == ["arith", "tool-weather", "no-tool-needed", "tool-result-followup", "countdown"]
    assert cs.prompts[0].tools is None
    assert [t["function"]["name"] for t in cs.prompts[1].tools] == ["get_weather", "search_flights"]
    assert cs.prompts[3].messages[1]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert len(cs.sha256) == 64


def test_the_set_hash_ignores_yaml_layout_but_not_content(tmp_path):
    raw = yaml.safe_load(CANARIES.read_text())
    reordered = tmp_path / "a.yaml"
    reordered.write_text(yaml.safe_dump(dict(reversed(list(raw.items()))), sort_keys=False))
    assert load_canaries(reordered).sha256 == load_canaries(CANARIES).sha256
    raw["prompts"][0]["messages"][0]["content"] += " "
    changed = tmp_path / "b.yaml"
    changed.write_text(yaml.safe_dump(raw))
    assert load_canaries(changed).sha256 != load_canaries(CANARIES).sha256


def test_bad_canary_files_are_rejected(tmp_path):
    raw = yaml.safe_load(CANARIES.read_text())
    raw["prompts"][1]["tools"] = ["nope"]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="undefined tools"):
        load_canaries(p)
    raw["prompts"][1]["tools"] = ["get_weather"]
    raw["prompts"][2]["id"] = "arith"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="unique"):
        load_canaries(p)


def test_tail_lines_reads_only_the_end(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text("".join(f"line {i} " + "x" * 100 + "\n" for i in range(5000)))
    assert [t.split()[1] for t in tail_lines(p, 3, block=64)] == ["4997", "4998", "4999"]
    assert len(tail_lines(p, 10_000)) == 5000
    (tmp_path / "empty").write_text("")
    assert tail_lines(tmp_path / "empty", 3) == []


def test_the_canary_hash_depends_on_tokens_prompt_and_finish():
    e = {"item_id": "arith", "prompt_sha256": "p", "output_ids": [1, 2, 3], "finish_reason": "stop"}
    base = canary_hash([e])
    assert canary_hash([dict(e)]) == base
    assert canary_hash([{**e, "output_ids": [1, 2, 4]}]) != base
    assert canary_hash([{**e, "prompt_sha256": "q"}]) != base
    assert canary_hash([{**e, "finish_reason": "length"}]) != base
    assert canary_hash([{**e, "ts": 123.4, "decode_ms": 9.9}]) == base          # timings never matter


# ------------------------------------------------------------------ against a (mock) server
def test_canaries_run_through_the_proxy_and_are_traced(tmp_path):
    server, trace = serve(tmp_path)
    try:
        cs = load_canaries(CANARIES)
        res = run_canaries(server.origin, cs, "run-1", trace, "start")
        assert [p["id"] for p in res.per_prompt] == [p.id for p in cs.prompts]
        assert res.greedy is True                       # the proxy pins T=0.7 for benchmarks; canaries are greedy anyway
        assert res.sampler == {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "max_tokens": cs.max_tokens,
                               "enable_thinking": False}
        end = run_canaries(server.origin, cs, "run-1", trace, "end")
        assert end.hash == res.hash                                                   # same prompts, same tokens
        assert [p["seq"] for p in end.per_prompt] == [5, 6, 7, 8, 9]
        server.close_trace()
    finally:
        server.stop()
    events = read_trace(zst_path(trace))
    assert {e["bench"] for e in events} == {"canary"} and {e["turn"] for e in events} == {0, 1}
    assert events[0]["episode_id"] == "canary:arith:s0" and events[0]["run_id"] == "run-1"
    assert canary_hash(canary.phase_events(events, "start")) == res.hash
    assert check_trace(zst_path(trace)).ok


def test_the_proxy_samples_canaries_greedily_and_everything_else_with_the_pinned_sampler(fake_tokenizer, tmp_path):
    from fastapi.testclient import TestClient

    from samebits.backends.mock import MockBackend
    from samebits.chat import ChatRenderer
    from samebits.proxy import ProxyConfig, create_app

    backend = MockBackend(fake_tokenizer, lambda p: "ok")
    cfg = ProxyConfig(config_id="t/mock", temperature=0.7, top_p=0.8, top_k=20, run_seed=5, max_tokens=256)
    client = TestClient(create_app(backend, ChatRenderer(fake_tokenizer), cfg))
    body = {"model": "x", "messages": [{"role": "user", "content": "hi"}], "temperature": 1.3, "max_tokens": 77}
    client.post("/v1/chat/completions", json=body, headers={"X-Samebits-Bench": "canary"})
    client.post("/v1/chat/completions", json=body, headers={"X-Samebits-Bench": "bfcl"})
    client.post("/v1/chat/completions", json=body)
    canary, bfcl, bare = (c["params"] for c in backend.calls)
    assert (canary.temperature, canary.top_p, canary.top_k, canary.min_p, canary.max_tokens) == (0.0, 1.0, 0, 0.0, 77)
    for p in (bfcl, bare):
        assert (p.temperature, p.top_p, p.top_k, p.max_tokens) == (0.7, 0.8, 20, 256)
    # the canary seed does not depend on the run seed, so every run seed sees the same canary request
    other = MockBackend(fake_tokenizer, lambda p: "ok")
    c2 = TestClient(create_app(other, ChatRenderer(fake_tokenizer), ProxyConfig(config_id="t/mock", run_seed=9)))
    c2.post("/v1/chat/completions", json=body, headers={"X-Samebits-Bench": "canary"})
    assert other.calls[0]["params"].seed == canary.seed


def test_one_canary_expectation_serves_every_run_seed(tmp_path):
    store = ExpectedStore(tmp_path / "canary_expected.json")
    s0, e0 = observe(tmp_path, "r1", seed=0)
    check_end(store, CFG, s0, e0, "r1", "t")
    s1, e1 = observe(tmp_path, "r2", seed=1)
    s2, _ = observe(tmp_path, "r3", seed=2)
    assert s1.sampler == s0.sampler == s2.sampler and s1.hash == s0.hash
    assert check_start(store, CFG, s1)["first"] is False and check_end(store, CFG, s1, e1, "r2", "t")["first"] is False
    assert len(store.entries()) == 1


def test_canary_events_must_be_this_phase(tmp_path):
    server, trace = serve(tmp_path)
    try:
        cs = load_canaries(CANARIES)
        other = tmp_path / "other.jsonl"
        other.write_text("{}\n" * 5)
        with pytest.raises(CanaryError, match="not this canary phase"):
            run_canaries(server.origin, cs, "r", other, "start")
        with pytest.raises(ValueError):
            run_canaries(server.origin, cs, "r", trace, "middle")
    finally:
        server.stop()


# ------------------------------------------------------------------ the stored expectation
def observe(tmp_path: Path, run_id: str, seed: int = 0, name: str | None = None):
    """Start + end canary against a fresh server; returns (start, end)."""
    server, trace = serve(tmp_path, seed=seed, name=name or f"{run_id}.jsonl")
    try:
        cs = load_canaries(CANARIES)
        return run_canaries(server.origin, cs, run_id, trace, "start"), run_canaries(server.origin, cs, run_id, trace, "end")
    finally:
        server.stop()


CFG = "qwen35-4b/gguf/Q4_K_M"


def test_the_first_observation_is_stored_and_later_ones_must_match(tmp_path):
    store = ExpectedStore(tmp_path / "canary_expected.json")
    s1, e1 = observe(tmp_path, "r1")
    start = check_start(store, CFG, s1)
    assert start["passed"] and start["first"] and store.entries() == []              # not stored until the end agrees
    end = check_end(store, CFG, s1, e1, "r1", "2026-12-02T00:00:00Z")
    assert end["first"] and len(store.entries()) == 1
    entry = store.entries()[0]
    assert entry["hash"] == s1.hash and entry["first_run_id"] == "r1" and set(entry["per_prompt"]) == {p["id"] for p in s1.per_prompt}

    s2, e2 = observe(tmp_path, "r2")                                                 # a later run, same config and sampler
    assert check_start(store, CFG, s2)["first"] is False
    assert check_end(store, CFG, s2, e2, "r2", "2026-12-02T01:00:00Z")["first"] is False
    assert len(store.entries()) == 1


def test_drift_at_the_start_names_the_prompts_that_changed(tmp_path):
    store = ExpectedStore(tmp_path / "canary_expected.json")
    s1, e1 = observe(tmp_path, "r1")
    check_start(store, CFG, s1)
    check_end(store, CFG, s1, e1, "r1", "t")
    DRIFT["on"] = True
    s2, _ = observe(tmp_path, "r2")
    with pytest.raises(CanaryMismatch, match="drift") as exc:
        check_start(store, CFG, s2)
    assert exc.value.details["phase"] == "start" and set(exc.value.details["prompts"]) == {"arith", "tool-weather", "no-tool-needed",
                                                                                          "tool-result-followup", "countdown"}


def test_drift_inside_a_run_is_caught_and_stores_nothing(tmp_path):
    store = ExpectedStore(tmp_path / "canary_expected.json")
    server, trace = serve(tmp_path)
    try:
        cs = load_canaries(CANARIES)
        start = run_canaries(server.origin, cs, "r1", trace, "start")
        DRIFT["on"] = True
        end = run_canaries(server.origin, cs, "r1", trace, "end")
    finally:
        server.stop()
    with pytest.raises(CanaryMismatch, match="between start and end"):
        check_end(store, CFG, start, end, "r1", "t")
    assert store.entries() == []


def test_expectations_are_per_config_and_per_thinking_mode(tmp_path):
    store = ExpectedStore(tmp_path / "canary_expected.json")
    s0, e0 = observe(tmp_path, "r1")
    check_end(store, CFG, s0, e0, "r1", "t")
    assert check_start(store, "qwen35-4b/mlx/4bit-gs64", s0)["first"] is True       # another config
    thinking = make_spec(enable_thinking=True).sampling_for(0)
    server = InProcessServer(app_factory(CFG, thinking, tmp_path / "t.jsonl"), free_port())
    try:
        st = run_canaries(server.origin, load_canaries(CANARIES), "r2", tmp_path / "t.jsonl", "start")
    finally:
        server.stop()
    assert st.sampler["enable_thinking"] is True and st.sampler != s0.sampler
    assert check_start(store, CFG, st)["first"] is True                             # thinking-on is its own arm


def test_a_changed_canary_set_is_not_matched_against_an_old_expectation(tmp_path):
    store = ExpectedStore(tmp_path / "canary_expected.json")
    s, e = observe(tmp_path, "r1")
    check_end(store, CFG, s, e, "r1", "t")
    assert store.find(CFG, s.sampler, "0" * 64) is None
    with pytest.raises(CanaryError, match="already exists"):
        store.add(CFG, s, "r9", "t")                                                 # expectations are never overwritten


def test_a_damaged_store_is_rejected(tmp_path):
    p = tmp_path / "canary_expected.json"
    p.write_text(json.dumps({"schema": "something/else", "entries": []}))
    with pytest.raises(CanaryError, match="unknown schema"):
        ExpectedStore(p).entries()
