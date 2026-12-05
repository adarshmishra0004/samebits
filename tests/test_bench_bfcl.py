"""BFCL adapter test: BFCL's own handler + generation loop + official evaluator, against a scripted fake proxy.
Needs bfcl_eval (``.venv-bench``); skipped elsewhere:  .venv-bench/bin/python -m pytest tests/test_bench_bfcl.py"""
from __future__ import annotations

import json

import httpx
import pytest

pytest.importorskip("bfcl_eval", reason="bfcl_eval lives in .venv-bench")

from samebits.bench import bfcl_adapter as ba   # noqa: E402

SEEN: list[tuple[dict, dict]] = []


def fake_proxy(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    SEEN.append((dict(request.headers), body))
    msg = {"role": "assistant", "content": "I cannot help with that using the available functions."}
    return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                                     "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


@pytest.fixture(scope="module")
def shared_dir(tmp_path_factory):
    """bfcl_eval reads BFCL_PROJECT_ROOT once per process: every test of this module uses the same run folder."""
    return tmp_path_factory.mktemp("bfcl_run")


@pytest.fixture(scope="module")
def run(shared_dir):
    out = shared_dir / "results.jsonl"
    ba.TEST_TRANSPORT = httpx.MockTransport(fake_proxy)
    summary = ba.run_bfcl(proxy_url="http://proxy.invalid", run_id="RUN1", seed=3,
                          categories=["irrelevance", "live_relevance", "multi_turn_base"], out_path=out,
                          limit_per_category=2)
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    yield summary, recs, out
    ba.TEST_TRANSPORT = None


def test_results_follow_the_contract(run):
    summary, recs, out = run
    assert len(recs) == 6 and summary["episodes"] == 6
    for r in recs:
        for k in ("episode_id", "item_id", "category", "seed", "official", "success", "n_model_calls", "expected"):
            assert k in r
        assert isinstance(r["success"], bool) and r["seed"] == 3
        assert r["episode_id"] == f"bfcl:{r['item_id']}:s3"


def test_official_scorer_decides_success(run):
    _, recs, _ = run
    by = {r["item_id"]: r for r in recs}
    # a model that never calls a function: right for irrelevance, wrong where a call is expected
    assert by["irrelevance_0"]["success"] is True
    assert by["live_relevance_0-0-0"]["success"] is False and by["live_relevance_0-0-0"]["official"]["valid"] is False
    assert by["multi_turn_base_0"]["success"] is False
    assert by["multi_turn_base_0"]["expected"]["raw"]                 # the official ground-truth calls


def test_expected_follows_the_contract(run):
    """CONTRACTS §6 / docs/METRICS.md: the same `expected` form for every category."""
    _, recs, _ = run
    by = {r["item_id"]: r for r in recs}
    irr = by["irrelevance_0"]["expected"]
    assert irr["calls"] == [] and irr["needs_tool"] is False and irr["raw"] == {"expect_no_call": True}
    rel = by["live_relevance_0-0-0"]["expected"]
    assert rel["calls"] is None and rel["needs_tool"] is True and rel["arg_exact"] is None and rel["wrong_tool"] is None
    mt = by["multi_turn_base_0"]["expected"]
    assert mt["needs_tool"] is True and mt["arg_exact"] is None and mt["wrong_tool"] is None      # state-checked
    assert [c["name"] for c in mt["calls"][:3]] == ["cd", "mkdir", "mv"]                           # ground truth, parsed
    assert mt["calls"][0]["arguments"] == {"folder": "document"}


def test_single_turn_ground_truth_becomes_calls_and_arg_exact_is_the_official_verdict():
    gt = [{"ChaDri.change_drink": {"drink_id": ["latte"], "new_preferences": [{"size": ["large"]}], "unit": ["", "mug"]}},
          {"get_current_weather": {"location": ["Beijing, China", "Beijing"], "opt": [""]}}]
    calls = ba.single_turn_calls(gt)
    assert calls[0]["name"] == "ChaDri_change_drink"                    # '.' -> '_': the name the model sees
    assert calls[0]["arguments"] == {"drink_id": "latte", "new_preferences": {"size": "large"}, "unit": "mug"}
    assert calls[1] == {"name": "get_current_weather", "arguments": {"location": "Beijing, China"}}   # optional-only: left out
    ok = ba._expected("live_simple", "live_simple_0-0-0", {"live_simple_0-0-0": gt}, None, True)
    bad = ba._expected("live_simple", "live_simple_0-0-0", {"live_simple_0-0-0": gt}, None, False)
    assert ok["needs_tool"] is True and ok["arg_exact"] is True and bad["arg_exact"] is False and ok["raw"] == gt


def test_multi_turn_calls_are_parsed_with_positional_arguments():
    docs = [{"name": "sort", "parameters": {"properties": {"file_name": {}}}}]
    calls = ba.multi_turn_calls([["cd(folder='x')", "sort('a.pdf')"], [], ["grep(file_name='a', pattern='b c')"]], docs)
    assert calls == [{"name": "cd", "arguments": {"folder": "x"}}, {"name": "sort", "arguments": {"file_name": "a.pdf"}},
                     {"name": "grep", "arguments": {"file_name": "a", "pattern": "b c"}}]


# ---------------------------------------------------------------- infrastructure failures are never scored
def run_with(handler, out_dir, category="live_irrelevance", n=3):
    ba.TEST_TRANSPORT = httpx.MockTransport(handler)
    ba.RETRY_SLEEP_S = 0.0
    try:
        return ba.run_bfcl(proxy_url="http://proxy.invalid", run_id="RUNX", seed=0, categories=[category],
                           out_path=out_dir / f"results-{category}.jsonl", workdir=out_dir / "bfcl", limit_per_category=n)
    finally:
        ba.TEST_TRANSPORT = None
        ba.RETRY_SLEEP_S = 3.0


@pytest.mark.parametrize("make", [
    lambda r: httpx.Response(503, text="busy"),                  # still failing after the retries
    lambda r: httpx.Response(500, text="llama-server died"),     # the proxy failed on its side
    lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")),
    lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("timeout")),
], ids=["503", "500", "connection-refused", "timeout"])
def test_a_proxy_failure_aborts_the_adapter_and_scores_nothing(shared_dir, run, make):
    from samebits.errors import InfrastructureError

    calls = []

    def handler(request):
        calls.append(1)
        return make(request)

    with pytest.raises(InfrastructureError):
        run_with(handler, shared_dir)
    assert not (shared_dir / "results-live_irrelevance.jsonl").exists()   # nothing was written as a model failure
    assert len(calls) <= 4                                        # aborted at the first failing item, not after all 3


def test_a_proxy_refusal_is_a_harness_bug_not_a_model_failure(shared_dir, run):
    from samebits.errors import InfrastructureError

    with pytest.raises(RuntimeError, match="harness error") as e:
        run_with(lambda r: httpx.Response(400, text="chat template error"), shared_dir)
    assert not isinstance(e.value, InfrastructureError)
    assert not (shared_dir / "results-live_irrelevance.jsonl").exists()


def test_a_crossed_window_is_the_models_failure_and_the_run_goes_on(shared_dir, run):
    """Deviation 2026-12-05 (Decision 15): the proxy's ``context_window_exceeded`` ends that item only. BFCL records it
    as the item's answer ("Error during inference"), the official scorer marks it wrong, and the next item runs."""
    err = {"error": {"message": "context_window_exceeded: prompt 84573 + max_tokens 2048 = 86621 tokens cross the "
                                "registered bfcl window of 65536", "type": "context_window_exceeded"}}
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json=err)

    summary = run_with(handler, shared_dir, category="live_multiple", n=2)
    assert summary["episodes"] == 2 and len(calls) == 2                       # one refusal per item, no retry, no abort
    recs = [json.loads(x) for x in (shared_dir / "results-live_multiple.jsonl").read_text().splitlines()]
    assert all(r["success"] is False for r in recs)
    assert all(r["meta"]["inference_error"] and r["meta"]["context_window_exceeded"] for r in recs)


def test_any_other_refusal_still_stops_the_adapter(shared_dir, run):
    err = {"error": {"message": "prompt does not fit llama-server's context", "type": "context_length_exceeded"}}
    with pytest.raises(RuntimeError, match="harness error"):
        run_with(lambda r: httpx.Response(400, json=err), shared_dir, category="live_simple", n=1)
    assert not (shared_dir / "results-live_simple.jsonl").exists()


def test_a_transient_503_is_retried_on_the_same_turn_and_logged(shared_dir, run):
    answers = [httpx.Response(503, text="busy")]

    def handler(request):
        if answers:
            return answers.pop(0)
        resp = fake_proxy(request)
        SEEN.pop()                                  # keep the module-wide record to the main run's calls
        return resp

    summary = run_with(handler, shared_dir, category="live_parallel", n=2)
    assert summary["episodes"] == 2
    recs = [json.loads(x) for x in (shared_dir / "results-live_parallel.jsonl").read_text().splitlines()]
    assert recs[0]["meta"]["infra_retries"][0]["reason"] == "http_503"


def test_the_subset_is_seeded_stratified_and_capped():
    ids = {"multi_turn_base": [f"m{i}" for i in range(40)], "irrelevance": [f"i{i}" for i in range(100)],
           "live_relevance": [f"r{i}" for i in range(16)]}
    a = ba.make_subset(0, list(ids), ids)
    assert a == ba.make_subset(0, list(ids), ids) and a["items"] != ba.make_subset(1, list(ids), ids)["items"]
    assert a["taken"] == {"multi_turn_base": 15, "irrelevance": 25, "live_relevance": 16}     # 15 / 25 / all if fewer
    assert len({(i["category"], i["id"]) for i in a["items"]}) == 56


def test_the_committed_subset_matches_the_recorded_hash():
    import hashlib
    import yaml

    cfg = yaml.safe_load((ba.gemini.repo_root() / "configs" / "benchmarks.yaml").read_text())["bfcl"]["subset"]
    blob = (ba.gemini.repo_root() / cfg["path"]).read_bytes()
    assert hashlib.sha256(blob).hexdigest() == cfg["sha256"]
    assert len(json.loads(blob)["items"]) == cfg["n"] == sum(cfg["taken"].values())


def test_every_call_goes_to_the_proxy_with_contract_headers(run):
    _, recs, _ = run
    assert SEEN, "the handler must have called the (fake) proxy"
    for h, body in SEEN:
        assert h["x-samebits-run"] == "RUN1" and h["x-samebits-bench"] == "bfcl"
        assert h["x-samebits-episode"] == f"bfcl:{h['x-samebits-item']}:s3"
        assert body["model"] == "qwen35" and body["messages"]
    per_item: dict[str, list[int]] = {}
    for h, _ in SEEN:
        per_item.setdefault(h["x-samebits-item"], []).append(int(h["x-samebits-turn"]))
    assert all(turns == list(range(len(turns))) for turns in per_item.values())      # 0-based, consecutive
    by = {r["item_id"]: r for r in recs}
    assert by["multi_turn_base_0"]["n_model_calls"] == len(per_item["multi_turn_base_0"]) > 1
    assert by["irrelevance_0"]["n_model_calls"] == 1


def test_function_tools_are_sent_as_openai_tools(run):
    assert any(body.get("tools") for _, body in SEEN)
    assert all(body.get("tool_choice") in (None, "auto") for _, body in SEEN)      # never forced


def test_bfcl_writes_inside_the_run_dir_not_third_party(run):
    _, _, out = run
    assert (out.parent / "bfcl" / "result").is_dir() and (out.parent / "bfcl" / "score").is_dir()


def test_rerun_is_resumable_and_does_not_duplicate(run):
    _, recs, out = run
    n_seen = len(SEEN)
    s2 = ba.run_bfcl(proxy_url="http://proxy.invalid", run_id="RUN1", seed=3,
                     categories=["irrelevance", "live_relevance", "multi_turn_base"], out_path=out, limit_per_category=2)
    assert s2["episodes"] == 0 and len(SEEN) == n_seen
    assert len(out.read_text().splitlines()) == len(recs)
