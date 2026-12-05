"""tau2 adapter integration tests: real tau2 code with the mock simulator and a scripted fake proxy.
They need tau2 (``.venv-bench``) and are skipped elsewhere:  .venv-bench/bin/python -m pytest tests/test_bench_tau2_integration.py"""
from __future__ import annotations

import json

import httpx
import pytest

from samebits.bench import tau2_adapter as ta
from samebits.bench.common import ProxyClient, set_episode
from samebits.gemini import GuardedGemini

tau2 = pytest.importorskip("tau2", reason="tau2 lives in .venv-bench")
litellm = pytest.importorskip("litellm")


def scripted_agent(domain_calls):
    """Fake proxy: replies with scripted tool calls then a closing sentence."""
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((request.headers, body))
        n_tool_msgs = sum(1 for m in body["messages"] if m["role"] == "tool")
        if n_tool_msgs < len(domain_calls):
            name, args = domain_calls[n_tool_msgs]
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"call_{n_tool_msgs}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
            fin = "tool_calls"
        else:
            msg, fin = {"role": "assistant", "content": "All done."}, "stop"
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                                         "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
    return handler, seen


@pytest.fixture
def restore_llm():
    import tau2.utils.llm_utils as lu
    saved = (litellm.completion, lu.completion, lu.get_response_cost)
    yield
    litellm.completion, lu.completion, lu.get_response_cost = saved
    set_episode(None)


def run_items(tmp_path, items, handler, **kw):
    proxy = ProxyClient("http://x", transport=httpx.MockTransport(handler))
    out = tmp_path / "runs" / "R" / "results.jsonl"
    summary = ta.run_tau2(proxy_url="http://x", run_id="R", seed=0, items=items, out_path=out,
                          sim=GuardedGemini(mode="mock"), proxy_client=proxy, **kw)
    return summary, [json.loads(x) for x in out.read_text().splitlines()]


def test_mock_domain_episode_end_to_end(tmp_path, restore_llm):
    handler, seen = scripted_agent([("create_task", {"user_id": "user_1", "title": "Important Meeting"})])
    summary, [rec] = run_items(tmp_path, [{"domain": "mock", "task_id": "create_task_1"}], handler)
    assert rec["success"] is True and rec["official"]["reward"] == 1.0
    assert rec["episode_id"] == "tau2:mock/create_task_1:s0" and rec["category"] == "mock"
    assert rec["n_model_calls"] == len(seen) >= 2
    assert rec["sim_calls"] >= 1 and rec["sim_cache_hits"] == 0 and rec["sim_cost_usd"] == 0.0
    assert rec["expected"]["calls"][0]["name"] == "create_task" and rec["expected"]["needs_tool"] is True
    assert rec["expected"]["raw"]["actions"][0]["name"] == "create_task"
    assert rec["meta"]["termination_reason"] in ("user_stop", "agent_stop")
    # every request carried the contract headers, turn counting from 0
    assert [h["x-samebits-turn"] for h, _ in seen] == [str(i) for i in range(len(seen))]
    assert all(h["x-samebits-bench"] == "tau2" and h["x-samebits-run"] == "R" for h, _ in seen)
    assert all(h["x-samebits-episode"] == "tau2:mock/create_task_1:s0" for h, _ in seen)
    # the agent request carried the domain tools, never a Gemini key
    assert any(b.get("tools") for _, b in seen)
    assert summary["sim_mode"] == "mock" and summary["sim_real_calls"] == 0


def test_a_crossed_window_is_a_failed_episode_and_the_run_goes_on(tmp_path, restore_llm):
    """Deviation 2026-12-05 (Decision 15): the proxy's ``context_window_exceeded`` ends that episode with reward 0
    (tau2's own rule for a premature end) and the next episode runs."""
    ok, _ = scripted_agent([("create_task", {"user_id": "user_1", "title": "Important Meeting"})])
    refused = []

    def handler(request):
        if json.loads(request.content).get("tools") and not refused:     # the first agent call of the first episode
            refused.append(1)
            return httpx.Response(400, json={"error": {"type": "context_window_exceeded", "message":
                                  "context_window_exceeded: prompt 64000 + max_tokens 2048 cross the registered tau2 window"}})
        return ok(request)

    items = [{"domain": "mock", "task_id": "create_task_1"}, {"domain": "mock", "task_id": "create_task_1", "split": "base"}]
    summary, recs = run_items(tmp_path, items[:1], handler)
    [rec] = recs
    assert rec["success"] is False and rec["official"]["reward"] == 0.0
    assert rec["meta"]["termination_reason"] == "context_window_exceeded"
    assert rec["meta"]["error"].startswith("context_window_exceeded")
    assert summary["episodes"] == 1


def test_failed_agent_gets_success_false_and_run_resumes(tmp_path, restore_llm):
    handler, seen = scripted_agent([])
    items = [{"domain": "mock", "task_id": "create_task_1"}]
    _, [rec] = run_items(tmp_path, items, handler)
    assert rec["success"] is False and rec["official"]["db_check"]["db_match"] is False
    n = len(seen)
    summary, recs = run_items(tmp_path, items, handler)      # same results.jsonl: nothing re-run
    assert summary["episodes"] == 0 and len(recs) == 1 and len(seen) == n


def test_litellm_is_blocked_for_everything_else_after_install(tmp_path, restore_llm):
    handler, _ = scripted_agent([])
    run_items(tmp_path, [{"domain": "mock", "task_id": "create_task_1"}], handler)
    with pytest.raises(ta.BlockedModelError):
        litellm.completion(model="gemini/gemini-3.5-flash-lite", messages=[{"role": "user", "content": "x"}])
    with pytest.raises(ta.BlockedModelError):
        import tau2.utils.llm_utils as lu
        lu.completion(model="gpt-5.4-mini-2026-03-17", messages=[{"role": "user", "content": "x"}])


def test_judge_free_scoring_never_calls_a_judge(tmp_path, restore_llm):
    """Retail tasks with NL assertions and airline COMMUNICATE facts must be scored with no LLM judge call."""
    from tau2.run import get_tasks

    retail = next(t for t in get_tasks("retail") if t.evaluation_criteria.nl_assertions)
    airline = get_tasks("airline")[0]
    scored, n = ta.strip_nl_assertions(retail)
    assert n == len(retail.evaluation_criteria.nl_assertions) > 0
    assert "NL_ASSERTION" not in [b.value for b in scored.evaluation_criteria.reward_basis]
    assert "NL_ASSERTION" in [b.value for b in retail.evaluation_criteria.reward_basis]     # original untouched

    handler, seen = scripted_agent([])
    items = [{"domain": "retail", "task_id": str(retail.id)}, {"domain": "airline", "task_id": str(airline.id)}]
    _, recs = run_items(tmp_path, items, handler)       # any judge call would raise BlockedModelError -> crash record
    assert [r["meta"]["error"] for r in recs] == [None, None]
    assert recs[0]["meta"]["nl_assertions_skipped"] == n and recs[0]["meta"]["scorer"]["nl_assertions"] == "skipped"
    assert recs[1]["meta"]["scorer"]["communicate"] == "substring"
    assert all(h["x-samebits-bench"] == "tau2" for h, _ in seen)


def test_a_proxy_refusal_is_a_harness_bug_and_is_not_scored(tmp_path, restore_llm):
    """A 400 from the proxy is not the model's doing: the adapter stops with an error, nothing is written as a failure."""
    from samebits.bench.common import ProxyBadRequest
    from samebits.errors import InfrastructureError

    with pytest.raises(ProxyBadRequest) as e:
        run_items(tmp_path, [{"domain": "mock", "task_id": "create_task_1"}], lambda r: httpx.Response(400, text="bad request"))
    assert not isinstance(e.value, InfrastructureError)
    assert not (tmp_path / "runs" / "R" / "results.jsonl").exists()


@pytest.mark.parametrize("handler", [
    lambda r: httpx.Response(503, text="busy"),
    lambda r: httpx.Response(500, text="the model server crashed"),
    lambda r: (_ for _ in ()).throw(httpx.ConnectError("connection refused")),
    lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("timed out")),
], ids=["503", "500", "connection-refused", "timeout"])
def test_a_proxy_failure_aborts_the_adapter_instead_of_scoring_a_failure(tmp_path, restore_llm, handler):
    from samebits.errors import InfrastructureError

    proxy = ProxyClient("http://x", retry_sleep=0, transport=httpx.MockTransport(handler))
    with pytest.raises(InfrastructureError):
        ta.run_tau2(proxy_url="http://x", run_id="R", seed=0, items=[{"domain": "mock", "task_id": "create_task_1"}],
                    out_path=tmp_path / "results.jsonl", sim=GuardedGemini(mode="mock"), proxy_client=proxy)
    assert not (tmp_path / "results.jsonl").exists()          # the episode is not a model failure: nothing was written


@pytest.mark.parametrize("exc_name", ["GeminiError", "GeminiHTTPError"])
def test_a_simulator_failure_aborts_the_adapter_instead_of_scoring_a_failure(tmp_path, restore_llm, exc_name):
    """Every GeminiError inside an episode (CONTRACTS §6): exit 75, never a model failure."""
    from samebits import gemini
    from samebits.errors import InfrastructureError

    def boom(messages, tools):
        raise (gemini.GeminiHTTPError(503, "unavailable") if exc_name == "GeminiHTTPError" else getattr(gemini, exc_name)("refused"))

    handler, _ = scripted_agent([])
    proxy = ProxyClient("http://x", transport=httpx.MockTransport(handler))
    with pytest.raises(InfrastructureError) as e:
        ta.run_tau2(proxy_url="http://x", run_id="R", seed=0, items=[{"domain": "mock", "task_id": "create_task_1"}],
                    out_path=tmp_path / "results.jsonl", sim=GuardedGemini(mode="mock", mock_responder=boom), proxy_client=proxy)
    assert exc_name in str(e.value)
    assert not (tmp_path / "results.jsonl").exists()


def test_a_refused_budget_stops_the_batch_it_is_not_retried(tmp_path, restore_llm):
    """BudgetExceeded: fatal (exit 76), not infrastructure (75). The message names the cap."""
    from samebits import gemini
    from samebits.errors import BatchStop, InfrastructureError, exit_code_for

    def refuse(messages, tools):
        raise gemini.BudgetExceeded("refused: phase 'pilot' cap $2.0000; spent $1.9990 + worst case $0.0120 would cross it")

    handler, _ = scripted_agent([])
    proxy = ProxyClient("http://x", transport=httpx.MockTransport(handler))
    with pytest.raises(BatchStop, match=r"cap \$2\.0000") as e:
        ta.run_tau2(proxy_url="http://x", run_id="R", seed=0, items=[{"domain": "mock", "task_id": "create_task_1"}],
                    out_path=tmp_path / "results.jsonl", sim=GuardedGemini(mode="mock", mock_responder=refuse), proxy_client=proxy)
    assert not isinstance(e.value, InfrastructureError) and exit_code_for(e.value) == 76
    assert not (tmp_path / "results.jsonl").exists()


def test_an_infrastructure_error_that_tau2_swallows_still_aborts(tmp_path, restore_llm):
    """The dispatcher remembers an infrastructure failure, so an episode in which a library swallowed it is not scored."""
    from samebits.errors import InfrastructureError

    proxy = ProxyClient("http://x", retry_sleep=0, transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    sim = GuardedGemini(mode="mock")
    disp = ta.Dispatcher(proxy, sim)
    disp.infra_error = None
    with pytest.raises(Exception):
        disp(model=ta.AGENT_PREFIX + "m", messages=[{"role": "user", "content": "hi"}])
    assert isinstance(disp.infra_error, InfrastructureError)


def test_the_expected_record_counts_only_assistant_actions(tmp_path, restore_llm):
    ec = {"actions": [
        {"action_id": "a", "requestor": "assistant", "name": "get_user_details", "arguments": {"user_id": "u1"}, "compare_args": ["user_id"]},
        {"action_id": "b", "requestor": "user", "name": "toggle_airplane_mode", "arguments": {}},
        {"action_id": "c", "requestor": "assistant", "name": "cancel_reservation", "arguments": {"reservation_id": "R1"}}],
        "nl_assertions": None, "communicate_info": None, "env_assertions": None, "reward_basis": ["DB"]}
    exp = ta.build_expected("airline", ec)
    assert [c["name"] for c in exp["calls"]] == ["get_user_details", "cancel_reservation"]       # the user's action is dropped
    assert exp["calls"][0]["compare_args"] == ["user_id"] and "compare_args" not in exp["calls"][1]
    assert exp["needs_tool"] is True and exp["raw"]["actions"][1]["name"] == "toggle_airplane_mode"
    # the domain's lookup tools are never "wrong"; its state-changing tools are
    assert "get_reservation_details" in exp["allowed_tools"] and "cancel_reservation" not in exp["allowed_tools"]
    assert ta.build_expected("telecom", {"actions": [{"requestor": "user", "name": "x", "arguments": {}}]})["needs_tool"] is False


def test_arg_calls_are_the_state_changing_actions_only(tmp_path, restore_llm):
    """Lookups count for needs_tool / called_tool (they stay in `calls`), never for arg_exact (scored in tests/test_score.py)."""
    ec = {"actions": [
        {"action_id": "a", "requestor": "assistant", "name": "get_reservation_details", "arguments": {"reservation_id": "R1"}},
        {"action_id": "b", "requestor": "assistant", "name": "cancel_reservation", "arguments": {"reservation_id": "R1"}}]}
    exp = ta.build_expected("airline", ec)
    assert [c["name"] for c in exp["calls"]] == ["get_reservation_details", "cancel_reservation"]    # both: needs_tool, called_tool
    assert [c["name"] for c in exp["arg_calls"]] == ["cancel_reservation"]                            # only the write: arg_exact
    assert exp["needs_tool"] is True
    lookup_only = ta.build_expected("airline", {"actions": [ec["actions"][0]]})
    assert lookup_only["needs_tool"] is True and lookup_only["arg_calls"] == []
    transfer = ta.build_expected("retail", {"actions": [{"requestor": "assistant", "name": "transfer_to_human_agents", "arguments": {}}]})
    assert transfer["arg_calls"] == [] and transfer["needs_tool"] is True          # GENERIC, not state-changing
    for domain in ("retail", "airline", "telecom"):
        lookups, writes = ta.domain_tools(domain)
        assert writes and not set(lookups) & set(writes)


def test_subset_is_stratified_seeded_and_nested(tmp_path):
    a = ta.make_subset({"retail": 4, "airline": 3, "telecom": 2}, seed=0)
    b = ta.make_subset({"retail": 4, "airline": 3, "telecom": 2}, seed=0)
    big = ta.make_subset({"retail": 8, "airline": 6, "telecom": 5}, seed=0)
    c = ta.make_subset({"retail": 4, "airline": 3, "telecom": 2}, seed=1)
    assert a == b and a["items"] != c["items"]
    assert [i["domain"] for i in a["items"]].count("retail") == 4 and [i["domain"] for i in a["items"]].count("telecom") == 2
    assert all(i in big["items"] for i in a["items"])                       # smaller subset is a prefix of a larger one
    assert len({(i["domain"], i["task_id"]) for i in a["items"]}) == 9      # no duplicates
    assert {d: len(v) for d, v in a["order"].items()} == {"retail": 114, "airline": 50, "telecom": 114}
    d1 = ta.write_subset(a, tmp_path / "x.json")
    d2 = ta.write_subset(b, tmp_path / "y.json")
    assert d1 == d2 and len(d1) == 64
