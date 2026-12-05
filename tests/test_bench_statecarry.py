"""StateCarry tests: deterministic generation, the structure of a task, exact-match scoring, resumable runs.
Uses a character-level fake tokenizer (no model files); the real-tokenizer check is skipped if it is not on disk."""
from __future__ import annotations

import hashlib
import json
import random

import httpx
import pytest

from samebits.bench import statecarry as sc
from samebits.bench.common import ProxyClient
from samebits.chat import ChatRenderer


@pytest.fixture
def renderer(fake_tokenizer):
    return ChatRenderer(fake_tokenizer)


def small_dataset(renderer, n=4, target=6000):
    # with the char-level fake tokenizer one "token" is one character
    return sc.generate("", buckets={"t": target}, tasks_per_bucket=n, renderer=renderer)


def test_generation_is_deterministic(renderer):
    a = small_dataset(renderer, n=4)
    b = small_dataset(renderer, n=4)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert [t["scenario"] for t in a["tasks"]] == ["booking", "order", "ticket", "account"]


def test_prompt_length_is_within_tolerance(renderer):
    for target in (4000, 9000):
        t = sc.make_task("t", 1, renderer, target=target)
        assert abs(t["prompt_tokens"] - target) <= target * sc.TOLERANCE
        assert len(renderer.render(t["messages"], sc.TOOLS).ids) == t["prompt_tokens"]


def test_task_structure_buries_the_value_under_filler(renderer):
    for i in range(4):
        t = sc.make_task("t", i, renderer, target=5000)
        msgs = t["messages"]
        assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
        early = json.dumps(msgs[:5])
        later = json.dumps(msgs[5:-1])
        final_user = msgs[-1]["content"]
        for k, v in t["expected"]["arguments"].items():
            if k in t["distractors"]:                          # a buried value
                s = str(v)
                assert s in early                                # the early tool result holds it
                assert s not in later                            # ... and no filler ever repeats it
                assert s not in final_user                       # ... and the final request does not give it away
        assert t["n_filler_turns"] >= 3
        # alternating tool call / tool result structure in the filler
        for j, m in enumerate(msgs):
            if m["role"] == "assistant" and m.get("tool_calls"):
                assert msgs[j + 1]["role"] == "tool" and msgs[j + 1]["tool_call_id"] == m["tool_calls"][0]["id"]
        # the expected tool exists in the tool list
        assert t["expected"]["name"] in {x["function"]["name"] for x in sc.TOOLS}


def test_distractors_are_near_misses_of_the_same_format(renderer):
    rng = random.Random(1)
    for v in ("KX7P2Q", "pay_a1B2c3D4e5F6", 482913, 184.37, "5083391274"):
        for _ in range(30):
            d = sc.near_miss(v, rng)
            assert d != v and type(d) is type(v)
            if isinstance(v, (str, int)) and not isinstance(v, float):
                assert len(str(d)) == len(str(v))
    t = sc.make_task("t", 0, renderer, target=5000)
    flat = json.dumps(t["messages"][5:-1])
    assert any(d in flat for d in t["distractors"]["booking_code"])      # distractors really are in the filler


# ------------------------------------------------------------------ scoring
def task_for(name, args, dist=None):
    return {"expected": {"name": name, "arguments": args}, "distractors": dist or {}}


def msg(*calls):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a) if not isinstance(a, str) else a}}
        for i, (n, a) in enumerate(calls)]}


def test_scoring_exact_match_and_typed_arguments():
    t = task_for("issue_refund", {"payment_id": "pay_abc", "amount": 184.37}, {"payment_id": ["pay_abd"], "amount": [184.38]})
    assert sc.score_message(t, msg(("issue_refund", {"payment_id": "pay_abc", "amount": 184.37})))["match"] is True
    assert sc.score_message(t, msg(("issue_refund", {"payment_id": "pay_abc", "amount": "184.37"})))["match"] is False   # wrong type
    v = sc.score_message(t, msg(("issue_refund", {"payment_id": "pay_abd", "amount": 184.37})))
    assert v["match"] is False and v["picked_distractor"] == ["payment_id"] and v["name_ok"] is True
    assert sc.score_message(t, msg(("cancel_booking", {"booking_code": "x"})))["wrong_tool"] is True
    assert sc.score_message(t, {"role": "assistant", "content": "Sure!"})["called_tool"] is False


def test_scoring_requires_exactly_one_call_but_reports_lenient_match():
    t = task_for("close_ticket", {"ticket_id": 482913})
    two = sc.score_message(t, msg(("close_ticket", {"ticket_id": 482913}), ("close_ticket", {"ticket_id": 482931})))
    assert two["match"] is False and two["any_call_matches"] is True and two["n_calls"] == 2
    assert sc.score_message(t, msg(("close_ticket", {"ticket_id": 482913.0})))["match"] is True       # int == float value
    assert sc.score_message(t, msg(("close_ticket", {"ticket_id": 482913, "extra": 1})))["match"] is False
    assert sc.score_message(t, msg(("close_ticket", "{not json")))["match"] is False


# ------------------------------------------------------------------ dataset file + run
def test_dataset_roundtrip_and_sha256(renderer, tmp_path):
    doc = small_dataset(renderer, n=2, target=3000)
    out, sha = tmp_path / "ds.json", tmp_path / "ds.sha256"
    digest = sc.write_dataset(doc, out, sha)
    assert digest == hashlib.sha256(out.read_bytes()).hexdigest() and sha.read_text().split()[0] == digest
    assert sc.load_dataset(out, sha)["tasks"][0]["id"] == doc["tasks"][0]["id"]
    out.write_bytes(out.read_bytes() + b" ")
    with pytest.raises(ValueError, match="sha256"):
        sc.load_dataset(out, sha)


def test_run_scores_via_proxy_with_headers_and_is_resumable(renderer, tmp_path):
    doc = small_dataset(renderer, n=3, target=3000)
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((request.headers, body))
        # a "model" that answers correctly for the first task only
        task = next(t for t in doc["tasks"] if t["messages"] == body["messages"])
        call = task["expected"] if task["index"] == 0 else {"name": "get_weather", "arguments": {"city": "Lisbon"}}
        m = {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {
            "name": call["name"], "arguments": json.dumps(call["arguments"])}}]}
        return httpx.Response(200, json={"choices": [{"index": 0, "message": m, "finish_reason": "tool_calls"}], "usage": {}})

    proxy = ProxyClient("http://x", transport=httpx.MockTransport(handler))
    out = tmp_path / "results.jsonl"
    s = sc.run_statecarry(proxy_url="http://x", run_id="R", seed=1, out_path=out, dataset=doc, proxy_client=proxy)
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert s["episodes"] == 3 and [r["success"] for r in recs] == [True, False, False]
    assert recs[0]["episode_id"] == "statecarry:sc-t-00:s1" and recs[0]["category"] == "t" and recs[0]["n_model_calls"] == 1
    assert recs[0]["expected"]["calls"][0]["name"] == "cancel_booking"
    assert recs[0]["expected"]["needs_tool"] is True and recs[0]["expected"]["raw"]["name"] == "cancel_booking"
    h = seen[0][0]
    assert (h["x-samebits-bench"], h["x-samebits-turn"], h["x-samebits-item"]) == ("statecarry", "0", "sc-t-00")
    assert seen[0][1]["tools"] == doc["tools"] and "tool_choice" not in seen[0][1]     # never forced
    again = sc.run_statecarry(proxy_url="http://x", run_id="R", seed=1, out_path=out, dataset=doc, proxy_client=proxy)
    assert again["episodes"] == 0 and len(seen) == 3


def test_published_dataset_matches_its_sha256_and_has_150_tasks():
    if not sc.DATA_FILE.exists():
        pytest.skip("data/statecarry/statecarry-v1.json not generated yet")
    ds = sc.load_dataset()                                   # raises on sha mismatch
    assert len(ds["tasks"]) == 150
    per = {}
    for t in ds["tasks"]:
        per[t["bucket"]] = per.get(t["bucket"], 0) + 1
        assert abs(t["prompt_tokens"] - t["target_tokens"]) <= t["target_tokens"] * sc.TOLERANCE
    assert per == {"4k": 30, "8k": 30, "16k": 30, "32k": 30, "64k": 30}
    assert len({t["id"] for t in ds["tasks"]}) == 150
