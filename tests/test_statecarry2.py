"""StateCarry version 2: the generator's rules, the independent solver, scoring and the adapter.

Most tests use a character-level fake tokenizer (one "token" is one character). The last one renders every bucket and
level with the real tokenizer and is skipped if it is not on disk."""
from __future__ import annotations

import collections
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import httpx
import pytest

from samebits.bench import agreement
from samebits.bench import statecarry as v1
from samebits.bench.common import ProxyClient
from samebits.chat import ChatRenderer

from samebits.bench.statecarry2 import checks, generate as g, levels, run as adapter, scenarios as sc, scoring
from samebits.bench.statecarry2.solver import Ambiguous, solve

REPO = Path(__file__).resolve().parents[1]
LONG, SHORT = 24000, 8000                  # characters: room for every level, and too little for the high ones


@pytest.fixture(scope="module")
def renderer():
    spec = importlib.util.spec_from_file_location("samebits_fake_tokenizer", REPO / "tests" / "conftest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return ChatRenderer(module.FakeTokenizer())


@pytest.fixture(scope="module")
def dev(renderer):
    return g.generate_dev(None, buckets={"a": LONG, "b": 2 * LONG}, per_level=4, renderer=renderer)


@pytest.fixture(scope="module")
def studies(renderer):
    buckets = {"a": LONG, "b": 2 * LONG}
    return {t: g.generate_study(None, t, buckets=buckets, per_bucket=12, renderer=renderer) for t in g.TRIPLES}


def calls(task):
    """(tool name, arguments, user turn) of every call in a conversation."""
    out, said = [], ""
    for m in task["messages"]:
        if m["role"] == "user":
            said = m["content"]
        for c in m.get("tool_calls") or []:
            out.append((c["function"]["name"], json.loads(c["function"]["arguments"]), said))
    return out


# --------------------------------------------------------------------------- generation
def test_two_builds_are_byte_identical(renderer, tmp_path):
    for name in ("one", "two"):
        doc = g.generate_study(None, (3, 4, 5), buckets={"a": LONG}, per_bucket=6, renderer=renderer)
        g.write_dataset(doc, tmp_path / name / "set.json")
    assert (tmp_path / "one" / "set.json").read_bytes() == (tmp_path / "two" / "set.json").read_bytes()
    a, b = (g.generate_dev(None, buckets={"a": LONG}, per_level=2, renderer=renderer) for _ in range(2))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert g.load_dataset(tmp_path / "one" / "set.json")["schema"] == g.SCHEMA


def test_the_independent_solver_and_every_check_pass_on_both_sets(dev, studies, renderer):
    for doc in (dev, *studies.values()):
        report = checks.verify(doc, renderer)
        assert report["ok"], report["problems"]
        assert report["events_past_first_half"] == 0
        for task in doc["tasks"]:
            assert solve(task["messages"]) == task["expected"], task["id"]


def test_level_and_scenario_depend_on_the_index_only(studies):
    for triple, doc in studies.items():
        a, b = ([t for t in doc["tasks"] if t["bucket"] == name] for name in ("a", "b"))
        assert [(t["level"], t["scenario"]) for t in a] == [(t["level"], t["scenario"]) for t in b]
        assert collections.Counter(t["level"] for t in a) == {lv: 4 for lv in triple}
        assert [t["expected"] for t in a] != [t["expected"] for t in b]          # the records are drawn per bucket
    with pytest.raises(ValueError, match="consecutive"):
        g.generate_study(None, (1, 3, 5), renderer=object())


def test_the_study_plan_has_ten_tasks_per_level_and_bucket():
    levels = [(3, 4, 5)[i % 3] for i in range(g.TASKS_PER_BUCKET)]
    assert collections.Counter(levels) == {3: 10, 4: 10, 5: 10}
    kinds = collections.Counter((levels[i], sc.ORDER_OF_SCENARIOS[i % 4]) for i in range(g.TASKS_PER_BUCKET))
    assert set(kinds.values()) <= {2, 3} and len(kinds) == 12


def test_the_development_set_is_60_tasks_with_rotating_scenarios():
    plan = g.dev_plan()
    assert len(plan) == 60 and {b for b, *_ in plan} == {"8k", "32k"}
    assert collections.Counter((b, lv) for b, lv, _, _ in plan) == {(b, lv): 6 for b in ("8k", "32k") for lv in g.LEVELS}
    assert collections.Counter(s for *_, s in plan) == {s: 15 for s in sc.ORDER_OF_SCENARIOS}


def test_each_level_has_the_registered_records_and_changes(dev):
    for task in dev["tasks"]:
        s = sc.SCENARIOS[task["scenario"]]
        made = [(n, a, u) for n, a, u in calls(task) if n not in sc.FILLER_TOOLS[s.kind]]
        looked = [a for n, a, _ in made if n == s.lookup]
        sets = [a for n, a, _ in made if n == s.update_tool]
        swaps = [{a["first_" + s.name_key], a["second_" + s.name_key]} for n, a, _ in made if n == s.swap_tool]
        undos = [a for n, a, _ in made if n == s.undo_tool]
        level = task["level"]
        assert len(looked) == g.RECORDS[level] and [n for n, _, _ in made][:len(looked)] == [s.lookup] * len(looked)
        assert (len(sets), len(swaps), len(undos)) == {1: (0, 0, 0), 2: (2, 0, 0), 3: (5, 0, 0), 4: (5, 1, 0), 5: (5, 2, 1)}[level]
        mine = [a for a in sets if a[s.name_key] == task["target"]]
        fields = collections.Counter(a.get("assign") or next(k for k in a if k != s.name_key) for a in mine)
        assert len(mine) == {1: 0, 2: 1}.get(level, 3)
        if level >= 3:
            assert sorted(fields.values()) == [1, 2]                     # three changes, two of them to one value
        if level >= 4:
            assert any(task["target"] in pair for pair in swaps)
        assert all(a[s.name_key] == task["target"] for a in undos)
        asked = sum("assign" in a for a in sets)
        assert abs(len(sets) - 2 * asked) <= 1                           # half stated by the user, half by the desk


def test_a_value_the_desk_assigns_appears_only_in_the_result(dev):
    n = 0
    for task in dev["tasks"]:
        for i, m in enumerate(task["messages"]):
            for c in m.get("tool_calls") or []:
                args = json.loads(c["function"]["arguments"])
                if "assign" in args:
                    value = json.loads(task["messages"][i + 1]["content"])[args["assign"]]
                    assert sc.spell(value) not in task["messages"][i - 1]["content"] + c["function"]["arguments"]
                    n += 1
    assert n > 20


def test_events_in_the_first_half_and_filler_between_and_after(dev):
    for task in dev["tasks"]:
        events = checks.event_turns(task)
        assert events[-1] < len(task["messages"]) / 2 and task["events_in_first_half"]
        assert task["n_filler_after"] >= 1
        assert events[-1] - events[0] > 4 * (len(events) - 1)            # filler sits between them, too


def test_a_short_bucket_puts_the_events_first_and_only_there(renderer):
    task = g.study_task("4k", 2, (3, 4, 5), renderer, target=SHORT)
    assert task["level"] == 5 and not task["events_in_first_half"] and task["n_filler_after"] == task["n_filler_turns"] >= 1
    assert checks.event_turns(task) == [4 * (k + 1) for k in range(task["n_events"])]
    assert checks.problems(task, g.TOLERANCE, renderer) == []
    with pytest.raises(g.DoesNotFit, match="first half"):
        g.study_task("8k", 2, (3, 4, 5), renderer, target=SHORT)
    with pytest.raises(g.DoesNotFit, match="does not fit"):
        g.study_task("4k", 2, (3, 4, 5), renderer, target=3000)


def test_one_tool_list_per_scenario_and_every_argument_described(dev):
    generic = {t["function"]["name"] for t in sc.GENERIC_TOOLS}
    for kind, s in sc.SCENARIOS.items():
        listed = dev["tools"][kind]
        assert listed == sc.tools(kind)
        assert {t["function"]["name"] for t in listed} == {s.lookup, s.update_tool, s.swap_tool, s.undo_tool, s.action,
                                                          s.list_tool} | generic
        for t in listed:
            params = t["function"]["parameters"]
            assert set(params["required"]) <= set(params["properties"])
            assert all(p["description"].strip() for p in params["properties"].values()), t["function"]["name"]
    assert "not the nickname" in json.dumps(dev["tools"]["account"])
    for task in dev["tasks"]:
        assert {n for n, _, _ in calls(task)} <= {t["function"]["name"] for t in dev["tools"][task["scenario"]]}


def test_the_filler_carries_near_misses(dev):
    seen = 0
    for task in dev["tasks"]:
        shown = [v for v in scoring.filler_values(task)]
        seen += any(v in shown for values in task["distractors"].values() for v in values)
    assert seen > len(dev["tasks"]) / 2


def test_the_list_tool_and_its_near_misses_stay_at_every_level(dev):
    """With four records, most of version 1's list rows would name one of them: they are renamed, not dropped."""
    for level in g.LEVELS:
        for kind, s in sc.SCENARIOS.items():
            made = [n for t in dev["tasks"] if (t["level"], t["scenario"]) == (level, kind)
                    for n, _, _ in calls(t) if n in sc.FILLER_TOOLS[kind]]
            assert not made or made.count(s.list_tool) / len(made) > 0.2, (level, kind)


def test_the_checks_notice_a_broken_task(dev, renderer):
    task = next(t for t in dev["tasks"] if t["level"] == 3)
    own = sc.FILLER_TOOLS[task["scenario"]]
    filler = next(i for i, m in enumerate(task["messages"]) if m.get("tool_calls")
                  and m["tool_calls"][0]["function"]["name"] in own and i > len(task["messages"]) // 2)

    def broken(index, text):
        t = copy.deepcopy(task)
        t["messages"][index]["content"] += text
        return " | ".join(checks.problems(t, g.TOLERANCE))

    current = next(iter(task["expected"]["arguments"].values()))
    assert "names a record" in broken(filler - 1, " " + task["records"][0])
    assert "appears after the events" in broken(len(task["messages"]) - 1, f" {current}")
    assert "not a short reply" in broken(4, f" {current}")
    assert checks.problems(task, g.TOLERANCE, renderer) == []


# --------------------------------------------------------------------------- the independent solver
def conversation(*turns, final):
    msgs = [{"role": "system", "content": "s"}]
    for i, (user, name, args, result) in enumerate(turns):
        msgs += [{"role": "user", "content": user},
                 {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function",
                  "function": {"name": name, "arguments": json.dumps(args)}}]},
                 {"role": "tool", "tool_call_id": f"c{i}", "name": name, "content": json.dumps(result)},
                 {"role": "assistant", "content": "Done."}]
    return msgs + [{"role": "user", "content": final}]


def booking(city, code, seat, date):
    return (f"Look up my booking to {city}.", "get_booking", {"passenger_last_name": "Iyer", "destination": city},
            {"status": "found", "booking": {"destination": city, "booking_code": code, "seat": seat, "departure_date": date}})


LIMA, OSAKA = booking("Lima", "AAAAAA", "1A", "2026-10-01"), booking("Osaka", "BBBBBB", "2B", "2026-10-02")
SET = ("Please change the seat on my Lima booking to 3C.", "update_booking", {"destination": "Lima", "seat": "3C"},
       {"status": "updated", "seat": "3C"})
ASKED = ("Please have a new booking code issued for my Lima booking.", "update_booking",
         {"destination": "Lima", "assign": "booking_code"}, {"status": "updated", "booking_code": "CCCCCC"})
SWAP = ("Please swap the seat of my Lima booking with that of my Osaka booking, so that each one gets the other's seat.",
        "swap_booking_values", {"first_destination": "Lima", "second_destination": "Osaka", "field": "seat"}, {"status": "swapped"})
UNDO = ("Please undo the last change to the seat of my Lima booking.", "undo_booking_change",
        {"destination": "Lima", "field": "seat"}, {"status": "reverted"})
ASK = "Please check me in for my Lima booking, using its current booking code, seat and departure date."


def test_the_solver_follows_sets_swaps_and_undos():
    def seat(*turns):
        return solve(conversation(LIMA, OSAKA, *turns, final=ASK))["arguments"]

    assert seat() == {"booking_code": "AAAAAA", "seat": "1A", "departure_date": "2026-10-01"}
    assert seat(SET, ASKED) == {"booking_code": "CCCCCC", "seat": "3C", "departure_date": "2026-10-01"}
    assert seat(SET, SWAP)["seat"] == "2B"
    assert seat(SWAP, SET)["seat"] == "3C"
    assert seat(SWAP, SET, UNDO)["seat"] == "2B"                         # back to what it was just before the set
    assert seat(SET, UNDO)["seat"] == "1A"


def test_the_solver_refuses_what_could_be_read_two_ways():
    with pytest.raises(Ambiguous, match="swap"):
        solve(conversation(LIMA, OSAKA, SET, SWAP, UNDO, final=ASK))
    with pytest.raises(Ambiguous, match="no change"):
        solve(conversation(LIMA, OSAKA, UNDO, final=ASK))
    with pytest.raises(Ambiguous, match="final request"):
        solve(conversation(LIMA, OSAKA, final=ASK + " Or the Osaka one."))
    with pytest.raises(Ambiguous, match="does not name"):
        solve(conversation(LIMA, OSAKA, ("Change my seat to 3C.",) + SET[1:], final=ASK))
    with pytest.raises(Ambiguous, match="differ"):
        solve(conversation(LIMA, OSAKA, (SET[0],) + SET[1:3] + ({"status": "updated", "seat": "4D"},), final=ASK))


# --------------------------------------------------------------------------- scoring
RIGHT = {"payment_id": "pay_CURRENT00001", "amount": 184.37, "pickup_point": "PP-4821"}


def order_task():
    msgs = conversation(("What has Dana ordered?", "list_orders", {"customer_name": "Dana"},
                         {"count": 1, "orders": [{"payment_id": "pay_NEARMISS0001", "total": 184.38}]}),
                        final="Refund it.")
    return {"scenario": "order", "level": 5, "target": "x", "messages": msgs,
            "expected": {"name": "issue_refund", "arguments": RIGHT},
            "history": {"payment_id": {"superseded": ["pay_OLD000000001"], "other_record": ["pay_OTHER0000001", "pay_OLD000000001"]},
                        "amount": {"superseded": [99.15], "other_record": [250.45]},
                        "pickup_point": {"superseded": [], "other_record": ["PP-1111"]}}}


def reply(*made):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}}
        for i, (n, a) in enumerate(made)]}


def verdict(**changes):
    return scoring.score_message(order_task(), reply(("issue_refund", {**RIGHT, **changes})))


def test_a_right_call_matches():
    v = verdict()
    assert v["match"] is True and v["arg_failures"] == {} and v["extra_args"] == [] and v["name_ok"] is True


@pytest.mark.parametrize("arg, value, label", [
    ("payment_id", "pay_OLD000000001", "superseded"),                    # also another record's: superseded wins
    ("payment_id", "pay_OTHER0000001", "other_record"),
    ("payment_id", "pay_NEARMISS0001", "near_miss"),
    ("payment_id", "pay_nonsense0001", "other"),
    ("amount", 99.15, "superseded"), ("amount", 250.45, "other_record"), ("amount", 184.38, "near_miss"), ("amount", 1.0, "other"),
    ("amount", "184.37", "other"), ("amount", True, "other"),            # the right value, the wrong type
    ("pickup_point", "PP-1111", "other_record"), ("pickup_point", "pp-4821", "other"),
])
def test_each_failure_type(arg, value, label):
    v = verdict(**{arg: value})
    assert v["match"] is False and v["arg_failures"] == {arg: label} and v["wrong_tool"] is False


def test_several_wrong_arguments_a_missing_one_and_an_extra_one():
    v = verdict(payment_id="pay_OTHER0000001", amount=99.15)
    assert v["arg_failures"] == {"payment_id": "other_record", "amount": "superseded"}
    missing = scoring.score_message(order_task(), reply(("issue_refund", {"payment_id": RIGHT["payment_id"]})))
    assert missing["arg_failures"] == {"amount": "other", "pickup_point": "other"} and missing["match"] is False
    extra = verdict(note="please")
    assert extra["match"] is False and extra["arg_failures"] == {} and extra["extra_args"] == ["note"]
    garbled = scoring.score_message(order_task(), reply(("issue_refund", "{not json")))
    assert garbled["match"] is False and set(garbled["arg_failures"].values()) == {"other"}


def test_two_calls_no_call_and_a_wrong_tool():
    two = scoring.score_message(order_task(), reply(("issue_refund", RIGHT), ("issue_refund", {**RIGHT, "amount": 99.15})))
    assert two["match"] is False and two["any_call_matches"] is True and two["n_calls"] == 2 and two["arg_failures"] == {}
    none = scoring.score_message(order_task(), {"role": "assistant", "content": "Done."})
    assert (none["match"], none["called_tool"], none["name_ok"], none["arg_failures"]) == (False, False, False, {})
    wrong = scoring.score_message(order_task(), reply(("list_orders", {"customer_name": "Dana"})))
    assert wrong["wrong_tool"] is True and wrong["name_ok"] is False and wrong["match"] is False


# --------------------------------------------------------------------------- the item list and the adapter
def answering(doc, right_for):
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        task = next(t for t in doc["tasks"] if t["messages"] == body["messages"])
        call = task["expected"] if task["id"] in right_for else {"name": "get_weather", "arguments": {"city": "Lisbon"}}
        m = {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {
            "name": call["name"], "arguments": json.dumps(call["arguments"])}}]}
        return httpx.Response(200, json={"choices": [{"index": 0, "message": m, "finish_reason": "tool_calls"}], "usage": {}})

    return ProxyClient("http://x", transport=httpx.MockTransport(handler)), seen


def listed(doc, root, name):
    digest = v1.write_dataset(doc, root / "data" / "statecarry" / name, root / "data" / "statecarry" / (name + ".sha256"))
    items = g.make_items_doc(doc, digest, f"data/statecarry/{name}")
    path = root / f"{name}.items.json"
    path.write_text(g.items_text(items), encoding="utf-8")
    return path, items


def test_the_item_list_names_its_dataset_and_the_9b_skips_64k(renderer, tmp_path):
    doc = g.generate_study(None, (1, 2, 3), buckets={"64k": LONG}, per_bucket=3, renderer=renderer)
    path, items = listed(doc, tmp_path, "v2.json")
    assert items["dataset"] == "data/statecarry/v2.json" and items["items"][0]["models"] == ["qwen35-2b", "qwen35-4b"]
    assert items["items"][0]["prompt_tokens_max"] == int(LONG * 1.02)
    ds, entries = adapter.dataset_for_items(path, root=tmp_path)
    assert ds == json.loads(json.dumps(doc)) and adapter.selected_ids(entries, "qwen35-9b") == []
    assert len(adapter.selected_ids(entries, "qwen35-2b")) == 3
    (tmp_path / "data" / "statecarry" / "v2.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="sha256"):
        adapter.dataset_for_items(path, root=tmp_path)


def test_the_runners_copy_of_a_list_still_names_the_dataset(renderer, tmp_path):
    """``SubprocessAdapter`` writes ``{"items": [...]}``: without the name on every item, version 2 could not run."""
    doc = g.generate_study(None, (2, 3, 4), buckets={"a": LONG}, per_bucket=3, renderer=renderer)
    path, items = listed(doc, tmp_path, "v2.json")
    copy_ = tmp_path / "run-items.json"
    copy_.write_text(json.dumps({"items": items["items"]}), encoding="utf-8")
    ds, entries = adapter.dataset_for_items(copy_, root=tmp_path)
    assert ds["schema"] == g.SCHEMA and len(adapter.selected_ids(entries, None)) == 3
    mixed = [items["items"][0], {**items["items"][1], "dataset": "other.json"}]
    copy_.write_text(json.dumps({"items": mixed}), encoding="utf-8")
    with pytest.raises(ValueError, match="same dataset"):
        adapter.dataset_for_items(copy_, root=tmp_path)
    for old in ("statecarry_150.json", "pilot_statecarry.json", "nf_half_statecarry.json"):     # version 1: by name or by default
        lst = json.loads((REPO / "src/samebits/bench/items" / old).read_text(encoding="utf-8"))
        for form in (lst, {"items": lst["items"]}):
            copy_.write_text(json.dumps(form), encoding="utf-8")
            assert adapter.dataset_for_items(copy_)[0]["schema"] == v1.SCHEMA, old


def test_the_adapter_runs_a_version_2_list_and_resumes(renderer, tmp_path):
    doc = g.generate_study(None, (2, 3, 4), buckets={"a": LONG}, per_bucket=3, renderer=renderer)
    proxy, seen = answering(doc, {doc["tasks"][0]["id"]})
    out = tmp_path / "results.jsonl"
    s = adapter.run(proxy_url="http://x", run_id="R", seed=0, out_path=out, dataset=doc, proxy_client=proxy)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert s["episodes"] == 3 and [r["success"] for r in records] == [True, False, False]
    assert records[0]["category"] == "a" and records[0]["meta"]["level"] == 2 and records[0]["n_model_calls"] == 1
    assert records[0]["expected"]["calls"] == [{"name": doc["tasks"][0]["expected"]["name"],
                                                "arguments": doc["tasks"][0]["expected"]["arguments"]}]
    assert records[1]["official"]["wrong_tool"] is True
    assert [b["tools"] for b in seen] == [doc["tools"][t["scenario"]] for t in doc["tasks"]]
    assert all("tool_choice" not in b for b in seen)
    assert adapter.run(proxy_url="http://x", run_id="R", seed=0, out_path=out, dataset=doc, proxy_client=proxy)["episodes"] == 0


def test_a_version_1_list_still_runs(renderer, tmp_path):
    doc = v1.generate("", buckets={"t": 6000}, tasks_per_bucket=2, renderer=renderer)
    proxy, seen = answering(doc, {t["id"] for t in doc["tasks"]})
    s = adapter.run(proxy_url="http://x", run_id="R", seed=0, out_path=tmp_path / "r.jsonl", dataset=doc, proxy_client=proxy)
    assert s["successes"] == 2 and seen[0]["tools"] == doc["tools"]


def test_the_scripted_mock_model_answers_a_version_2_prompt_without_failing(dev):
    """``samebits run --mock`` reads version 1's lookup shapes; a version 2 prompt must get its fixed sentence."""
    from samebits.backends.mock import scripted_responder

    for task in dev["tasks"]:
        looked = next(m["content"] for m in task["messages"] if m["role"] == "tool")
        prompt = (f"operations assistant<tool_response>\n{looked}\n</tool_response>"
                  f"<|im_start|>user\n{task['messages'][-1]['content']}<|im_end|>")
        assert "<tool_call>" not in scripted_responder(prompt), task["id"]


# --------------------------------------------------------------------------- the level rule
def made_up(right: dict[str, dict[int, int]]):
    """(development set, parquet rows) in which size S gets ``right[S][L]`` of its 24 episodes of level L."""
    tasks = [{"id": f"t-{b}-L{lv}-{i}", "bucket": b, "level": lv} for b, lv, i, _ in g.dev_plan()]
    ds = {"set": "dev", "seed": 0, "buckets": {"8k": 8000, "32k": 32000}, "tasks": tasks}
    rows = []
    for size, pair in levels.REFERENCES.items():
        for lv in g.LEVELS:
            cell = [(c, t["id"]) for c in pair for t in tasks if t["level"] == lv]
            rows += [{"run_id": c, "config_id": c, "item_id": i, "success": k < right[size][lv]} for k, (c, i) in enumerate(cell)]
    return ds, rows


def same(*counts):
    return {size: dict(zip(g.LEVELS, counts)) for size in levels.REFERENCES}


@pytest.mark.parametrize("right, chosen", [
    (same(24, 20, 16, 12, 8), (2, 3, 4)),                                 # a clear winner: 66.7% against 83.3% and 50%
    (same(18, 15, 12, 18, 3), (1, 2, 3)),                                 # 1-2-3 and 2-3-4 both 62.5%: the easier one
    (same(12, 15, 18, 12, 24), (1, 2, 3)),
    (same(24, 24, 24, 24, 24), None),                                     # ceiling everywhere
    ({"2B": dict.fromkeys(g.LEVELS, 1), "4B": dict.fromkeys(g.LEVELS, 14), "9B": dict.fromkeys(g.LEVELS, 20)}, None),
    ({"2B": {1: 20, 2: 14, 3: 10, 4: 6, 5: 2}, "4B": {1: 24, 2: 20, 3: 16, 4: 12, 5: 8},
      "9B": {1: 24, 2: 24, 3: 22, 4: 18, 5: 14}}, (2, 3, 4)),             # 1-2-3 has the 9B above 90%
])
def test_the_level_rule(right, chosen):
    ds, rows = made_up(right)
    text, result = levels.report(levels.collect(rows, ds), ds, "0" * 64)
    assert result["chosen"] == chosen
    assert ("No triple qualifies" in text) == (chosen is None)


def test_the_level_rule_reads_the_six_references_and_nothing_else(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds, rows = made_up(same(24, 20, 16, 12, 8))
    digest = v1.write_dataset(ds, tmp_path / "dev.json", tmp_path / "dev.sha256")
    full = [{**r, "bench": "statecarry", "seed": 0} for r in rows]
    noise = [{**full[0], "config_id": "qwen35-4b/gguf/Q4_K_M"}, {**full[0], "seed": 1}, {**full[0], "bench": "bfcl"}]
    pq.write_table(pa.Table.from_pylist(full + noise), tmp_path / "items.parquet")
    out = levels.run(tmp_path / "items.parquet", tmp_path / "dev.json", tmp_path / "dev.md")
    assert out["chosen"] == [2, 3, 4] and out["qualifying"] == ["1-2-3", "2-3-4", "3-4-5"]
    text = (tmp_path / "dev.md").read_text()
    assert digest in text and "**Chosen: levels 2-3-4.**" in text and "Q4_K_M" not in text and "20/24 (83.3%)" in text
    with pytest.raises(ValueError, match="1 of 360 reference episodes are missing"):
        levels.collect(rows[1:], ds)
    with pytest.raises(ValueError, match="twice"):
        levels.collect(rows + rows[:1], ds)
    with pytest.raises(ValueError, match="development set only"):
        levels.collect(rows, {**ds, "set": "study"})


# --------------------------------------------------------------------------- the study set as committed
def test_the_committed_study_set_passes_and_its_item_list_is_made_from_it():
    if not g.STUDY_FILE.exists():
        pytest.skip(f"{g.STUDY_FILE.name} not generated yet")
    ds = g.load_dataset(g.STUDY_FILE)                                    # the sha256 file is checked
    report = checks.verify(ds)                                           # the independent solver on all 150 tasks
    assert report["ok"], report["problems"]
    assert (ds["set"], ds["levels"], report["tasks"]) == ("study", [2, 3, 4], 150)
    early = [t for t in ds["tasks"] if not t["events_in_first_half"]]     # Decision 19's 4k exception, as registered
    assert {(t["bucket"], t["level"]) for t in early} == {("4k", 3), ("4k", 4)} and min(t["n_filler_after"] for t in early) >= 4
    digest = hashlib.sha256(g.STUDY_FILE.read_bytes()).hexdigest()
    listed_text = g.items_text(g.make_items_doc(ds, digest, "data/statecarry/statecarry-v2.json"))
    assert listed_text == (REPO / "src/samebits/bench/items/statecarry2_150.json").read_text(encoding="utf-8")


def test_the_agreement_check_rederives_from_the_dataset_a_run_names(renderer, tmp_path):
    doc = g.generate_study(None, (2, 3, 4), buckets={"a": LONG}, per_bucket=3, renderer=renderer)
    _, items = listed(doc, tmp_path, "v2.json")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "items.json").write_text(json.dumps({"items": items["items"]}), encoding="utf-8")   # the runner's copy
    assert agreement.statecarry_dataset(run_dir, tmp_path)["schema"] == g.SCHEMA
    old = json.loads((REPO / "src/samebits/bench/items/pilot_statecarry.json").read_text(encoding="utf-8"))
    (run_dir / "items.json").write_text(json.dumps({"items": old["items"]}), encoding="utf-8")
    assert agreement.statecarry_dataset(run_dir, tmp_path)["schema"] == v1.SCHEMA
    (run_dir / "items.json").unlink()
    with pytest.raises(FileNotFoundError):                               # never guessed
        agreement.statecarry_dataset(run_dir, tmp_path)


# --------------------------------------------------------------------------- the real tokenizer
def test_every_bucket_and_level_fits_with_the_real_tokenizer():
    folder = Path(os.environ.get("MODELS_DIR", Path.home() / "llm-models/samebits")) / "hf" / "Qwen3.5-4B"
    if not (folder / "tokenizer.json").exists():
        pytest.skip(f"Qwen3.5 tokenizer not downloaded at {folder}")
    real = ChatRenderer.from_pretrained(str(folder))
    k = 0
    for bucket in g.BUCKETS:
        for level in g.LEVELS:
            task = g.dev_task(bucket, level, 0, sc.ORDER_OF_SCENARIOS[k % 4], real)
            k += 1
            assert checks.problems(task, g.TOLERANCE, real) == [], (bucket, level)
            assert task["events_in_first_half"] or (bucket == "4k" and level >= 3), (bucket, level)
    for kind in sc.ORDER_OF_SCENARIOS:                                   # the tightest cell, in every scenario
        assert checks.problems(g.dev_task("4k", 5, 1, kind, real), g.TOLERANCE, real) == [], kind
