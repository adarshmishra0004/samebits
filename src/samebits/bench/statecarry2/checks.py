"""Properties every version 2 dataset must have, checked on the finished tasks (``__main__ verify`` and the tests)."""
from __future__ import annotations

import collections
import json
from typing import Any

from samebits.bench import statecarry as v1

from .scenarios import FILLER_TOOLS, tools
from .solver import ACTIONS, LOOKUPS, Ambiguous, solve


def _text(messages: list[dict]) -> str:
    """Messages as one string, with the JSON inside tool calls and results left unescaped."""
    parts = []
    for m in messages:
        parts.append(m.get("content") or "")
        parts.extend(c["function"]["arguments"] for c in m.get("tool_calls") or [])
    return "\n".join(parts)


def carried_values(task: dict[str, Any]) -> list[Any]:
    """Every value any record of the task ever held, as far as the target's history records it."""
    out: list[Any] = []
    for arg, current in task["expected"]["arguments"].items():
        for v in [current, *task["history"][arg]["superseded"], *task["history"][arg]["other_record"]]:
            if v not in out:
                out.append(v)
    return out


def target_values(task: dict[str, Any]) -> list[Any]:
    return [v for arg, current in task["expected"]["arguments"].items() for v in [current, *task["history"][arg]["superseded"]]]


def event_turns(task: dict[str, Any]) -> list[int]:
    """Message index of the last message of every turn that is a lookup or a change."""
    own = FILLER_TOOLS[task["scenario"]]
    return [i + 2 for i, m in enumerate(task["messages"])
            if m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] not in own]


def introduced(task: dict[str, Any]) -> list[Any]:
    """Every carried value as it first appears: the fields of each lookup, and each newly set value."""
    out: list[Any] = []
    for m in task["messages"]:
        if m["role"] != "tool":
            continue
        result = json.loads(m["content"])
        if m["name"] in LOOKUPS:
            kind = LOOKUPS[m["name"]][0]
            out.extend(result[kind][field] for field in ACTIONS[kind][1].values())
        elif m["name"] == f"update_{task['scenario']}":
            out.extend(v for k, v in result.items() if k != "status")
    return out


def problems(task: dict[str, Any], tolerance: float, renderer: Any = None) -> list[str]:
    """Everything wrong with one task; empty if nothing is."""
    out: list[str] = []
    msgs = task["messages"]
    try:
        if solve(msgs) != task["expected"]:
            out.append("the independent solver derives another call")
    except (Ambiguous, KeyError) as e:
        out.append(f"the independent solver cannot read it: {e}")
    target = task["target_tokens"]
    n_tokens = len(renderer.render(msgs, tools(task["scenario"])).ids) if renderer else task["prompt_tokens"]
    if n_tokens != task["prompt_tokens"]:
        out.append(f"{n_tokens} tokens rendered, {task['prompt_tokens']} recorded")
    if abs(n_tokens - target) > target * tolerance:
        out.append(f"{n_tokens} tokens is not within {tolerance:.0%} of {target}")

    events = event_turns(task)
    last = events[-1]
    if len(events) != task["n_events"]:
        out.append("the number of lookups and changes differs from the record")
    if not any(m["role"] == "assistant" and m.get("tool_calls") for m in msgs[last + 1:]):
        out.append("no filler turn follows the last change")
    first_half = last < len(msgs) / 2
    if first_half != task["events_in_first_half"]:
        out.append("events_in_first_half is wrong")
    if not first_half and task["bucket"] != "4k":
        out.append("a lookup or change lies in the second half")
    clean_from = len(msgs) // 2 if first_half else last + 1
    if v1._leaks(target_values(task), _text(msgs[clean_from:])):
        out.append("a value of the target record appears after the events")

    own = FILLER_TOOLS[task["scenario"]]
    names = [n.lower() for n in task["records"]]
    for i, m in enumerate(msgs):
        calls = m.get("tool_calls") or []
        if calls and calls[0]["function"]["name"] in own:
            turn = _text(msgs[i - 1:i + 3]).lower()
            if any(n in turn for n in names):
                out.append(f"the filler turn at message {i} names a record")
            if v1._leaks(carried_values(task), _text(msgs[i - 1:i + 3])):
                out.append(f"the filler turn at message {i} shows a record's value")
    for i in events:
        reply = msgs[i]
        if reply["role"] != "assistant" or reply.get("tool_calls") or len(reply["content"]) > 60 \
                or v1._leaks(carried_values(task), reply["content"]):
            out.append(f"the reply at message {i} is not a short reply without values")
    offered = {t["function"]["name"]: set(t["function"]["parameters"]["properties"]) for t in tools(task["scenario"])}
    for m in msgs:
        for c in m.get("tool_calls") or []:
            name, args = c["function"]["name"], json.loads(c["function"]["arguments"])
            if name not in offered or not set(args) <= offered[name]:
                out.append(f"the history calls {name} in a way the tool list does not allow")
    values = [str(v) for v in introduced(task)]
    if len(values) != len(set(values)):
        out.append("two carried values are equal")
    if any(v not in introduced(task) for v in carried_values(task)):
        out.append("the recorded history holds a value the conversation never introduces")
    return out


def verify(dataset: dict[str, Any], renderer: Any = None) -> dict[str, Any]:
    """Check every task; raises on the first dataset-wide inconsistency, lists the per-task ones."""
    bad = {t["id"]: p for t in dataset["tasks"] if (p := problems(t, dataset["tolerance"], renderer))}
    ids = [t["id"] for t in dataset["tasks"]]
    if len(set(ids)) != len(ids):
        raise ValueError("task ids repeat")
    if dataset["set"] == "study":
        by_index: dict[int, set] = collections.defaultdict(set)
        for t in dataset["tasks"]:
            by_index[t["index"]].add((t["level"], t["scenario"]))
        if any(len(v) != 1 for v in by_index.values()):
            raise ValueError("level or scenario of a task index differs between buckets")
    short = sorted(t["id"] for t in dataset["tasks"] if not t["events_in_first_half"])
    table = collections.Counter((t["bucket"], t["level"], t["scenario"]) for t in dataset["tasks"])
    return {"ok": not bad, "tasks": len(ids), "problems": bad, "events_past_first_half": len(short),
            "per_bucket_level": {f"{b}/L{lv}": sum(n for (bb, ll, _), n in table.items() if (bb, ll) == (b, lv))
                                 for b, lv, _ in sorted(table)},
            "per_scenario": dict(sorted(collections.Counter(t["scenario"] for t in dataset["tasks"]).items()))}
