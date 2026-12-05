"""Scoring of StateCarry version 2: version 1's exact match of the single tool call, plus the failure type of every
wrong argument. No LLM judge.

A wrong (or missing) argument is labelled, in this order of precedence:

    superseded     a value the target record held earlier in this argument
    other_record   a value another record holds or held in this argument
    near_miss      a value that a filler turn of the conversation shows
    other          anything else, including a missing argument or the right value with the wrong type
"""
from __future__ import annotations

import json
from typing import Any

from samebits.bench import statecarry as v1

from .scenarios import FILLER_TOOLS

SUPERSEDED, OTHER_RECORD, NEAR_MISS, OTHER = FAILURE_TYPES = ("superseded", "other_record", "near_miss", "other")
_MISSING = object()


def _same(expected: Any, got: Any) -> bool:
    """Exact typed equality, version 1's rule: strings equal, numbers equal, ``true`` is not a number."""
    return v1.args_match({"x": expected}, {"x": got}) if got is not _MISSING else False


# For a numeric argument, only the keys under which a filler turn shows such a value: a row count, a temperature or a
# trading volume that happens to equal a wrong answer is not a near miss of it.
NUMBER_KEYS = {"amount": ("amount", "total", "balance", "result"), "ticket_id": ("ticket_id",)}


def filler_values(task: dict[str, Any], arg: str | None = None) -> list[Any]:
    """The scalars in the arguments and results of the conversation's filler turns: all of them, or for a numeric
    ``arg`` those under its keys."""
    own = FILLER_TOOLS[task["scenario"]]
    out: list[Any] = []

    keys = NUMBER_KEYS.get(arg)

    def walk(node: Any, key: str | None = None) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, k)
        elif isinstance(node, list):
            for v in node:
                walk(v, key)
        elif keys is None or key in keys:
            out.append(node)

    for m in task["messages"]:
        if m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                if c["function"]["name"] in own:
                    walk(json.loads(c["function"]["arguments"]))
        elif m["role"] == "tool" and m["name"] in own:
            walk(json.loads(m["content"]))
    return out


def failure_type(got: Any, history: dict[str, list[Any]], filler: list[Any]) -> str:
    for label, values in ((SUPERSEDED, history["superseded"]), (OTHER_RECORD, history["other_record"]), (NEAR_MISS, filler)):
        if any(_same(v, got) for v in values):
            return label
    return OTHER


def score_message(task: dict[str, Any], message: dict[str, Any]) -> dict[str, Any]:
    """The benchmark's "official" verdict. ``arg_failures`` labels the first call that has the expected name."""
    exp = task["expected"]
    parsed: list[tuple[Any, Any]] = []
    for c in message.get("tool_calls") or []:
        fn = c.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = None
        parsed.append((fn.get("name"), args))

    def right(name: Any, args: Any) -> bool:
        return name == exp["name"] and isinstance(args, dict) and v1.args_match(exp["arguments"], args)

    named = next((a for n, a in parsed if n == exp["name"]), _MISSING)
    failures: dict[str, str] = {}
    extra: list[str] = []
    if named is not _MISSING:
        args = named if isinstance(named, dict) else {}
        for key, want in exp["arguments"].items():
            got = args.get(key, _MISSING)
            if not _same(want, got):
                failures[key] = failure_type(got, task["history"][key], filler_values(task, key)) if got is not _MISSING else OTHER
        extra = sorted(set(args) - set(exp["arguments"]))
    return {"match": len(parsed) == 1 and right(*parsed[0]), "any_call_matches": any(right(n, a) for n, a in parsed),
            "n_calls": len(parsed), "called_tool": bool(parsed), "name_ok": named is not _MISSING,
            "wrong_tool": any(n != exp["name"] for n, _ in parsed), "args_ok": any(right(n, a) for n, a in parsed),
            "arg_failures": failures, "extra_args": extra, "called": [{"name": n, "arguments": a} for n, a in parsed]}


def expected_for(task: dict[str, Any]) -> dict[str, Any]:
    """CONTRACTS §6 ``expected``: exactly one call, with the target record's current values."""
    exp = task["expected"]
    return {"calls": [{"name": exp["name"], "arguments": exp["arguments"]}], "needs_tool": True, "allowed_tools": [],
            "raw": {**exp, "scenario": task["scenario"], "level": task["level"], "target": task["target"],
                    "history": task["history"]}}
