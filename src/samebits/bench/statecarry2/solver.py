"""An independent reader of a StateCarry version 2 conversation: messages in, the one right call out.

It imports nothing from the generator and never sees its state. It keeps each record as the lookups show it, applies
every change from the tool calls and results, and reads the final user turn. It also checks what a careful reader
needs: every user turn names exactly the records its call touches and the value being changed, a stated value is in
the user turn, and no undo could be read two ways. Anything else raises ``Ambiguous``.
"""
from __future__ import annotations

import json
from typing import Any

# lookup tool -> (record type, the field that names a record)
LOOKUPS = {"get_booking": ("booking", "destination"), "get_order": ("order", "item"), "find_ticket": ("ticket", "subject"),
           "get_account": ("account", "nickname")}
# record type -> (action, {argument: record field}, how a user turn calls each field)
ACTIONS = {
    "booking": ("check_in", {"booking_code": "booking_code", "seat": "seat", "departure_date": "departure_date"},
                {"booking_code": "booking code", "seat": "seat", "departure_date": "departure date"}),
    "order": ("issue_refund", {"payment_id": "payment_id", "amount": "refundable_amount", "pickup_point": "pickup_point"},
              {"payment_id": "payment ID", "refundable_amount": "refundable amount", "pickup_point": "pickup point"}),
    "ticket": ("escalate_ticket", {"ticket_id": "ticket_id", "assignee_id": "assignee_id", "asset_tag": "asset_tag"},
               {"ticket_id": "ticket number", "assignee_id": "assignee", "asset_tag": "asset tag"}),
    "account": ("run_standing_payment",
                {"account_number": "account_number", "payment_reference": "payment_reference", "amount": "standing_amount"},
                {"account_number": "account number", "payment_reference": "payment reference", "standing_amount": "standing amount"}),
}


class Ambiguous(ValueError):
    """The conversation does not determine exactly one call."""


def _need(condition: bool, why: str) -> None:
    if not condition:
        raise Ambiguous(why)


def _named(text: str, records: Any) -> set[str]:
    return {name for name in records if name.lower() in text.lower()}


def _written(value: Any) -> str:
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def solve(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """``{"name", "arguments"}`` of the call the last user turn asks for."""
    records: dict[str, dict[str, Any]] = {}
    past: dict[tuple[str, str], list[tuple[Any, str]]] = {}
    kinds: set[str] = set()
    calls: dict[str, tuple[str, dict, str]] = {}
    said = ""
    for m in messages:
        if m["role"] == "user":
            said = m["content"]
        elif m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                calls[c["id"]] = (c["function"]["name"], json.loads(c["function"]["arguments"]), said)
        elif m["role"] == "tool":
            name, args, user = calls[m["tool_call_id"]]
            result = json.loads(m["content"])
            if name in LOOKUPS:
                kind, key = LOOKUPS[name]
                record = result[kind]
                kinds.add(kind)
                _need(record[key] not in records, f"{record[key]} is looked up twice")
                records[record[key]] = dict(record)
                _need(_named(user, records) == {record[key]}, f"the request does not name just {record[key]}: {user!r}")
                continue
            verb, _, rest = name.partition("_")
            kind = rest.split("_")[0]
            if verb not in ("update", "swap", "undo") or kind not in ACTIONS:
                continue                                          # filler
            _need(kinds == {kind}, f"{name} does not belong to these records")
            _, _, labels = ACTIONS[kind]
            key = next(k for _, (t, k) in LOOKUPS.items() if t == kind)
            if verb == "update":
                changed = [k for k in result if k != "status"]
                _need(result["status"] == "updated" and len(changed) == 1, f"unclear update result {result}")
                field, value = changed[0], result[changed[0]]
                who = args[key]
                _need(_named(user, records) == {who}, f"the request does not name just {who}: {user!r}")
                _need(labels[field] in user, f"the request does not say it changes the {labels[field]}: {user!r}")
                if "assign" in args:
                    _need(args["assign"] == field and set(args) == {key, "assign"}, f"unclear update call {args}")
                    _need(_written(value) not in user, "an assigned value appears in the request")
                else:
                    _need(set(args) == {key, field} and args[field] == value and _written(value) in user,
                          f"the stated value, the call and the result differ: {user!r}")
                past.setdefault((who, field), []).append((records[who][field], "set"))
                records[who][field] = value
            elif verb == "swap":
                a, b, field = args["first_" + key], args["second_" + key], args["field"]
                _need(a != b and _named(user, records) == {a, b}, f"the request does not name {a} and {b}: {user!r}")
                _need(labels[field] in user, f"the request does not say it swaps the {labels[field]}: {user!r}")
                va, vb = records[a][field], records[b][field]
                past.setdefault((a, field), []).append((va, "swap"))
                past.setdefault((b, field), []).append((vb, "swap"))
                records[a][field], records[b][field] = vb, va
            else:
                who, field = args[key], args["field"]
                _need(_named(user, records) == {who}, f"the request does not name just {who}: {user!r}")
                _need(labels[field] in user, f"the request does not say it undoes the {labels[field]}: {user!r}")
                history = past.get((who, field), [])
                _need(len(history) > 0, f"there is no change of the {field} of {who} to undo")
                before, how = history.pop()
                _need(how == "set", f"the last change of the {field} of {who} was a swap: undoing it has two readings")
                records[who][field] = before
    _need(messages[-1]["role"] == "user" and len(kinds) == 1, "no final request, or records of more than one type")
    kind = next(iter(kinds))
    action, arguments, labels = ACTIONS[kind]
    final = messages[-1]["content"]
    targets = _named(final, records)
    _need(len(targets) == 1, f"the final request names {sorted(targets)}: {final!r}")
    _need(all(label in final for label in labels.values()), f"the final request does not ask for all three values: {final!r}")
    record = records[targets.pop()]
    return {"name": action, "arguments": {arg: record[field] for arg, field in arguments.items()}}
