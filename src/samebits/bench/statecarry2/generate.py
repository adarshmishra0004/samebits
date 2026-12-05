"""Tasks of StateCarry version 2 (PREREGISTRATION Decision 19), deterministic from the seed.

    conversation = system | the record lookups | the changes | filler between and after them | the final request

The level gives the number of records and changes. All lookups and changes lie in the first half of the messages,
with as many filler turns between them as that rule allows, spread evenly; the rest of the filler follows. Where a
bucket is too short for that (only 4k may be), the events come first, back to back, and all filler follows them.

Context lengths are measured with the model's own tokenizer and chat template (tools included): within +-2%.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from samebits.bench import statecarry as v1

from .scenarios import FILLER_TOOLS, ORDER_OF_SCENARIOS, SCENARIOS, Field, Scenario, spell, tools

log = logging.getLogger("samebits.statecarry2")

SCHEMA = "statecarry/2"
SEED = 0
SYSTEM_PROMPT = v1.SYSTEM_PROMPT
BUCKETS = dict(v1.BUCKETS)
TASKS_PER_BUCKET = v1.TASKS_PER_BUCKET
TOLERANCE = v1.TOLERANCE
SHORT_BUCKETS = ("4k",)                    # filler is scarce: only here may events reach past the first half
LEVELS = (1, 2, 3, 4, 5)
RECORDS = {1: 2, 2: 3, 3: 4, 4: 4, 5: 4}
DEV_BUCKETS = ("8k", "32k")
DEV_PER_LEVEL = 6
TRIPLES = ((1, 2, 3), (2, 3, 4), (3, 4, 5))
ATTEMPTS = 12

DATA_DIR = v1.DATA_DIR
STUDY_FILE = DATA_DIR / "statecarry-v2.json"
DEV_FILE = DATA_DIR / "statecarry-v2-dev.json"

LOOKUP_REPLIES = ("I've pulled that up. Anything else?", "Found it. What next?", "Got that one. What else can I do?")
UPDATE_REPLIES = ("Done. Anything else?", "That's updated. What next?", "Okay, that's changed.")
SWAP_REPLIES = ("Swapped. Anything else?", "Done, they're exchanged.", "Okay, they're swapped. What next?")
UNDO_REPLIES = ("Reverted. Anything else?", "Done, that change is undone.", "Okay, I've undone it. What next?")
FINAL_OPENINGS = ("That's all for the rest. Last thing:", "Thanks for all that. One more thing:", "Right, to finish:")


class DoesNotFit(RuntimeError):
    """No conversation of this level can be built at this length under the design's rules."""


# --------------------------------------------------------------------------- the plan of changes
@dataclass(frozen=True)
class Change:
    id: int
    kind: str                              # "set" | "swap" | "undo"
    record: int
    field: int
    other: int = -1                        # the second record of a swap


def final_state(changes: list[Change], n_records: int) -> dict[tuple[int, int], Any] | None:
    """Symbolic end values of every (record, field), or None if an undo does not follow a set of that value."""
    cur: dict[tuple[int, int], Any] = {(r, f): ("start", r, f) for r in range(n_records) for f in range(3)}
    past: dict[tuple[int, int], list[tuple[Any, str]]] = {k: [] for k in cur}
    for c in changes:
        a = (c.record, c.field)
        if c.kind == "set":
            past[a].append((cur[a], "set"))
            cur[a] = ("set", c.id)
        elif c.kind == "swap":
            b = (c.other, c.field)
            past[a].append((cur[a], "swap"))
            past[b].append((cur[b], "swap"))
            cur[a], cur[b] = cur[b], cur[a]
        else:
            if not past[a] or past[a][-1][1] != "set":
                return None                # "the last change" would be a swap, or there is none: two readings
            cur[a] = past[a].pop()[0]
    return cur


def _acceptable(order: list[Change], n: int, target: int, key_swap: int | None) -> bool:
    end = final_state(order, n)
    if end is None:
        return False
    for i, c in enumerate(order):
        if c.kind == "undo":               # nothing may bury the undo: it decides the value the final call needs
            if any(d.field == c.field and c.record in (d.record, d.other) for d in order[i + 1:]):
                return False
    swaps = [(frozenset((c.record, c.other)), c.field) for c in order if c.kind == "swap"]
    if len(set(swaps)) != len(swaps):      # the same two records swapping the same value back cancels out
        return False
    if key_swap is not None:               # the swap that involves the target must matter for its end values
        without = final_state([c for c in order if c.id != key_swap], n)
        if without is not None and all(without[(target, f)] == end[(target, f)] for f in range(3)):
            return False
    return True


def plan_changes(level: int, target: int, rng: random.Random) -> list[Change]:
    """The changes of one task, in order. Level 2: one set on the target, one elsewhere. Level 3: three sets on the
    target (two on the same value) and two elsewhere. Level 4: plus a swap with the target. Level 5: plus an undo on
    the target and one more swap (any two records)."""
    n = RECORDS[level]
    others = [r for r in range(n) if r != target]
    for _ in range(1000):
        changes: list[Change] = []

        def add(kind: str, record: int, field: int, other: int = -1) -> int:
            changes.append(Change(len(changes), kind, record, field, other))
            return changes[-1].id

        key_swap, twice, once = None, 0, 1
        if level == 2:
            add("set", target, rng.randrange(3))
            add("set", rng.choice(others), rng.randrange(3))
        elif level >= 3:
            twice, once = rng.sample(range(3), 2)
            for f in (twice, twice, once):
                add("set", target, f)
            for _ in range(2):
                add("set", rng.choice(others), rng.randrange(3))
        if level >= 4:
            key_swap = add("swap", target, rng.randrange(3), rng.choice(others))
        if level >= 5:
            add("undo", target, rng.choice((twice, once)))
            a, b = rng.sample(range(n), 2)
            add("swap", a, rng.randrange(3), b)
        order = rng.sample(changes, len(changes))
        if _acceptable(order, n, target, key_swap):
            return order
    raise RuntimeError(f"no acceptable order of changes for level {level}")


# --------------------------------------------------------------------------- one task's events
def _turn(user: str, name: str, args: dict, result: dict, reply: str) -> dict[str, Any]:
    return {"user": user, "call": (name, args), "result": result, "reply": reply}


def build_events(sc: Scenario, level: int, rng: random.Random) -> dict[str, Any]:
    """The lookups and changes as turns, plus every value each record ever held."""
    n = RECORDS[level]
    customer = f"{rng.choice(v1.FIRST)} {rng.choice(v1.LAST)}"
    names = rng.sample(sc.names, n)
    target = rng.randrange(n)
    used: set[str] = set()

    def fresh(make: Any) -> Any:
        for _ in range(200):
            value = make()
            if json.dumps(value) not in used:
                used.add(json.dumps(value))
                return value
        raise RuntimeError("no fresh value")

    current = [[fresh(lambda f=f: f.make(rng)) for f in sc.fields] for _ in range(n)]
    held: list[list[list[Any]]] = [[[v] for v in row] for row in current]
    past: dict[tuple[int, int], list[Any]] = {}
    events: list[dict[str, Any]] = []

    for k, r in enumerate(rng.sample(range(n), n)):
        wording = sc.first_lookup if k == 0 else rng.choice(sc.more_lookups)
        record = {sc.name_key: names[r], **{f.key: current[r][i] for i, f in enumerate(sc.fields)}, **sc.extras(rng, customer)}
        events.append(_turn(wording.format(customer=customer, name=names[r]), sc.lookup, sc.lookup_args(customer, names[r]),
                            {"status": "found", sc.kind: record}, rng.choice(LOOKUP_REPLIES)))

    changes = plan_changes(level, target, rng)
    sets = [i for i, c in enumerate(changes) if c.kind == "set"]
    n_stated = len(sets) // 2 + (rng.randrange(2) if len(sets) % 2 else 0)
    stated = set(rng.sample(sets, n_stated))

    def put(r: int, i: int, value: Any) -> None:
        past.setdefault((r, i), []).append(current[r][i])
        current[r][i] = value
        held[r][i].append(value)

    for k, c in enumerate(changes):
        f: Field = sc.fields[c.field]
        ref = sc.reference(names[c.record])
        if c.kind == "set":
            args: dict[str, Any] = {sc.name_key: names[c.record]}
            if k in stated:
                value = fresh(lambda: f.make(rng))
                user = f.stated.format(ref=ref, value=spell(value))
                args[f.key] = value
            else:
                wish = ""

                def assigned() -> Any:
                    nonlocal wish
                    wish, v = f.assigned(rng)
                    return v

                value = fresh(assigned)
                user = f.asked.format(ref=ref, wish=wish)
                args["assign"] = f.key
            put(c.record, c.field, value)
            events.append(_turn(user[0].upper() + user[1:], sc.update_tool, args, {"status": "updated", f.key: value},
                                rng.choice(UPDATE_REPLIES)))
        elif c.kind == "swap":
            other = sc.reference(names[c.other])
            a, b = current[c.record][c.field], current[c.other][c.field]
            put(c.record, c.field, b)
            put(c.other, c.field, a)
            events.append(_turn(f"Please swap the {f.label} of {ref} with that of {other}, so that each one gets the other's {f.label}.",
                                sc.swap_tool, {"first_" + sc.name_key: names[c.record], "second_" + sc.name_key: names[c.other],
                                               "field": f.key}, {"status": "swapped"}, rng.choice(SWAP_REPLIES)))
        else:
            current[c.record][c.field] = past[(c.record, c.field)].pop()
            events.append(_turn(f"Please undo the last change to the {f.label} of {ref}, so that it goes back to what it was "
                                "just before that change.", sc.undo_tool, {sc.name_key: names[c.record], "field": f.key},
                                {"status": "reverted"}, rng.choice(UNDO_REPLIES)))

    final = f"{rng.choice(FINAL_OPENINGS)} {sc.request.format(ref=sc.reference(names[target]))}"
    expected = {"name": sc.action, "arguments": {f.arg: current[target][i] for i, f in enumerate(sc.fields)}}
    history = {}
    for i, f in enumerate(sc.fields):
        now = current[target][i]
        others = [v for r in range(n) if r != target for v in held[r][i] if v != now]
        history[f.arg] = {"superseded": _unique(v for v in held[target][i] if v != now), "other_record": _unique(others)}
    return {"customer": customer, "names": names, "target": target, "events": events, "final_user": final, "expected": expected,
            "history": history, "target_values": [current[target][i] for i in range(3)],
            "carried": _unique(v for row in held for values in row for v in values)}


def _unique(values: Any) -> list[Any]:
    out: list[Any] = []
    for v in values:
        if v not in out:
            out.append(v)
    return out


# --------------------------------------------------------------------------- filler: version 1's generator, filtered
# result key and column in which each list tool of version 1 shows a name that could be a record's
ROW_NAMES = {"booking": ("bookings", "route"), "order": ("orders", "order_item"), "ticket": ("tickets", "subject"),
             "account": ("accounts", "nickname")}


def _rename_rows(sc: Scenario, task: dict[str, Any], turn: dict, rng: random.Random) -> None:
    """Version 1's list tool draws every row's name from the whole vocabulary and avoids only the one buried name.
    Here no record of the task may be named and no carried value shown, so such a row gets another name, and a booking
    row another departure date. Rejecting the whole turn instead would leave the high levels (four records, a dozen
    dates) almost without the scenario's list tool, and so without near misses."""
    if turn["call"][0] != sc.list_tool:
        return
    key, column = ROW_NAMES[sc.kind]
    free = [n for n in sc.names if n not in task["names"]]
    for row in turn["result"][key]:
        head, arrow, name = row[column].rpartition(" -> ")
        if name in task["names"]:
            row[column] = head + arrow + rng.choice(free)
    if sc.kind == "booking":
        rows = turn["result"][key]
        for row in rows:
            while row["departs"] in task["carried"]:
                row["departs"] = v1._date(rng)
        turn["reply"] = re.sub(r"\d{4}-\d\d-\d\d", min(r["departs"] for r in rows), turn["reply"])


def filler_turn(sc: Scenario, task: dict[str, Any], pool: dict[str, list[Any]], rng: random.Random, small: bool) -> dict[str, Any]:
    """One turn from version 1's filler generator that uses only this scenario's list tool or a generic tool, names
    neither a record of this task nor the customer, and holds no value that any record ever held."""
    kept_out = [name.lower() for name in task["names"]] + [task["customer"].lower()]
    if sc.list_tool == "list_bookings":
        kept_out.append(task["customer"].split()[-1].lower())
    for _ in range(400):
        turn = v1.filler_turn({"ctx": {}}, pool, rng, small)
        if turn["call"][0] not in FILLER_TOOLS[sc.kind]:
            continue
        _rename_rows(sc, task, turn, rng)
        text = json.dumps(v1._turn_messages(turn, "call_x"), ensure_ascii=False).replace('\\"', '"')
        if any(word in text.lower() for word in kept_out) or v1._leaks(task["carried"], text):
            continue
        return turn
    raise RuntimeError(f"no acceptable filler turn for {sc.kind}")


# --------------------------------------------------------------------------- the conversation
def arrange(events: list[dict], fillers: list[dict], gap_order: list[int]) -> tuple[list[dict], int]:
    """(turns in order, number of filler turns after the last event). Half of the surplus ``F - E`` goes between the
    events, spread evenly, which keeps every event in the first half of the messages; the rest follows them."""
    gaps = len(events) - 1
    between = max(0, (len(fillers) - len(events)) // 2)
    each, extra = divmod(between, gaps)
    favoured = set(gap_order[:extra])
    turns, used = [], 0
    for i, event in enumerate(events):
        turns.append(event)
        if i < gaps:
            k = each + (1 if i in favoured else 0)
            turns.extend(fillers[used:used + k])
            used += k
    turns.extend(fillers[used:])
    return turns, len(fillers) - used


def build_messages(turns: list[dict], final_user: str) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for i, t in enumerate(turns):
        msgs.extend(v1._turn_messages(t, f"call_{i}"))
    msgs.append({"role": "user", "content": final_user})
    return msgs


def _estimate(renderer: Any, turn: dict) -> int:
    text = json.dumps(v1._turn_messages(turn, "call_x"), ensure_ascii=False)
    return len(renderer.tokenizer.encode(text, add_special_tokens=False)) + 24


def make_task(*, task_id: str, tag: str, bucket: str, index: int, level: int, scenario: str, renderer: Any,
              target: int, short: bool | None = None) -> dict[str, Any]:
    """One task whose rendered prompt is within +-2% of ``target`` tokens. ``short``: events may pass the first half."""
    short = bucket in SHORT_BUCKETS if short is None else short
    sc = SCENARIOS[scenario]
    tool_list = tools(scenario)
    low, high = target * (1 - TOLERANCE), target * (1 + TOLERANCE)
    reason = ""
    for attempt in range(ATTEMPTS):
        seed = tag + (f"/retry{attempt}" if attempt else "")
        rng = random.Random(seed)
        task = build_events(sc, level, rng)
        pool = {f.pool: [v1.near_miss(task["target_values"][i], rng) for _ in range(6)]
                for i, f in enumerate(sc.fields) if f.pool}
        gap_order = rng.sample(range(len(task["events"]) - 1), len(task["events"]) - 1)
        fillers: list[dict] = []

        def messages() -> list[dict]:
            return build_messages(arrange(task["events"], fillers, gap_order)[0], task["final_user"])

        def count() -> int:
            return len(renderer.render(messages(), tool_list).ids)

        def draw(small: bool) -> dict:
            return filler_turn(sc, task, pool, rng, small)

        fillers.append(draw(True))                  # at least one filler turn follows the last event
        actual = count()
        if actual > high:
            reason = f"events and one filler turn take {actual} tokens, more than {int(high)}"
            continue
        for _ in range(60):                         # fill by estimate, then check with a real render of the whole prompt
            if low <= actual <= high:
                break
            if actual > high:
                if len(fillers) == 1:
                    fillers[0] = draw(True)
                else:
                    fillers.pop()
            else:
                # add turns until their estimates cover the shortfall. The estimate counts the JSON escapes too, so it
                # runs a few percent high and the prompt closes in from below, however long it is
                est = actual
                while est < low:
                    turn = draw(small=short or (target - est) < 700)     # a short bucket needs many turns, not long ones
                    tokens = _estimate(renderer, turn)
                    tries = 0
                    while est + tokens > high and tries < 12:      # would overshoot: draw a smaller turn
                        turn = draw(True)
                        tokens = _estimate(renderer, turn)
                        tries += 1
                    fillers.append(turn)
                    est += tokens
            actual = count()
        if not low <= actual <= high:
            reason = f"no filler brought the prompt within 2% of {target} tokens (last: {actual})"
            continue
        n_events = len(task["events"])
        if len(fillers) < n_events and not short:
            raise DoesNotFit(f"{task_id}: {len(fillers)} filler turns cannot keep {n_events} events in the first half "
                             f"of a {target}-token conversation")
        turns, after = arrange(task["events"], fillers, gap_order)
        assert after >= 1
        msgs = build_messages(turns, task["final_user"])
        return {"id": task_id, "bucket": bucket, "index": index, "level": level, "scenario": scenario,
                "records": task["names"], "target": task["names"][task["target"]], "target_tokens": target,
                "prompt_tokens": actual, "n_events": n_events, "n_filler_turns": len(fillers), "n_filler_after": after,
                "events_in_first_half": len(fillers) >= n_events, "attempt": attempt, "messages": msgs,
                "expected": task["expected"], "history": task["history"], "distractors": pool}
    raise DoesNotFit(f"{task_id}: level {level} does not fit {target} tokens ({reason})")


# --------------------------------------------------------------------------- the two sets
def study_task(bucket: str, index: int, levels: tuple[int, ...], renderer: Any, *, seed: int = SEED,
               target: int | None = None, short: bool | None = None) -> dict[str, Any]:
    """Task ``index`` of a bucket. Its level and scenario depend on the index only, so only the length varies (H4)."""
    return make_task(task_id=f"sc2-{bucket}-{index:02d}", tag=f"statecarry-v2/{seed}/{bucket}/{index}", bucket=bucket,
                     index=index, level=levels[index % len(levels)], scenario=ORDER_OF_SCENARIOS[index % 4],
                     renderer=renderer, target=target or BUCKETS[bucket], short=short)


def dev_plan(buckets: tuple[str, ...] = DEV_BUCKETS, levels: tuple[int, ...] = LEVELS,
             per_level: int = DEV_PER_LEVEL) -> list[tuple[str, int, int, str]]:
    """(bucket, level, index, scenario) of every development task; the scenarios rotate over the whole set."""
    plan = [(b, lv, i) for b in buckets for lv in levels for i in range(per_level)]
    return [(b, lv, i, ORDER_OF_SCENARIOS[k % 4]) for k, (b, lv, i) in enumerate(plan)]


def dev_task(bucket: str, level: int, index: int, scenario: str, renderer: Any, *, seed: int = SEED,
             target: int | None = None, short: bool | None = None) -> dict[str, Any]:
    return make_task(task_id=f"sc2dev-{bucket}-L{level}-{index}", tag=f"statecarry-v2-dev/{seed}/{bucket}/{level}/{index}",
                     bucket=bucket, index=index, level=level, scenario=scenario, renderer=renderer,
                     target=target or BUCKETS[bucket], short=short)


def _document(which: str, tasks: list[dict], buckets: dict[str, int], levels: tuple[int, ...], seed: int,
              tokenizer_dir: str | None) -> dict[str, Any]:
    return {"schema": SCHEMA, "set": which, "seed": seed, "tolerance": TOLERANCE, "buckets": buckets, "levels": list(levels),
            "tokenizer": Path(tokenizer_dir).name if tokenizer_dir else None,
            "tools": {kind: tools(kind) for kind in ORDER_OF_SCENARIOS}, "tasks": tasks}


def _renderer(tokenizer_dir: str | None, renderer: Any) -> Any:
    if renderer is not None:
        return renderer
    from samebits.chat import ChatRenderer

    return ChatRenderer.from_pretrained(tokenizer_dir)


def generate_study(tokenizer_dir: str | None, levels: tuple[int, ...], *, buckets: dict[str, int] | None = None,
                   per_bucket: int = TASKS_PER_BUCKET, seed: int = SEED, renderer: Any = None,
                   short: bool | None = None) -> dict[str, Any]:
    if tuple(levels) not in TRIPLES:
        raise ValueError(f"the study uses three consecutive levels, not {levels}")
    renderer = _renderer(tokenizer_dir, renderer)
    buckets = buckets or BUCKETS
    tasks = []
    for bucket, target in buckets.items():
        for i in range(per_bucket):
            tasks.append(study_task(bucket, i, tuple(levels), renderer, seed=seed, target=target, short=short))
            log.info("generated %s (level %d, %d tokens)", tasks[-1]["id"], tasks[-1]["level"], tasks[-1]["prompt_tokens"])
    return _document("study", tasks, buckets, tuple(levels), seed, tokenizer_dir)


def generate_dev(tokenizer_dir: str | None, *, buckets: dict[str, int] | None = None, levels: tuple[int, ...] = LEVELS,
                 per_level: int = DEV_PER_LEVEL, seed: int = SEED, renderer: Any = None,
                 short: bool | None = None) -> dict[str, Any]:
    renderer = _renderer(tokenizer_dir, renderer)
    buckets = buckets or {b: BUCKETS[b] for b in DEV_BUCKETS}
    tasks = []
    for bucket, level, i, scenario in dev_plan(tuple(buckets), levels, per_level):
        tasks.append(dev_task(bucket, level, i, scenario, renderer, seed=seed, target=buckets[bucket], short=short))
        log.info("generated %s (%s, %d tokens)", tasks[-1]["id"], scenario, tasks[-1]["prompt_tokens"])
    return _document("dev", tasks, buckets, levels, seed, tokenizer_dir)


def write_dataset(doc: dict[str, Any], out: Path) -> str:
    """Write ``out`` and ``out``.sha256 (version 1's byte format); returns the sha256."""
    return v1.write_dataset(doc, out, out.with_suffix(".sha256"))


def load_dataset(path: Path = STUDY_FILE) -> dict[str, Any]:
    return v1.load_dataset(path, Path(path).with_suffix(".sha256"))


def make_items_doc(dataset: dict[str, Any], dataset_sha256: str, dataset_path: str) -> dict[str, Any]:
    """Version 1's item list format (the 9B skips 64k; ``prompt_tokens_max`` per item), naming this dataset: at the
    top, and on every item, because the runner hands an adapter a copy of the list that holds the items only."""
    doc = v1.make_items_doc(dataset, dataset_sha256)
    named = {"dataset": dataset_path, "dataset_sha256": dataset_sha256}
    return {**doc, **named, "items": [{**it, **named} for it in doc["items"]]}


def items_text(doc: dict[str, Any]) -> str:
    return json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=1) + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
