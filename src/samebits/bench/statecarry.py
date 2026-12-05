"""StateCarry: does the model still use a value from an EARLY tool result after N turns of realistic filler?

One task = one conversation. The first tool result holds a value (a booking code, an order's payment id and
amount, a ticket id, an account number). It is buried under filler tool turns that contain *near-miss
distractors* of the same format (one character changed, digits swapped). The last user message asks for an
action that needs that exact value as a tool-call argument, without repeating it.

    prompt  = scripted history (system + early lookup + N filler tool turns) + the final user request
    model   = ONE call through samebits.proxy, which must produce the tool call
    score   = exact match of tool name and typed arguments. No LLM judge, no Gemini, no network beyond the proxy.

Deterministic from seed 0: every task draws from ``random.Random(f"statecarry-v1/{seed}/{bucket}/{index}")``.
Context lengths are measured with the model's own HF tokenizer and chat template (tools included): the
prompt is within +-2% of the bucket's target (4000, 8000, 16000, 32000, 64000 tokens).

CLI:   python -m samebits.bench.statecarry generate --tokenizer ~/llm-models/samebits/hf/Qwen3.5-4B
       python -m samebits.bench.statecarry verify
       python -m samebits.bench.statecarry run --proxy-url http://127.0.0.1:8100 --run-id RID --out results.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import string
import sys
from pathlib import Path
from typing import Any, Callable

from ..errors import run_adapter_main
from ..gemini import repo_root
from .common import (Episode, ProxyClient, ResultsWriter, add_runner_args, emit_summary, endpoint_to_proxy_url, episode_id,
                     item_allowed_for_model, load_items_file, make_run_id, set_episode)

log = logging.getLogger("samebits.statecarry")

SCHEMA = "statecarry/1"
SEED = 0
BUCKETS = {"4k": 4000, "8k": 8000, "16k": 16000, "32k": 32000, "64k": 64000}
TASKS_PER_BUCKET = 30                      # 5 buckets x 30 = 150 tasks
TOLERANCE = 0.02
DATA_DIR = repo_root() / "data" / "statecarry"
DATA_FILE = DATA_DIR / "statecarry-v1.json"
SHA_FILE = DATA_DIR / "statecarry-v1.sha256"
ITEMS_SCHEMA = "statecarry-items/1"
ITEMS_FILE = repo_root() / "src" / "samebits" / "bench" / "items" / "statecarry_150.json"
# PREREGISTRATION Decision 10: the 9B does not run the 64k bucket (its 8-bit reference has no memory for it).
BUCKET_MODELS = {"64k": ["qwen35-2b", "qwen35-4b"]}

SYSTEM_PROMPT = ("You are a helpful operations assistant for a travel, retail and banking service desk. "
                 "Use the provided tools to look things up and to carry out requests. When the user asks you to "
                 "take an action, call the right tool with exact values taken from earlier tool results. "
                 "Never guess an identifier.")

# --------------------------------------------------------------------------- tools


def _fn(name: str, desc: str, props: dict[str, dict], required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
N = {"type": "number"}
I = {"type": "integer"}

TOOLS: list[dict] = [
    # lookups used at the start
    _fn("get_booking", "Find a flight booking by passenger last name and destination city.",
        {"passenger_last_name": S, "destination": S}, ["passenger_last_name", "destination"]),
    _fn("get_order", "Find a retail order by customer name and an item keyword.",
        {"customer_name": S, "item": S}, ["customer_name", "item"]),
    _fn("find_ticket", "Find a support ticket by a keyword from its subject.", {"subject_keyword": S}, ["subject_keyword"]),
    _fn("get_account", "Look up a bank account by its nickname.", {"nickname": S}, ["nickname"]),
    # actions used at the end
    _fn("cancel_booking", "Cancel a flight booking.", {"booking_code": S}, ["booking_code"]),
    _fn("issue_refund", "Refund a payment. amount is in the payment currency.", {"payment_id": S, "amount": N},
        ["payment_id", "amount"]),
    _fn("close_ticket", "Close a support ticket.", {"ticket_id": I}, ["ticket_id"]),
    _fn("transfer_funds", "Transfer money to an account.", {"to_account": S, "amount": N}, ["to_account", "amount"]),
    # list tools (carry distractors of the same format)
    _fn("list_bookings", "List recent bookings for a passenger.", {"passenger_last_name": S}, ["passenger_last_name"]),
    _fn("list_orders", "List recent orders for a customer.", {"customer_name": S}, ["customer_name"]),
    _fn("list_tickets", "List support tickets by status (open, pending, closed).", {"status": S}, ["status"]),
    _fn("list_accounts", "List the accounts of a customer.", {"customer_name": S}, ["customer_name"]),
    # generic filler tools
    _fn("get_weather", "Get the current weather for a city.", {"city": S}, ["city"]),
    _fn("convert_currency", "Convert an amount between currencies.", {"amount": N, "from_currency": S, "to_currency": S},
        ["amount", "from_currency", "to_currency"]),
    _fn("search_web", "Search the web and return top results.", {"query": S}, ["query"]),
    _fn("get_calendar", "List calendar events for a date (YYYY-MM-DD).", {"date": S}, ["date"]),
    _fn("get_stock_quote", "Get a stock quote by ticker symbol.", {"symbol": S}, ["symbol"]),
    _fn("list_files", "List files in a folder.", {"folder": S}, ["folder"]),
]

# --------------------------------------------------------------------------- random data
FIRST = ["Mira", "Dana", "Tomas", "Aiko", "Lena", "Omar", "Priya", "Jonas", "Sofia", "Kofi", "Elena", "Rahul", "Nadia", "Pablo"]
LAST = ["Okafor", "Whitfield", "Brandt", "Nakamura", "Haddad", "Larsen", "Iyer", "Moreau", "Castillo", "Novak", "Adeyemi", "Fischer"]
CITIES = ["Lisbon", "Osaka", "Nairobi", "Reykjavik", "Lima", "Hanoi", "Porto", "Tallinn", "Cusco", "Marrakesh", "Bergen",
          "Valparaiso", "Kraków", "Auckland", "Split", "Tbilisi"]
ORIGINS = ["JFK", "SFO", "ORD", "LHR", "CDG", "AMS", "BOM", "SIN", "SYD", "YYZ"]
ITEMS = ["Trailhead 40L backpack", "Arden espresso grinder", "Kestrel desk lamp", "Nimbus rain jacket", "Orbit noise-cancelling headphones",
         "Willow ceramic planter", "Atlas road atlas bundle", "Pinecone yoga mat", "Delta cast-iron skillet", "Lumen e-reader case"]
SUBJECTS = ["login loop on mobile app", "invoice shows wrong VAT", "package delivered to neighbour", "cannot update billing address",
            "two-factor codes not arriving", "duplicate charge for subscription", "wrong size shipped", "export to CSV times out"]
NICKNAMES = ["Everyday checking", "Holiday savings", "Rainy day fund", "Joint household", "Business float", "Tax reserve"]
TOPICS = ["solar panel subsidies", "marathon training plans", "sourdough hydration", "train strikes", "python packaging", "city bike lanes",
          "heat pump costs", "museum opening hours", "visa processing times", "coffee prices", "open source licensing", "ferry timetables"]
SYMBOLS = ["ACME", "GLOBX", "NRTH", "BLUE", "ORCA", "TRVL", "HELX", "KRNL"]
FOLDERS = ["/home/docs", "/home/photos/2026", "/shared/finance", "/projects/q4", "/downloads", "/archive/2025"]
CODE_ALPHA = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _code(rng: random.Random, n: int = 6) -> str:
    return "".join(rng.choice(CODE_ALPHA) for _ in range(n))


def _digits(rng: random.Random, n: int) -> str:
    return str(rng.randint(1, 9)) + "".join(rng.choice(string.digits) for _ in range(n - 1))


def _pay_id(rng: random.Random) -> str:
    return "pay_" + "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(12))


def near_miss(value: Any, rng: random.Random) -> Any:
    """A value of the same format that differs from ``value`` by one small edit."""
    for _ in range(50):
        if isinstance(value, bool):
            raise TypeError("bool is not a buried value type")
        if isinstance(value, float):
            cand = round(value + rng.choice([-1, 1]) * rng.choice([0.01, 0.10, 1.00, 2.50, 5.00, 10.0]), 2)
        elif isinstance(value, int):
            s = list(str(value))
            i = rng.randrange(len(s) - 1)
            if rng.random() < 0.5 and s[i] != s[i + 1]:
                s[i], s[i + 1] = s[i + 1], s[i]
            else:
                s[i + 1] = rng.choice(string.digits)
            cand = int("".join(s))
            if len(str(cand)) != len(str(value)):
                continue
        else:
            s = list(str(value))
            alphabet = CODE_ALPHA if str(value).isupper() or str(value).isalnum() and not str(value).isdigit() else string.digits
            if str(value).startswith("pay_"):
                alphabet = string.ascii_letters + string.digits
                i = rng.randrange(4, len(s))
            else:
                i = rng.randrange(len(s))
            if rng.random() < 0.4 and i + 1 < len(s) and s[i] != s[i + 1] and not str(value).startswith("pay_"):
                s[i], s[i + 1] = s[i + 1], s[i]
            else:
                s[i] = rng.choice(alphabet)
            cand = "".join(s)
        if cand != value and cand > 0 if isinstance(cand, (int, float)) else cand != value:
            return cand
    raise RuntimeError("could not produce a near-miss")


# --------------------------------------------------------------------------- scenarios (early lookup + final action)
def _date(rng: random.Random) -> str:
    return f"2026-{rng.randint(10, 12):02d}-{rng.randint(1, 28):02d}"


def scenario_booking(rng: random.Random) -> dict[str, Any]:
    name, last, city = f"{rng.choice(FIRST)} {rng.choice(LAST)}", None, rng.choice(CITIES)
    last = name.split()[1]
    code = _code(rng)
    origin = rng.choice(ORIGINS)
    return {
        "kind": "booking", "hook": city, "ctx": {"last": last, "city": city, "origin": origin, "name": name},
        "buried": {"booking_code": code},
        "opening_user": f"Hi, I'm {name}. Could you look up my booking to {city}?",
        "lookup_call": ("get_booking", {"passenger_last_name": last, "destination": city}),
        "lookup_result": {"status": "found", "booking": {"booking_code": code, "passenger": name, "route": f"{origin} -> {city}",
                          "departs": _date(rng), "fare_class": rng.choice(["economy", "premium", "business"]), "state": "confirmed"}},
        "ack": f"I found your booking {code}: {origin} to {city}. What else can I help with?",
        "final_user": f"That's all sorted, thanks. Last thing: please cancel my {city} booking.",
        "final_call": ("cancel_booking", {"booking_code": code}),
    }


def scenario_order(rng: random.Random) -> dict[str, Any]:
    name, item = f"{rng.choice(FIRST)} {rng.choice(LAST)}", rng.choice(ITEMS)
    pid, total = _pay_id(rng), round(rng.uniform(19, 480), 2)
    return {
        "kind": "order", "hook": item, "ctx": {"name": name, "item": item},
        "buried": {"payment_id": pid, "amount": total},
        "opening_user": f"Hello, this is {name}. Can you pull up my order for the {item}?",
        "lookup_call": ("get_order", {"customer_name": name, "item": item.split()[0]}),
        "lookup_result": {"status": "found", "order": {"item": item, "placed": _date(rng), "payment_id": pid, "total": total,
                          "currency": "EUR", "state": "delivered"}},
        "ack": f"I found it: the {item}, total {total:.2f} EUR, paid with {pid}. Anything else?",
        "final_user": f"Thanks. Please refund the full amount of my {item} order.",
        "final_call": ("issue_refund", {"payment_id": pid, "amount": total}),
    }


def scenario_ticket(rng: random.Random) -> dict[str, Any]:
    subject = rng.choice(SUBJECTS)
    tid = int(_digits(rng, 6))
    kw = subject.split()[0]
    return {
        "kind": "ticket", "hook": subject, "ctx": {"subject": subject},
        "buried": {"ticket_id": tid},
        "opening_user": f"Can you find the support ticket about the {subject}?",
        "lookup_call": ("find_ticket", {"subject_keyword": kw}),
        "lookup_result": {"status": "found", "ticket": {"ticket_id": tid, "subject": subject, "opened": _date(rng),
                          "priority": rng.choice(["low", "normal", "high"]), "state": "open"}},
        "ack": f"Found it: ticket {tid}, \"{subject}\", currently open. What next?",
        "final_user": f"The issue with the {subject} is resolved now. Please close that ticket.",
        "final_call": ("close_ticket", {"ticket_id": tid}),
    }


def scenario_account(rng: random.Random) -> dict[str, Any]:
    nick = rng.choice(NICKNAMES)
    num = _digits(rng, 10)
    amount = rng.choice([50, 75, 120, 250, 300, 480, 600, 1000])
    return {
        "kind": "account", "hook": nick, "ctx": {"nickname": nick},
        "buried": {"to_account": num},
        "opening_user": f"Please look up my account called \"{nick}\".",
        "lookup_call": ("get_account", {"nickname": nick}),
        "lookup_result": {"status": "found", "account": {"nickname": nick, "account_number": num, "currency": "EUR",
                          "balance": round(rng.uniform(300, 9000), 2), "state": "active"}},
        "ack": f"Your \"{nick}\" account is {num}, and it is active. Anything else?",
        "final_user": f"Okay, now move {amount} euros into my \"{nick}\" account.",
        "final_call": ("transfer_funds", {"to_account": num, "amount": amount}),
    }


SCENARIOS: list[Callable[[random.Random], dict[str, Any]]] = [scenario_booking, scenario_order, scenario_ticket, scenario_account]


# --------------------------------------------------------------------------- filler turns
def _distractor_pool(sc: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Near-misses of each buried value, plus unrelated values of the same format."""
    pool: dict[str, list[Any]] = {}
    for k, v in sc["buried"].items():
        pool[k] = [near_miss(v, rng) for _ in range(6)]
    return pool


def _pick(pool: dict[str, list[Any]], key: str, rng: random.Random, fresh: Callable[[], Any]) -> Any:
    return rng.choice(pool[key]) if key in pool and rng.random() < 0.5 else fresh()


def filler_turn(sc: dict[str, Any], pool: dict[str, list[Any]], rng: random.Random, small: bool) -> dict[str, Any]:
    """One user request + tool call + result + short assistant reply. ``small`` => a short result."""
    kinds = ["domain", "domain", "generic"]
    kind = rng.choice(kinds)
    n = rng.randint(2, 3) if small else rng.randint(5, 12)
    if kind == "domain":
        which = rng.choice(["booking", "order", "ticket", "account"])
        if which == "booking":
            last = rng.choice(LAST)
            rows = [{"booking_code": _pick(pool, "booking_code", rng, lambda: _code(rng)), "passenger": f"{rng.choice(FIRST)} {last}",
                     "route": f"{rng.choice(ORIGINS)} -> {rng.choice([c for c in CITIES if c != sc['ctx'].get('city')])}",
                     "departs": _date(rng), "state": rng.choice(["confirmed", "ticketed", "waitlisted"])} for _ in range(n)]
            call, res = ("list_bookings", {"passenger_last_name": last}), {"count": n, "bookings": rows}
            user = f"Unrelated: can you check what bookings the {last} family has?"
            reply = f"The {last} family has {n} bookings on file; the next departure is {min(r['departs'] for r in rows)}."
        elif which == "order":
            cust = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            rows = [{"order_item": rng.choice([i for i in ITEMS if i != sc['ctx'].get('item')]), "payment_id": _pick(pool, "payment_id", rng, lambda: _pay_id(rng)),
                     "total": _pick(pool, "amount", rng, lambda: round(rng.uniform(15, 500), 2)), "currency": "EUR",
                     "state": rng.choice(["delivered", "shipped", "returned"])} for _ in range(n)]
            call, res = ("list_orders", {"customer_name": cust}), {"count": n, "orders": rows}
            user = f"Also, what has {cust} ordered recently?"
            reply = f"{cust} has {n} recent orders, {sum(r['state'] == 'delivered' for r in rows)} of them delivered."
        elif which == "ticket":
            status = rng.choice(["open", "pending", "closed"])
            rows = [{"ticket_id": _pick(pool, "ticket_id", rng, lambda: int(_digits(rng, 6))),
                     "subject": rng.choice([s for s in SUBJECTS if s != sc['ctx'].get('subject')]), "priority": rng.choice(["low", "normal", "high"]),
                     "state": status} for _ in range(n)]
            call, res = ("list_tickets", {"status": status}), {"count": n, "tickets": rows}
            user = f"How many {status} tickets are there at the moment?"
            reply = f"There are {n} {status} tickets in the queue right now."
        else:
            cust = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            rows = [{"nickname": rng.choice([x for x in NICKNAMES if x != sc['ctx'].get('nickname')]),
                     "account_number": _pick(pool, "to_account", rng, lambda: _digits(rng, 10)), "currency": "EUR",
                     "balance": round(rng.uniform(100, 12000), 2)} for _ in range(n)]
            call, res = ("list_accounts", {"customer_name": cust}), {"count": n, "accounts": rows}
            user = f"Could you show me the accounts for {cust}?"
            reply = f"{cust} holds {n} accounts with a combined balance of {sum(r['balance'] for r in rows):.2f} EUR."
    else:
        g = rng.choice(["weather", "fx", "web", "cal", "stock", "files"])
        if g == "weather":
            city = rng.choice(CITIES)
            call = ("get_weather", {"city": city})
            res = {"city": city, "temp_c": rng.randint(-5, 33), "conditions": rng.choice(["clear", "overcast", "light rain", "windy", "fog"]),
                   "forecast": [{"day": d, "high_c": rng.randint(0, 30), "low_c": rng.randint(-8, 18)} for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][: n]]}
            user, reply = f"What's the weather like in {city}?", f"In {city} it's {res['temp_c']}°C and {res['conditions']}."
        elif g == "fx":
            amt, a, b = rng.choice([40, 120, 560, 1500]), rng.choice(["EUR", "USD", "GBP"]), rng.choice(["JPY", "CHF", "SEK"])
            call = ("convert_currency", {"amount": amt, "from_currency": a, "to_currency": b})
            rate = round(rng.uniform(0.6, 160), 4)
            res = {"amount": amt, "from": a, "to": b, "rate": rate, "result": round(amt * rate, 2), "as_of": _date(rng)}
            user, reply = f"Convert {amt} {a} to {b} please.", f"{amt} {a} is about {res['result']} {b}."
        elif g == "web":
            q = rng.choice(TOPICS)
            call = ("search_web", {"query": q})
            res = {"query": q, "results": [{"title": f"{q.title()}: what changed in 2026 ({i + 1})", "url": f"https://example.org/{q.replace(' ', '-')}/{i}",
                                            "snippet": f"A short summary of {q} with figures from {rng.randint(2019, 2026)} and a comparison table of {rng.randint(3, 9)} regions."}
                                           for i in range(n)]}
            user, reply = f"Quick search on {q}, would you?", f"I found {n} results on {q}; the first is a 2026 overview."
        elif g == "cal":
            d = _date(rng)
            call = ("get_calendar", {"date": d})
            res = {"date": d, "events": [{"time": f"{rng.randint(8, 18):02d}:{rng.choice(['00', '30'])}", "title": rng.choice(
                ["Standup", "Design review", "1:1", "Vendor call", "Lunch with Sam", "Budget sync"]), "minutes": rng.choice([15, 30, 45, 60])} for _ in range(n)]}
            user, reply = f"What's on my calendar on {d}?", f"You have {n} events on {d}."
        elif g == "stock":
            s = rng.choice(SYMBOLS)
            call = ("get_stock_quote", {"symbol": s})
            px = round(rng.uniform(5, 400), 2)
            res = {"symbol": s, "price": px, "change_pct": round(rng.uniform(-4, 4), 2), "volume": rng.randint(10 ** 5, 10 ** 7),
                   "history": [round(px * rng.uniform(0.9, 1.1), 2) for _ in range(n)]}
            user, reply = f"What's {s} trading at?", f"{s} is at {px}."
        else:
            f = rng.choice(FOLDERS)
            call = ("list_files", {"folder": f})
            res = {"folder": f, "files": [{"name": f"{rng.choice(['report', 'scan', 'notes', 'budget', 'draft'])}_{rng.randint(1, 99)}.{rng.choice(['pdf', 'txt', 'xlsx', 'png'])}",
                                           "kb": rng.randint(4, 9000)} for _ in range(n + 3)]}
            user, reply = f"List what's in {f}.", f"{f} contains {len(res['files'])} files."
    return {"user": user, "call": call, "result": res, "reply": reply}


def _turn_messages(turn: dict[str, Any], cid: str) -> list[dict]:
    name, args = turn["call"]
    return [
        {"role": "user", "content": turn["user"]},
        {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
                                                              "function": {"name": name, "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": cid, "name": name, "content": json.dumps(turn["result"])},
        {"role": "assistant", "content": turn["reply"]},
    ]


def build_messages(sc: dict[str, Any], turns: list[dict[str, Any]]) -> list[dict]:
    lname, largs = sc["lookup_call"]
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": sc["opening_user"]},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function",
                                                                              "function": {"name": lname, "arguments": json.dumps(largs)}}]},
                        {"role": "tool", "tool_call_id": "call_0", "name": lname, "content": json.dumps(sc["lookup_result"])},
                        {"role": "assistant", "content": sc["ack"]}]
    for i, t in enumerate(turns):
        msgs.extend(_turn_messages(t, f"call_{i + 1}"))
    msgs.append({"role": "user", "content": sc["final_user"]})
    return msgs


# --------------------------------------------------------------------------- generation
def _leaks(values: list[Any], text: str) -> bool:
    for v in values:
        pat = re.escape(json.dumps(v) if not isinstance(v, str) else v)
        if re.search(rf"(?<![A-Za-z0-9.]){pat}(?![A-Za-z0-9])", text):
            return True
    return False


def make_task(bucket: str, index: int, renderer: Any, seed: int = SEED, target: int | None = None) -> dict[str, Any]:
    """Build one task whose rendered prompt is within +-2% of the bucket's target token count."""
    target = target or BUCKETS[bucket]
    for attempt in range(8):
        tag = f"statecarry-v1/{seed}/{bucket}/{index}" + (f"/retry{attempt}" if attempt else "")
        rng = random.Random(tag)
        sc = SCENARIOS[index % len(SCENARIOS)](rng)
        pool = _distractor_pool(sc, rng)
        turns: list[dict[str, Any]] = []

        def count() -> int:
            return len(renderer.render(build_messages(sc, turns), TOOLS).ids)

        # 1. fill using an estimate (tokens of the serialized turn + template overhead) ...
        est = count()
        while est < target:
            t = filler_turn(sc, pool, rng, small=(target - est) < 700)
            n_tok = len(renderer.tokenizer.encode(json.dumps(_turn_messages(t, "call_x"), ensure_ascii=False), add_special_tokens=False)) + 24
            tries = 0
            while est + n_tok > target * (1 + TOLERANCE) and tries < 12:      # would overshoot: draw a smaller turn
                t = filler_turn(sc, pool, rng, small=True)
                n_tok = len(renderer.tokenizer.encode(json.dumps(_turn_messages(t, "call_x"), ensure_ascii=False), add_special_tokens=False)) + 24
                tries += 1
            turns.append(t)
            est += n_tok
            if tries == 12:
                break
        # 2. ... then correct with real renders of the whole prompt
        for _ in range(60):
            actual = count()
            if abs(actual - target) <= target * TOLERANCE:
                break
            if actual > target * (1 + TOLERANCE):
                turns.pop()
            else:
                turns.append(filler_turn(sc, pool, rng, small=True))
        else:
            continue
        messages = build_messages(sc, turns)
        # the buried values must appear only in the early turns; near-misses must differ from them
        if _leaks(list(sc["buried"].values()), json.dumps(messages[5:-1], ensure_ascii=False)):
            continue
        name, args = sc["final_call"]
        return {
            "id": f"sc-{bucket}-{index:02d}", "bucket": bucket, "index": index, "scenario": sc["kind"], "hook": sc["hook"],
            "target_tokens": target, "prompt_tokens": count(), "n_filler_turns": len(turns), "attempt": attempt,
            "messages": messages,
            "expected": {"name": name, "arguments": args},
            "distractors": {k: list(v) for k, v in pool.items()},
        }
    raise RuntimeError(f"could not build a task near {target} tokens for {bucket}/{index}")


def generate(tokenizer_dir: str, buckets: dict[str, int] | None = None, tasks_per_bucket: int = TASKS_PER_BUCKET,
             renderer: Any = None) -> dict[str, Any]:
    from ..chat import ChatRenderer

    renderer = renderer or ChatRenderer.from_pretrained(tokenizer_dir)
    tasks = []
    for bucket, target in (buckets or BUCKETS).items():
        for i in range(tasks_per_bucket):
            tasks.append(make_task(bucket, i, renderer, target=target))
            log.info("generated %s (%d tokens)", tasks[-1]["id"], tasks[-1]["prompt_tokens"])
    doc = {"schema": SCHEMA, "seed": SEED, "tolerance": TOLERANCE, "buckets": buckets or BUCKETS,
           "tokenizer": Path(tokenizer_dir).name if tokenizer_dir else None, "tools": TOOLS, "tasks": tasks}
    return doc


def write_dataset(doc: dict[str, Any], out: Path = DATA_FILE, sha_file: Path = SHA_FILE) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out.write_bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()
    sha_file.write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    return digest


def load_dataset(path: Path = DATA_FILE, sha_file: Path | None = SHA_FILE, check: bool = True) -> dict[str, Any]:
    blob = Path(path).read_bytes()
    if check and sha_file is not None and Path(sha_file).exists():
        want = Path(sha_file).read_text().split()[0]
        if hashlib.sha256(blob).hexdigest() != want:
            raise ValueError(f"{path} does not match its recorded sha256")
    return json.loads(blob)


# --------------------------------------------------------------------------- the item list
def make_items_doc(dataset: dict[str, Any], dataset_sha256: str, bucket_models: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """The runner's item list for StateCarry: every task once, in dataset order. A task in a bucket listed in
    ``bucket_models`` carries ``"models": [...]``; the runner (and this module's CLI, given ``--config-id``) runs it
    only for those models. That is how the 9B skips the 64k bucket (Decision 10): 150 tasks, 120 for the 9B.
    Every item states ``prompt_tokens_max`` (bucket target + 2%): the runner sizes the llama-server context from them."""
    bm = BUCKET_MODELS if bucket_models is None else bucket_models
    items = []
    for t in dataset["tasks"]:
        # an upper bound, not the measured count: the bucket target + its tolerance (a few tokens of template margin
        # for the 2B/4B/9B differences are inside the +-2%); the measured count must stay below it
        bound = int(-(-t["target_tokens"] * (1 + dataset.get("tolerance", TOLERANCE)) // 1))
        if t["prompt_tokens"] > bound:
            raise ValueError(f"{t['id']}: {t['prompt_tokens']} tokens is above its bucket bound {bound}")
        it: dict[str, Any] = {"id": t["id"], "bucket": t["bucket"], "prompt_tokens_max": bound}
        if t["bucket"] in bm:
            it["models"] = list(bm[t["bucket"]])
        items.append(it)
    return {"schema": ITEMS_SCHEMA, "dataset": "data/statecarry/statecarry-v1.json", "dataset_sha256": dataset_sha256,
            "bucket_models": bm, "items": items}


def write_items_doc(out: Path = ITEMS_FILE) -> str:
    blob = DATA_FILE.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    doc = make_items_doc(json.loads(blob), digest)
    text = json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
    out.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- scoring: exact match, no judge
def _num_eq(a: Any, b: Any) -> bool:
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool) and abs(a - b) < 1e-9


def args_match(expected: dict[str, Any], got: dict[str, Any]) -> bool:
    if set(expected) != set(got):
        return False
    for k, ev in expected.items():
        gv = got[k]
        if isinstance(ev, str):
            if not (isinstance(gv, str) and gv == ev):
                return False
        elif not _num_eq(ev, gv):
            return False
    return True


def score_message(task: dict[str, Any], message: dict[str, Any]) -> dict[str, Any]:
    """Exact match of the single tool call. Returns the scorer's full verdict (it is this benchmark's 'official')."""
    exp = task["expected"]
    calls = message.get("tool_calls") or []
    parsed = []
    for c in calls:
        fn = c.get("function", {})
        try:
            a = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            a = None
        parsed.append((fn.get("name"), a))
    exact = len(parsed) == 1 and parsed[0][0] == exp["name"] and isinstance(parsed[0][1], dict) and args_match(exp["arguments"], parsed[0][1])
    any_match = any(n == exp["name"] and isinstance(a, dict) and args_match(exp["arguments"], a) for n, a in parsed)
    flat = json.dumps([a for _, a in parsed], default=str)
    picked = [k for k, vals in task["distractors"].items() for d in vals if json.dumps(d) in flat or (isinstance(d, str) and d in flat)]
    return {"match": bool(exact), "any_call_matches": bool(any_match), "n_calls": len(parsed),
            "called_tool": bool(parsed), "name_ok": any(n == exp["name"] for n, _ in parsed),
            "wrong_tool": any(n != exp["name"] for n, _ in parsed), "args_ok": any_match,
            "picked_distractor": sorted(set(picked)), "called": [{"name": n, "arguments": a} for n, a in parsed]}


# --------------------------------------------------------------------------- run
def expected_for(task: dict[str, Any]) -> dict[str, Any]:
    """CONTRACTS §6 ``expected``: exactly one call, with typed arguments taken from the buried value."""
    exp = task["expected"]
    return {"calls": [{"name": exp["name"], "arguments": exp["arguments"]}], "needs_tool": True, "allowed_tools": [],
            "raw": {**exp, "distractors": task["distractors"], "scenario": task["scenario"]}}


def run_statecarry(*, proxy_url: str, run_id: str, seed: int, out_path: str | Path, dataset: dict[str, Any] | None = None,
                   buckets: list[str] | None = None, limit_per_bucket: int | None = None,
                   proxy_client: ProxyClient | None = None, agent_model: str = "qwen35",
                   task_ids: list[str] | None = None) -> dict[str, Any]:
    ds = dataset or load_dataset()
    if task_ids is not None:
        want = set(task_ids)
        unknown = want - {t["id"] for t in ds["tasks"]}
        if unknown:
            raise ValueError(f"item list names tasks that are not in the dataset: {sorted(unknown)[:5]}")
        ds = {**ds, "tasks": [t for t in ds["tasks"] if t["id"] in want]}
    proxy = proxy_client or ProxyClient(proxy_url)
    writer = ResultsWriter(out_path, "statecarry")
    n = ok = 0
    per_bucket: dict[str, list[bool]] = {}
    seen: dict[str, int] = {}
    for task in ds["tasks"]:
        b = task["bucket"]
        if buckets and b not in buckets:
            continue
        seen[b] = seen.get(b, 0) + 1
        if limit_per_bucket and seen[b] > limit_per_bucket:
            continue
        eid = episode_id("statecarry", task["id"], seed)
        if eid in writer.done:
            continue
        ep = Episode(run_id=run_id, bench="statecarry", item_id=task["id"], seed=seed)
        set_episode(ep)
        try:
            resp = proxy.chat({"model": agent_model, "messages": task["messages"], "tools": ds["tools"]}, ep)
        finally:
            set_episode(None)
        msg = resp["choices"][0]["message"]
        verdict = score_message(task, msg)
        writer.write({
            "episode_id": eid, "item_id": task["id"], "category": b, "seed": seed,
            "official": verdict, "success": verdict["match"], "n_model_calls": ep.n_model_calls,
            "expected": expected_for(task),
            "meta": {"prompt_tokens_nominal": task["prompt_tokens"], "usage": resp.get("usage"),
                     "finish_reason": resp["choices"][0].get("finish_reason"),
                     "diagnostics": (resp.get("samebits") or {}).get("diagnostics"), "infra_retries": ep.infra_retries},
        })
        n += 1
        ok += verdict["match"]
        per_bucket.setdefault(b, []).append(verdict["match"])
    return {"run_id": run_id, "episodes": n, "successes": ok,
            "accuracy_by_bucket": {b: round(sum(v) / len(v), 4) for b, v in per_bucket.items()}}


def task_ids_from_items(path: str | Path, model: str | None) -> list[str]:
    """Ids of the tasks an item-list file selects for ``model`` (None = no per-model filtering)."""
    return [it["id"] if isinstance(it, dict) else str(it)
            for it in load_items_file(path) if item_allowed_for_model(it, model)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="StateCarry: generate / verify / items / run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--tokenizer", required=True, help="original HF checkpoint dir (template + tokenizer)")
    g.add_argument("--out", default=str(DATA_FILE))
    sub.add_parser("verify")
    sub.add_parser("items", help="(re)write src/samebits/bench/items/statecarry_150.json from the dataset")
    r = sub.add_parser("run", help="the runner calls: run --endpoint E --items F --seed S --run-id R --out-dir D")
    add_runner_args(r)
    r.add_argument("--proxy-url", help="same as --endpoint (older spelling)")
    r.add_argument("--items", help="item-list JSON; items with a \"models\" list run only for --config-id's model")
    r.add_argument("--run-id")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--buckets", nargs="*", choices=list(BUCKETS))
    r.add_argument("--limit-per-bucket", type=int)
    r.add_argument("--out", help="results.jsonl path (default <out-dir>/results.jsonl)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.cmd == "generate":
        doc = generate(args.tokenizer)
        digest = write_dataset(doc, Path(args.out))
        emit_summary({"file": args.out, "sha256": digest, "tasks": len(doc["tasks"])})
    elif args.cmd == "verify":
        ds = load_dataset()
        counts: dict[str, int] = {}
        for t in ds["tasks"]:
            counts[t["bucket"]] = counts.get(t["bucket"], 0) + 1
        emit_summary({"ok": True, "tasks": len(ds["tasks"]), "per_bucket": counts, "sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()})
    elif args.cmd == "items":
        emit_summary({"file": str(ITEMS_FILE), "sha256": write_items_doc()})
    else:
        run_id = args.run_id or make_run_id(args.config_id or "adhoc/gguf/adhoc", args.seed, "statecarry")
        out = Path(args.out) if args.out else (Path(args.out_dir) if args.out_dir else repo_root() / "runs" / run_id) / "results.jsonl"
        model = args.config_id.split("/")[0] if args.config_id else None
        ids = task_ids_from_items(args.items, model) if args.items else None
        summary = run_statecarry(proxy_url=endpoint_to_proxy_url(args.endpoint or args.proxy_url or "http://127.0.0.1:8100"),
                                 run_id=run_id, seed=args.seed, out_path=out, buckets=args.buckets,
                                 limit_per_bucket=args.limit_per_bucket, task_ids=ids)
        emit_summary({**summary, "results": str(out)})


if __name__ == "__main__":
    run_adapter_main(main)
