#!/usr/bin/env python3
"""Generate the SYNTHETIC FIXTURE dataset for the dashboard.

Everything written here is fake. It exists so the dashboard can be built and tested
before real runs exist. It follows docs/CONTRACTS.md §1 and §3–§8 field for field:

    fixture/FIXTURE                                   sentinel: tells export.py this is not real data
    fixture/configs/api_budget.yaml                   caps (copy of the real file's shape)
    fixture/artifacts/<model>/<runtime>-<quant>.manifest.json      §4
    fixture/runs/<run_id>/run.json                    §5
    fixture/runs/<run_id>/trace.jsonl[.zst]           §3 (hash chained; .zst once the run closed)
    fixture/runs/<run_id>/results.jsonl               §6
    fixture/runs/api_ledger.jsonl                     Gemini ledger (shape assumed, see NOTES)
    fixture/data/items.parquet                        §7

Nothing here may look like a real result: the machine chip says FIXTURE, the simulator
model says FIXTURE, item ids start with "fx_", and the outcome model is a toy.

Deterministic apart from timestamps, which are anchored at "now" so that the one
in-progress run looks live. Re-run `npm run fixture` to refresh them.

Usage: python scripts/fixture.py [--out fixture] [--seed 7]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard

ZERO_HASH = "0" * 64
PROXY_GB = 0.18          # a synthetic proxy footprint for GGUF runs (run.json ``memory``)
PINNED = {"llama_cpp_commit": "1715275", "mlx": "0.32.5", "mlx_lm": "0.32.2"}
BENCHES = ["bfcl", "tau2", "statecarry"]


def sha256_hex(b: bytes | str) -> str:
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def canon(obj: Any) -> str:
    """Canonical JSON: sorted keys, UTF-8, no spaces (CONTRACTS §3)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def rng_for(*parts: Any) -> random.Random:
    return random.Random("|".join(str(p) for p in parts))


# --------------------------------------------------------------------------- grid

@dataclass(frozen=True)
class Cfg:
    model: str
    runtime: str   # gguf | mlx
    quant: str
    tier: str      # ref | core | ext | stress | sens
    bpw_all: float
    damage: float  # toy "how much the quantization hurt" knob, 0 = reference
    calibrated: bool = False

    @property
    def config_id(self) -> str:
        return f"{self.model}/{self.runtime}/{self.quant}"

    @property
    def size_b(self) -> float:
        return {"qwen35-2b": 2.0, "qwen35-4b": 4.0, "qwen35-9b": 9.0}[self.model]


COMPETENCE = {"qwen35-2b": 0.62, "qwen35-4b": 0.76, "qwen35-9b": 0.85}   # per-step success, toy
TPS_K = {"qwen35-2b": 118.0, "qwen35-4b": 62.0, "qwen35-9b": 27.0}      # decode tok/s at 4.5 bpw, toy
PARAMS = {"qwen35-2b": 2.1e9, "qwen35-4b": 4.2e9, "qwen35-9b": 9.4e9}

CONFIGS: list[Cfg] = []
for m, refs in (("qwen35-2b", ("BF16", "bf16")), ("qwen35-4b", ("BF16", "bf16")), ("qwen35-9b", ("Q8_0", "8bit"))):
    ref_g, ref_m = refs
    CONFIGS += [
        Cfg(m, "gguf", ref_g, "ref", 16.0 if ref_g == "BF16" else 8.5, 0.0),
        Cfg(m, "mlx", ref_m, "ref", 16.0 if ref_m == "bf16" else 8.5, 0.0 if ref_m == "bf16" else 0.01),
        Cfg(m, "gguf", "Q4_K_M", "core", 4.89, 0.055),
        Cfg(m, "mlx", "4bit-gs64", "core", 4.50, 0.10),
    ]
CONFIGS += [
    Cfg("qwen35-4b", "gguf", "Q8_0", "ref", 8.5, 0.004),
    Cfg("qwen35-4b", "mlx", "8bit", "ref", 8.5, 0.01),
    Cfg("qwen35-4b", "gguf", "Q4_K_M-imat", "core", 4.89, 0.035, True),
    Cfg("qwen35-4b", "mlx", "dwq-4bit", "core", 4.50, 0.05, True),
    Cfg("qwen35-4b", "gguf", "Q3_K_M-imat", "stress", 3.89, 0.14, True),
    Cfg("qwen35-4b", "mlx", "3bit-gs64", "stress", 3.50, 0.22),
]
CFG_BY_ID = {c.config_id: c for c in CONFIGS}

# Which (config, bench, seed) cells have a run. Priority order follows PLAN.md §6: H1 core first
# (refs + Q4_K_M + 4bit-gs64, all sizes), then the calibrated pairs. The rest stays "pending".
H1_CORE = {"qwen35-4b/gguf/BF16", "qwen35-4b/mlx/bf16", "qwen35-4b/gguf/Q4_K_M", "qwen35-4b/mlx/4bit-gs64",
           "qwen35-2b/gguf/BF16", "qwen35-2b/mlx/bf16", "qwen35-2b/gguf/Q4_K_M", "qwen35-2b/mlx/4bit-gs64",
           "qwen35-9b/gguf/Q8_0", "qwen35-9b/mlx/8bit", "qwen35-9b/gguf/Q4_K_M", "qwen35-9b/mlx/4bit-gs64"}
H2_CALIBRATED = ["qwen35-4b/gguf/Q4_K_M-imat", "qwen35-4b/mlx/dwq-4bit"]


# --------------------------------------------------------------------------- tools

def fn(name: str, desc: str, props: dict[str, dict], required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


S, I, N = {"type": "string"}, {"type": "integer"}, {"type": "number"}
TOOLS: dict[str, dict] = {t["function"]["name"]: t for t in [
    fn("search_flights", "Search flights between two airports on a date (YYYY-MM-DD).",
       {"origin": S, "destination": S, "date": S}, ["origin", "destination", "date"]),
    fn("book_flight", "Book a flight for some passengers.",
       {"origin": S, "destination": S, "date": S, "passengers": I}, ["origin", "destination", "date", "passengers"]),
    fn("get_weather", "Current weather for a city.",
       {"city": S, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    fn("convert_currency", "Convert an amount between currencies.",
       {"amount": N, "from_currency": S, "to_currency": S}, ["amount", "from_currency", "to_currency"]),
    fn("set_reminder", "Create a reminder.", {"text": S, "minutes": I}, ["text", "minutes"]),
    fn("list_files", "List files in a directory.", {"path": S}, ["path"]),
    fn("read_file", "Read a text file.", {"path": S}, ["path"]),
    fn("send_email", "Send an email.", {"to": S, "subject": S, "body": S}, ["to", "subject", "body"]),
    fn("find_user", "Find a customer by email.", {"email": S}, ["email"]),
    fn("get_order", "Get an order by id.", {"order_id": S}, ["order_id"]),
    fn("cancel_order", "Cancel an order.",
       {"order_id": S, "reason": {"type": "string", "enum": ["no_longer_needed", "ordered_by_mistake"]}}, ["order_id", "reason"]),
    fn("modify_address", "Change the shipping address of an order.", {"order_id": S, "street": S, "city": S}, ["order_id", "street", "city"]),
    fn("issue_refund", "Refund an order.", {"order_id": S, "amount": N}, ["order_id", "amount"]),
    fn("get_reservation", "Get a flight reservation.", {"reservation_id": S}, ["reservation_id"]),
    fn("change_flight", "Move a reservation to a new date.", {"reservation_id": S, "new_date": S}, ["reservation_id", "new_date"]),
    fn("check_line", "Check a phone line's status.", {"phone": S}, ["phone"]),
    fn("toggle_data_roaming", "Turn data roaming on or off.", {"phone": S, "enabled": {"type": "boolean"}}, ["phone", "enabled"]),
    fn("lookup_record", "Look up a record by id.", {"record_id": S}, ["record_id"]),
    fn("fetch_page", "Fetch page N of the archive.", {"page": I}, ["page"]),
]}

BFCL_TOOLS = ["search_flights", "book_flight", "get_weather", "convert_currency", "set_reminder", "list_files", "read_file", "send_email"]
DOMAIN_TOOLS = {
    "retail": ["find_user", "get_order", "cancel_order", "modify_address", "issue_refund"],
    "airline": ["get_reservation", "change_flight"],
    "telecom": ["check_line", "toggle_data_roaming"],
}
STATE_TOOLS = ["lookup_record", "fetch_page"]

# --------------------------------------------------------------------------- items

@dataclass
class Item:
    bench: str
    item_id: str
    category: str
    tools: list[str]
    system: str | None
    # each user turn: user text, steps = list of assistant turns that must call tools
    # (each step is a list of parallel calls), final = the text the assistant ends the turn with.
    user_turns: list[dict] = field(default_factory=list)
    needs_tool: bool = True
    ctx_target: int | None = None
    answer: str | None = None   # statecarry: substring the final answer must contain

    def expected_calls(self) -> list[dict]:
        return [{"name": n, "arguments": a} for t in self.user_turns for step in t["steps"] for (n, a) in step]


def call(name: str, **args: Any) -> tuple[str, dict]:
    return (name, args)


def build_items() -> dict[str, list[Item]]:
    bf: list[Item] = []
    def add(cat, n, user_turns, tools=None, needs_tool=True):
        bf.append(Item("bfcl", f"fx_{cat}_{n:03d}", cat, tools or BFCL_TOOLS, None, user_turns, needs_tool))
    add("multi_turn_base", 1, [{"user": "Find flights from SFO to JFK on 2026-03-14, then book one for 2 passengers.",
        "steps": [[call("search_flights", origin="SFO", destination="JFK", date="2026-03-14")],
                  [call("book_flight", origin="SFO", destination="JFK", date="2026-03-14", passengers=2)]],
        "final": "I found flights SFO to JFK on 2026-03-14 and booked one for 2 passengers."}])
    add("multi_turn_base", 2, [{"user": "What's the weather in Oslo in celsius, and in Lisbon in fahrenheit?",
        "steps": [[call("get_weather", city="Oslo", unit="celsius"), call("get_weather", city="Lisbon", unit="fahrenheit")]],
        "final": "Oslo is cold and Lisbon is mild, as reported above."}])
    add("multi_turn_base", 3, [{"user": "Convert 250 USD to EUR.", "steps": [[call("convert_currency", amount=250, from_currency="USD", to_currency="EUR")]],
        "final": "250 USD is about 231 EUR."},
        {"user": "Now remind me about it in 45 minutes.", "steps": [[call("set_reminder", text="check the EUR conversion", minutes=45)]],
         "final": "Reminder set for 45 minutes."}])
    add("multi_turn_base", 4, [{"user": "List the files in /reports and read the first one.",
        "steps": [[call("list_files", path="/reports")], [call("read_file", path="/reports/q1.txt")]],
        "final": "The first report says everything is on track."}])
    add("multi_turn_miss_param", 5, [{"user": "Book me a flight to Rome.", "steps": [],
        "final": "Which city are you flying from, on what date, and for how many passengers?"},
        {"user": "From Boston, 2026-05-02, just me.",
         "steps": [[call("book_flight", origin="BOS", destination="FCO", date="2026-05-02", passengers=1)]],
         "final": "Booked BOS to FCO on 2026-05-02."}])
    add("multi_turn_miss_param", 6, [{"user": "Send an email to the team.", "steps": [],
        "final": "What should the subject and body be?"},
        {"user": "Subject 'Standup moved', body 'Standup is at 10:30 today.'",
         "steps": [[call("send_email", to="team@example.test", subject="Standup moved", body="Standup is at 10:30 today.")]],
         "final": "Email sent."}])
    add("multi_turn_miss_func", 7, [{"user": "Please delete /tmp/old_logs for me.", "steps": [],
        "final": "I don't have a tool that deletes files, so I can't do that."}], needs_tool=False)
    add("multi_turn_miss_func", 8, [{"user": "Turn off the living room lights.", "steps": [],
        "final": "I can't control lights with the tools I have."}], needs_tool=False)
    add("multi_turn_long_context", 9, [{"user": "List /archive, read /archive/a.txt, read /archive/b.txt, then tell me which mentions the budget.",
        "steps": [[call("list_files", path="/archive")], [call("read_file", path="/archive/a.txt")], [call("read_file", path="/archive/b.txt")]],
        "final": "b.txt mentions the budget."}])
    add("irrelevance", 10, [{"user": "What is the capital of Australia?", "steps": [], "final": "The capital of Australia is Canberra."}], needs_tool=False)
    add("irrelevance", 11, [{"user": "Write a haiku about autumn.", "steps": [], "final": "Leaves drift and settle / the quiet lake holds the sky / autumn breathes out slow."}], needs_tool=False)
    add("live_simple", 12, [{"user": "How much is 1200 JPY in GBP?", "steps": [[call("convert_currency", amount=1200, from_currency="JPY", to_currency="GBP")]],
        "final": "1200 JPY is about 6.3 GBP."}])

    tau: list[Item] = []
    def tadd(domain, n, tools, system, user_turns):
        tau.append(Item("tau2", f"fx_{domain}_{n:02d}", domain, tools, system, user_turns))
    pol = "You are a support agent. Follow the policy: confirm destructive actions with the user before doing them."
    tadd("retail", 1, DOMAIN_TOOLS["retail"], pol, [
        {"user": "Hi, I'm fixture-user-1@example.test. I want to cancel order W1001, I ordered it by mistake.",
         "steps": [[call("find_user", email="fixture-user-1@example.test")], [call("get_order", order_id="W1001")]],
         "final": "I found order W1001. Do you want me to cancel it (yes/no)?"},
        {"user": "Yes, cancel it.", "steps": [[call("cancel_order", order_id="W1001", reason="ordered_by_mistake")]],
         "final": "Order W1001 is cancelled."}])
    tadd("retail", 2, DOMAIN_TOOLS["retail"], pol, [
        {"user": "This is fixture-user-2@example.test. Please move order W2044 to 14 Elm Street, Portland.",
         "steps": [[call("find_user", email="fixture-user-2@example.test")], [call("get_order", order_id="W2044")]],
         "final": "Order W2044 is still pending, so I can change the address. Shall I update it to 14 Elm Street, Portland?"},
        {"user": "Go ahead.", "steps": [[call("modify_address", order_id="W2044", street="14 Elm Street", city="Portland")]],
         "final": "The address on W2044 is updated."}])
    tadd("retail", 3, DOMAIN_TOOLS["retail"], pol, [
        {"user": "fixture-user-3@example.test here. Order W3090 arrived broken, I'd like 39.5 back.",
         "steps": [[call("find_user", email="fixture-user-3@example.test")], [call("get_order", order_id="W3090")]],
         "final": "I can refund 39.5 for W3090. Please confirm."},
        {"user": "Confirmed.", "steps": [[call("issue_refund", order_id="W3090", amount=39.5)]], "final": "Refund of 39.5 issued."}])
    tadd("airline", 4, DOMAIN_TOOLS["airline"], pol, [
        {"user": "Reservation R7K2LM: can you move it to 2026-04-09?",
         "steps": [[call("get_reservation", reservation_id="R7K2LM")]],
         "final": "R7K2LM is changeable. Move it to 2026-04-09 (yes/no)?"},
        {"user": "Yes please.", "steps": [[call("change_flight", reservation_id="R7K2LM", new_date="2026-04-09")]],
         "final": "R7K2LM now departs 2026-04-09."}])
    tadd("airline", 5, DOMAIN_TOOLS["airline"], pol, [
        {"user": "What is the status of reservation Q4P9ZZ?", "steps": [[call("get_reservation", reservation_id="Q4P9ZZ")]],
         "final": "Q4P9ZZ is confirmed for 2026-06-21."}])
    tadd("telecom", 6, DOMAIN_TOOLS["telecom"], pol, [
        {"user": "My data doesn't work abroad. Line 555-0142.", "steps": [[call("check_line", phone="555-0142")]],
         "final": "Roaming is off on 555-0142. Want me to turn it on?"},
        {"user": "Yes.", "steps": [[call("toggle_data_roaming", phone="555-0142", enabled=True)]], "final": "Data roaming is now on."}])

    sc: list[Item] = []
    codes = ["K-4172", "M-9051", "T-2288", "R-6403", "Q-7719", "D-3306", "Z-1584", "B-8827"]
    ctxs = [(4096, "ctx_4k", 3), (4096, "ctx_4k", 3), (8192, "ctx_8k", 5), (8192, "ctx_8k", 5),
            (16384, "ctx_16k", 7), (16384, "ctx_16k", 7), (32768, "ctx_32k", 9), (32768, "ctx_32k", 9)]
    for i, ((ctx, cat, nf), code) in enumerate(zip(ctxs, codes), start=1):
        steps = [[call("lookup_record", record_id=f"R-{100 + i}")]] + [[call("fetch_page", page=p)] for p in range(1, nf + 1)]
        sc.append(Item("statecarry", f"fx_{cat}_{i:02d}", cat, STATE_TOOLS, None,
                       [{"user": f"Look up record R-{100 + i}, then read archive pages 1 to {nf}. Finally tell me the access code from the record.",
                         "steps": steps, "final": f"The access code from record R-{100 + i} was {code}.", "code": code}],
                       True, ctx, code))
    return {"bfcl": bf, "tau2": tau, "statecarry": sc}


ITEMS = build_items()


def env_result(item: Item, name: str, args: dict, expected: dict | None) -> tuple[str, bool]:
    """The fake tool environment. Returns (result_text, ok)."""
    if name not in TOOLS:
        return json.dumps({"error": f"unknown function '{name}'"}), False
    if expected is None or expected["name"] != name:
        return json.dumps({"status": "ok", "note": "executed (fixture env does not judge relevance)"}), True
    if canon(args) != canon(expected["arguments"]):
        return json.dumps({"error": "invalid arguments for " + name, "got": args}), False
    if name == "lookup_record":
        code = item.user_turns[0].get("code", "K-0000")
        return json.dumps({"record_id": args["record_id"], "access_code": code, "owner": "fixture"}), True
    if name == "fetch_page":
        return json.dumps({"page": args["page"], "text": f"[fixture filler text for page {args['page']}]"}), True
    return json.dumps({"status": "ok", "tool": name, "echo": args}), True


# --------------------------------------------------------------------------- model behaviour (toy)

SOFT_FORMAT = ("unclosed_function", "unclosed_tool_call", "json_format", "missing_wrapper")   # call still recovered
FAIL_KINDS_MLX = [("unclosed_function", 20), ("unclosed_tool_call", 10), ("json_format", 14), ("missing_wrapper", 6), ("bad_json", 10),
                  ("type_error", 10), ("wrong_arg", 12), ("wrong_tool", 7), ("hallucinated", 5), ("early_stop", 6)]
FAIL_KINDS_GGUF = [("unclosed_function", 6), ("unclosed_tool_call", 3), ("json_format", 4), ("missing_wrapper", 2), ("bad_json", 3),
                   ("type_error", 8), ("wrong_arg", 32), ("wrong_tool", 18), ("hallucinated", 10), ("early_stop", 14)]


FAIL_KINDS_NEUTRAL = [("unclosed_function", 5), ("unclosed_tool_call", 3), ("json_format", 3), ("missing_wrapper", 2), ("bad_json", 3),
                      ("type_error", 8), ("wrong_arg", 30), ("wrong_tool", 18), ("hallucinated", 10), ("early_stop", 18)]


def pick_kind(rng: random.Random, runtime: str) -> str:
    """runtime = 'gguf' | 'mlx' | 'neutral'. Damage-induced failures differ by runtime, baseline ones do not."""
    table = {"mlx": FAIL_KINDS_MLX, "gguf": FAIL_KINDS_GGUF}.get(runtime, FAIL_KINDS_NEUTRAL)
    r = rng.uniform(0, sum(w for _, w in table))
    for k, w in table:
        r -= w
        if r <= 0:
            return k
    return table[-1][0]


def xml_call(name: str, args: dict, *, close_function=True, close_call=True, wrapper=True, closed_params=True) -> str:
    out = ["<tool_call>"] if wrapper else []
    out.append(f"<function={name}>")
    for k, v in args.items():
        val = json.dumps(v) if isinstance(v, (dict, list, bool)) else str(v)
        out.append(f"<parameter={k}>\n{val}\n</parameter>" if closed_params else f"<parameter={k}>\n{val}")
    if close_function:
        out.append("</function>")
    if wrapper and close_call:
        out.append("</tool_call>")
    return "\n".join(out)


def render_call(name: str, args: dict, kind: str) -> tuple[str, list[str], list[str], str]:
    """Return (raw text of one call, top-level parser errors, call-level parser errors, format) for a failure kind (or 'ok')."""
    if kind == "unclosed_function":      # model stops before closing function and tool_call
        return xml_call(name, args, close_function=False, close_call=False), ["unclosed_tool_call"], ["unclosed_function"], "xml"
    if kind == "unclosed_tool_call":
        return xml_call(name, args, close_function=True, close_call=False), ["unclosed_tool_call"], [], "xml"
    if kind == "json_format":            # Hermes-style JSON inside <tool_call>: recovered, but flagged
        return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>", [], ["json_format"], "json"
    if kind == "missing_wrapper":
        return xml_call(name, args, wrapper=False), ["missing_tool_call_wrapper"], [], "xml"
    if kind == "bad_json":               # unrecoverable: no usable call
        return "<tool_call>\n" + json.dumps({"name": name, "arguments": args})[:-2] + "\n</tool_call>", [], ["bad_json"], "json"
    return xml_call(name, args), [], [], "xml"


def corrupt_args(rng: random.Random, args: dict) -> dict:
    if not args:
        return {"value": "unknown"}
    out = dict(args)
    k = rng.choice(sorted(args))
    v = args[k]
    if isinstance(v, bool):
        out[k] = not v
    elif isinstance(v, (int, float)):
        out[k] = v + 1 if isinstance(v, int) else round(v * 1.1, 2)
    else:
        s = str(v)
        out[k] = s.lower() if s != s.lower() else s.upper() if s != s.upper() else s + " "
    return out


# --------------------------------------------------------------------------- simulation

@dataclass
class Event:
    turn: int
    messages: list[dict]
    text: str
    parsed: dict
    diag: dict
    out_tokens: int
    ctx_target: int | None
    finish_reason: str = "stop"


@dataclass
class Episode:
    item: Item
    seed: int
    events: list[Event]
    success: bool
    strict_success: bool
    called_tool: bool
    wrong_tool: bool
    hallucinated_tool: bool
    arg_exact: bool
    malformed: bool
    malformed_kinds: list[str]
    loop: bool
    recovered: bool
    sim_calls: int | None


def tcid(rng: random.Random) -> str:
    return "call_" + "".join(rng.choice("0123456789abcdef") for _ in range(24))


def difficulty(item: Item) -> float:
    r = rng_for("difficulty", item.item_id)
    base = {"bfcl": 0.75, "tau2": 1.05, "statecarry": 0.8}[item.bench] * (0.7 + 0.7 * r.random())
    if item.bench == "statecarry":
        base *= {4096: 0.8, 8192: 1.0, 16384: 1.3, 32768: 1.7}[item.ctx_target or 4096]
    return base


def simulate_episode(cfg: Cfg, item: Item, seed: int) -> Episode:
    rng = rng_for("episode", cfg.config_id, item.item_id, seed)
    diff = difficulty(item)
    comp = COMPETENCE[cfg.model]
    p_base = (1 - comp) * diff * 0.85
    p_dmg = cfg.damage * (1.0 if item.bench != "statecarry" else 1.4)
    p_fail = min(0.9, p_base + p_dmg)
    system = [{"role": "system", "content": item.system}] if item.system else []
    messages: list[dict] = list(system)
    events: list[Event] = []
    called = wrong = halluc = False
    arg_exact_all = True
    malformed_kinds: set[str] = set()
    loop = recovered = False
    ok_all = True
    turn = 0
    expected_flat = item.expected_calls()
    exp_i = 0
    stopped = False

    def emit(text: str, parsed_calls: list[dict], errors: list[str], content: str | None = None) -> Event:
        nonlocal turn
        diag = {"errors": list(errors), "calls": [{"name": c["name"], "format": c["format"], "errors": list(c["errors"])} for c in parsed_calls],
                "strict_ok": not errors and all(not c["errors"] for c in parsed_calls)}
        parsed = {"content": (content if content is not None else ("" if parsed_calls else text)), "reasoning": None, "calls": parsed_calls, "errors": list(errors)}
        ev = Event(turn, [dict(m) for m in messages], text, parsed, diag, max(8, int(len(text) / 3.3)), item.ctx_target)
        events.append(ev)
        turn += 1
        return ev

    for ut_i, ut in enumerate(item.user_turns):
        messages.append({"role": "user", "content": ut["user"]})
        for step in ut["steps"]:
            if stopped:
                break
            # u is shared across configs for the same (item, seed, step) -> paired outcomes
            u = rng_for("u", item.item_id, seed, exp_i).random()
            jitter = rng.random() < 0.03
            fails = (u < p_fail) != jitter
            from_damage = fails and u >= p_base
            attempts = 0
            while True:
                attempts += 1
                raw_blocks: list[str] = []
                parsed_calls: list[dict] = []
                top_errs: list[str] = []
                step_ok = True
                kind = pick_kind(rng, cfg.runtime if from_damage else "neutral") if fails else "ok"
                if kind == "early_stop":
                    ev_text = "I'll summarise what I know instead of using the tools. " + ut["final"]
                    emit(ev_text, [], [])
                    messages.append({"role": "assistant", "content": ev_text})
                    ok_all = False
                    stopped = True
                    break
                prefix = rng.choice(["", "", "Let me do that.\n", "I'll call the tool now.\n"]) if rng.random() < 0.4 else ""
                for j, (name, args) in enumerate(step):
                    exp = {"name": name, "arguments": args}
                    use_name, use_args, k = name, args, "ok"
                    if fails and j == 0:
                        k = kind
                        if k == "wrong_arg":
                            use_args = corrupt_args(rng, args)
                        elif k == "type_error":
                            use_args = {kk: (str(vv) + " items" if isinstance(vv, int) and not isinstance(vv, bool) else vv) for kk, vv in args.items()}
                            if use_args == args:
                                use_args = corrupt_args(rng, args); k = "wrong_arg"
                        elif k == "wrong_tool":
                            alts = [t for t in item.tools if t != name]
                            use_name = rng.choice(alts)
                            use_args = {p: ("x" if sp.get("type") == "string" else 1) for p, sp in TOOLS[use_name]["function"]["parameters"]["properties"].items()
                                        if p in TOOLS[use_name]["function"]["parameters"]["required"]}
                        elif k == "hallucinated":
                            use_name = name + "_v2"
                    render_kind = k if k in SOFT_FORMAT + ("bad_json",) else "ok"
                    raw, te, ce, fmt = render_call(use_name, use_args, render_kind)
                    top_errs += [e for e in te if e not in top_errs]
                    if k == "type_error":
                        ce = ce + [f"type_error:{next(kk for kk in use_args if use_args[kk] != args[kk])}"]
                    if k == "hallucinated":
                        ce = ce + ["unknown_tool"]
                    raw_blocks.append(raw)
                    if render_kind == "bad_json":
                        parsed_calls.append({"name": "", "arguments": {}, "raw": raw, "format": "json", "errors": ["bad_json"]})
                    else:
                        parsed_calls.append({"name": use_name, "arguments": use_args, "raw": raw, "format": fmt, "errors": ce})
                    for code in ce:
                        stem = code.split(":")[0]
                        if stem != "unknown_tool":
                            malformed_kinds.add(stem)
                    for code in te:
                        malformed_kinds.add(code)
                text = prefix + "\n".join(raw_blocks)
                valid = [c for c in parsed_calls if c["name"]]
                ev = emit(text, parsed_calls, top_errs, content=prefix.strip())
                if not valid:
                    # bad_json: nothing usable, the harness treats the visible text as the final answer
                    messages.append({"role": "assistant", "content": text})
                    ok_all = False
                    stopped = True
                    break
                call_msgs = [{"id": tcid(rng), "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in valid]
                messages.append({"role": "assistant", "content": prefix.strip() or None, "tool_calls": call_msgs})
                called = True
                step_ok = True
                for c, cm, (name, args) in zip(valid, call_msgs, step):
                    exp = {"name": name, "arguments": args}
                    result, ok = env_result(item, c["name"], c["arguments"], exp)
                    messages.append({"role": "tool", "tool_call_id": cm["id"], "content": result})
                    if c["name"] not in TOOLS:
                        halluc = True
                    elif c["name"] != name:
                        wrong = True
                    if not ok or c["name"] != name:
                        step_ok = False
                    if canon(c["arguments"]) != canon(args):
                        arg_exact_all = False
                if step_ok:
                    if attempts > 1:
                        recovered = True
                    break
                # failed step: maybe retry
                if attempts >= 3:
                    loop = True
                    ok_all = False
                    break
                if rng.random() < (0.35 + 0.5 * comp):
                    fails = rng.random() < min(0.8, p_fail * 0.7 + cfg.damage)
                    from_damage = fails and rng.random() < p_dmg / max(p_fail, 1e-9)
                    continue
                ok_all = False
                break
            exp_i += 1
            if stopped:
                break
        if stopped and ok_all is False:
            pass
        if not stopped:
            final = ut["final"]
            if item.bench == "statecarry" and ut_i == len(item.user_turns) - 1:
                u = rng_for("u-final", item.item_id, seed).random()
                if (u < p_fail * 1.1) != (rng.random() < 0.03):
                    code = item.answer or ""
                    final = final.replace(code, code[:-1] + str((int(code[-1]) + 3) % 10))
                    ok_all = False
            emit(final, [], [])
            messages.append({"role": "assistant", "content": final})
        if stopped:
            break
    # abstention items: a weak model sometimes calls a tool anyway
    if not item.needs_tool and not stopped:
        u = rng_for("u-abst", item.item_id, seed).random()
        if (u < p_fail * 0.9) != (rng.random() < 0.03):
            # rewrite the single event as an unnecessary hallucinated/wrong tool call
            ev = events[-1]
            name = rng.choice(item.tools)
            args = {p: "x" for p, sp in TOOLS[name]["function"]["parameters"]["properties"].items() if sp.get("type") == "string"}
            raw = xml_call(name, args)
            ev.text = raw
            ev.parsed = {"content": "", "reasoning": None, "calls": [{"name": name, "arguments": args, "raw": raw, "format": "xml", "errors": []}], "errors": []}
            ev.diag = {"errors": [], "calls": [{"name": name, "format": "xml", "errors": []}], "strict_ok": True}
            called = True; wrong = True; ok_all = False
    strict_ok = all(e.diag["strict_ok"] for e in events)
    mal = bool(malformed_kinds)
    sim_calls = None
    if item.bench == "tau2":
        sim_calls = len(item.user_turns) + (1 if stopped else 0)
    return Episode(item, seed, events, ok_all, ok_all and strict_ok, called, wrong, halluc,
                   arg_exact_all and (called or not item.needs_tool), mal, sorted(malformed_kinds), loop, recovered, sim_calls)


# --------------------------------------------------------------------------- speeds & memory (toy)

def speeds(cfg: Cfg, rng: random.Random) -> tuple[float, float]:
    decode = TPS_K[cfg.model] * (4.5 / cfg.bpw_all) ** 0.9 * (1.08 if cfg.runtime == "mlx" else 1.0) * (0.95 + 0.1 * rng.random())
    prefill = {"qwen35-2b": 1900, "qwen35-4b": 980, "qwen35-9b": 430}[cfg.model] * (1.18 if cfg.runtime == "mlx" else 1.0) * (0.95 + 0.1 * rng.random())
    return round(decode, 2), round(prefill, 1)


def weights_gb(cfg: Cfg) -> float:
    return PARAMS[cfg.model] * cfg.bpw_all / 8 / 1e9


# --------------------------------------------------------------------------- writing

def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id_for(start: datetime, cfg: Cfg, seed: int, bench: str) -> str:
    return f"{start.strftime('%Y%m%dT%H%M%S')}-{cfg.config_id.replace('/', '_')}-s{seed}-{bench}"


def write_manifest(root: Path, cfg: Cfg, created: datetime) -> str:
    files = [{"path": f"~/llm-models/samebits/{cfg.runtime}/{cfg.model}/{cfg.quant}/model.{'gguf' if cfg.runtime == 'gguf' else 'safetensors'}",
              "bytes": int(PARAMS[cfg.model] * cfg.bpw_all / 8), "sha256": sha256_hex("fixture-file|" + cfg.config_id)}]
    man = {
        "schema": "artifact/1", "config_id": cfg.config_id, "tier": cfg.tier,
        "source": {"hf_repo": f"FIXTURE/{cfg.model}", "revision": sha256_hex("rev|" + cfg.model)[:40]},
        "command": f"FIXTURE: not a real command ({cfg.runtime} {cfg.quant})",
        "tools": {**PINNED, "converter_env": ".venv-convert"},
        "files": files,
        "calibration": ({"source": "FIXTURE/calibration", "n_samples": 512, "seed": 0, "sha256": sha256_hex("calib")} if cfg.calibrated else None),
        "n_params_total": int(PARAMS[cfg.model]),
        "bpw_all": cfg.bpw_all,
        "bpw_linear": round(cfg.bpw_all - 0.31, 2) if cfg.bpw_all < 12 else cfg.bpw_all,
        "canary": {"passed": True, "details": "FIXTURE"},
        "created_utc": iso(created),
    }
    d = root / "artifacts" / cfg.model
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{cfg.runtime}-{cfg.quant}.manifest.json"
    p.write_text(json.dumps(man, indent=2) + "\n")
    return sha256_hex(p.read_bytes())


@dataclass
class Plan:
    cfg: Cfg
    bench: str
    seed: int
    state: str = "done"   # done | running | aborted


def make_plan() -> list[Plan]:
    plans: list[Plan] = []
    # group A (H1 core): seed-major; the 4B gets 3 seeds, 2B and 9B have 2 so far (seed 2 is still pending)
    for seed in (0, 1, 2):
        for model in ("qwen35-4b", "qwen35-2b", "qwen35-9b"):
            if seed == 2 and model != "qwen35-4b":
                continue
            order = [c for c in CONFIGS if c.config_id in H1_CORE and c.model == model]
            order.sort(key=lambda c: (c.tier != "core", c.runtime))
            for c in order:
                for b in BENCHES:
                    plans.append(Plan(c, b, seed))
    # group B (H2): calibrated 4-bit pairs, seed 0 so far
    for cid in H2_CALIBRATED:
        for b in BENCHES:
            plans.append(Plan(CFG_BY_ID[cid], b, 0))
    return plans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fixture")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    root = Path(args.out)
    if root.exists():
        shutil.rmtree(root)
    (root / "runs").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "configs").mkdir()
    (root / "FIXTURE").write_text("SYNTHETIC FIXTURE DATA. Generated by site/scripts/fixture.py. None of it is a real result.\n")
    (root / "configs" / "api_budget.yaml").write_text(
        "# FIXTURE copy: same shape as configs/api_budget.yaml\nprovider: gemini\nmodel: FIXTURE-simulator\ntemperature: 0\n"
        "caps_usd:\n  dev_smoke: 0.25\n  pilot: 2.00\n  main: null\nledger: runs/api_ledger.jsonl\n")

    now = datetime.now(timezone.utc).replace(microsecond=0)
    manifest_sha: dict[str, str] = {}
    for c in CONFIGS:
        manifest_sha[c.config_id] = write_manifest(root, c, now - timedelta(days=3))

    plans = make_plan()
    # the last planned cell that has a run is the in-progress one; one earlier cell is aborted
    running_pick = next(p for p in plans if p.cfg.config_id == "qwen35-4b/mlx/dwq-4bit" and p.bench == "tau2" and p.seed == 0)
    aborted_pick = next(p for p in plans if p.cfg.config_id == "qwen35-9b/mlx/8bit" and p.bench == "tau2" and p.seed == 0)
    retry_pick = next(p for p in plans if p.cfg.config_id == "qwen35-4b/gguf/Q4_K_M" and p.bench == "statecarry" and p.seed == 1)
    running_pick.state = "running"
    aborted_pick.state = "aborted"
    # "now" falls inside the running cell; anything after it has not been run
    plans = plans[: plans.index(running_pick) + 1]

    # --- simulate every run first to know durations, then lay them out on a timeline ending at `now`
    sims: list[tuple[Plan, list[Episode], list[float]]] = []
    for p in plans:
        eps = [simulate_episode(p.cfg, it, p.seed) for it in ITEMS[p.bench]]
        if p.state == "running":
            eps = eps[:3]
        if p.state == "aborted":
            eps = eps[:4]
        dur = []
        for ep in eps:
            dec_tps, pre_tps = speeds(p.cfg, rng_for("spd", p.cfg.config_id, ep.item.item_id, ep.seed))
            d = 0.0
            for i, ev in enumerate(ep.events):
                pt = prompt_tokens(ep, i)
                d += ev_secs(pt, ev.out_tokens, pre_tps, dec_tps, p.bench)
            dur.append(d)
        sims.append((p, eps, dur))

    total = sum(sum(d) + 40 for _, _, d in sims)   # +40 s of server start/stop and canaries per run
    sessions_gap = 3 * 3600                          # one overnight-ish gap in the middle
    t0 = now - timedelta(seconds=total + sessions_gap + 25)   # running run's last event is 25 s ago
    items_rows: list[dict] = []
    ledger: list[dict] = []
    cursor = t0
    seen_sim_keys: set[tuple] = set()
    smoke_left = [6]   # the first real simulator calls are the dev smoke test (3 tasks at most)
    gap_after = len(sims) // 2

    for idx, (p, eps, dur) in enumerate(sims):
        cfg = p.cfg
        start = cursor + timedelta(seconds=20)   # server start, canary
        rid = run_id_for(start, cfg, p.seed, p.bench)
        rdir = root / "runs" / rid
        rdir.mkdir(parents=True)
        events_out: list[dict] = []
        results: list[dict] = []
        seq = 0
        prev = ZERO_HASH
        t = start.timestamp() + 2
        run_peak, first_row = 0.0, len(items_rows)
        for ep, d in zip(eps, dur):
            it = ep.item
            episode_id = f"{p.bench}:{it.item_id}:s{p.seed}"
            drng = rng_for("spd", cfg.config_id, it.item_id, ep.seed)
            dec_tps, pre_tps = speeds(cfg, drng)
            first_seq = seq
            peak = 0.0
            pt_max = 0
            for i, ev in enumerate(ep.events):
                pt = prompt_tokens(ep, i)
                pt_max = max(pt_max, pt)
                prompt_ms = pt / pre_tps * 1000
                decode_ms = ev.out_tokens / dec_tps * 1000
                wall_ms = prompt_ms + decode_ms + 25
                t += ev_secs(pt, ev.out_tokens, pre_tps, dec_tps, p.bench)
                mem = round(weights_gb(cfg) + 0.9 + pt * 2.4e-5 + drng.random() * 0.05, 3)
                peak = max(peak, mem)
                run_peak = max(run_peak, mem)
                oid = [hash_int(f"{ev.text}|{j}") % 240000 + 100 for j in range(ev.out_tokens)]
                trace = {
                    "ts": round(t, 3), "config": cfg.config_id, "request_index": seq + 1,
                    "request": {"messages": ev.messages, "tools": [TOOLS[n] for n in it.tools], "tool_choice": "auto",
                                "messages_json": json.dumps(ev.messages, ensure_ascii=False, separators=(",", ":")),
                                "tools_json": json.dumps([TOOLS[n] for n in it.tools], ensure_ascii=False, separators=(",", ":")),
                                "client_sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 2048,
                                                    "max_completion_tokens": None, "seed": None}},
                    "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 2048,
                                 "seed": abs(hash_int(f"{p.seed}|{it.item_id}|{i}")) % (2 ** 31), "n_logprobs": 0},
                    "prompt_sha256": sha256_hex(canon(ev.messages)), "prompt_tokens": pt, "prompt_ids": None,
                    "backend_prompt_tokens": pt, "prompt_n": pt if cfg.runtime == "gguf" else None,
                    "cache_n": 0 if cfg.runtime == "gguf" else None, "output_ids": oid, "stop_token": 248046, "finish_reason": ev.finish_reason,
                    "text": ev.text, "parsed": ev.parsed, "diagnostics": ev.diag, "logprobs": None,
                    "prompt_ms": round(prompt_ms, 2), "decode_ms": round(decode_ms, 2), "wall_ms": round(wall_ms, 2),
                    "peak_memory_gb": mem, "extra": {},
                    # contract §3 additions
                    "schema": "trace/2", "run_id": rid, "bench": p.bench, "item_id": it.item_id, "episode_id": episode_id,
                    "turn": i, "seq": seq, "prev_hash": prev,
                }
                trace["hash"] = sha256_hex(canon(trace))
                prev = trace["hash"]
                events_out.append(trace)
                seq += 1
            last_seq = seq - 1
            official, expected = score_blob(ep)
            row = {
                "episode_id": episode_id, "item_id": it.item_id, "category": it.category, "seed": p.seed,
                "official": official, "success": ep.success, "n_model_calls": len(ep.events),
            }
            if p.bench == "tau2":
                hits = 0
                cost = 0.0
                for k in range(ep.sim_calls or 0):
                    hit = (it.item_id, k, p.seed) in seen_sim_keys
                    seen_sim_keys.add((it.item_id, k, p.seed))
                    if not hit and smoke_left[0] > 0:
                        smoke_left[0] -= 1
                    c_usd = 0.0 if hit else round(0.016 + 0.008 * drng.random(), 5)
                    hits += int(hit)
                    cost += c_usd
                    ledger.append({"ts": iso(datetime.fromtimestamp(t - 1.5 + k * 0.2, timezone.utc)),
                                   "phase": "dev_smoke" if (not hit and smoke_left[0] > 0) else "pilot", "model": "FIXTURE-simulator",
                                   "input_tokens": int(900 + 600 * drng.random()), "output_tokens": int(40 + 80 * drng.random()),
                                   "cost_usd": c_usd, "cache_hit": hit, "run_id": rid, "episode_id": episode_id})
                row.update({"sim_calls": ep.sim_calls, "sim_cache_hits": hits, "sim_cost_usd": round(cost, 5)})
            row["expected"] = expected
            results.append(row)
            dec_mean = dec_tps
            items_rows.append({
                "run_id": rid, "config_id": cfg.config_id, "model": cfg.model, "size_b": cfg.size_b, "runtime": cfg.runtime,
                "quant": cfg.quant, "tier": cfg.tier, "bpw_all": cfg.bpw_all,
                "bench": p.bench, "category": it.category, "item_id": it.item_id, "seed": p.seed,
                "success": ep.success, "strict_success": ep.strict_success,
                "needs_tool": it.needs_tool, "called_tool": ep.called_tool, "wrong_tool": ep.wrong_tool,
                "hallucinated_tool": ep.hallucinated_tool, "arg_exact": ep.arg_exact,
                "malformed": ep.malformed, "malformed_kinds": ep.malformed_kinds,
                "n_turns": len(ep.events), "loop": ep.loop, "recovered": ep.recovered,
                "ctx_tokens_max": pt_max, "prefill_tps": pre_tps, "decode_tps": dec_mean,
                "peak_mem_gb": round(peak, 3), "proxy_peak_mem_gb": PROXY_GB if cfg.runtime == "gguf" and p.state != "running" else None,
                "sim_calls": ep.sim_calls, "sim_cost_usd": row.get("sim_cost_usd"),
                "trace_first_seq": first_seq, "trace_last_seq": last_seq,
            })
        end_ts = t
        running = p.state == "running"
        if not running:                              # the run's peak, on every episode of the run (CONTRACTS §7)
            for row in items_rows[first_row:]:
                row["peak_mem_gb"] = round(run_peak, 3)
        aborted = p.state == "aborted"
        retries: list[dict] = []
        if p is retry_pick:
            retries = [{"reason": "llama-server health check timeout (infrastructure)", "at": iso(datetime.fromtimestamp(start.timestamp() + 55, timezone.utc))}]
        if aborted:
            retries = [{"reason": "out of memory while loading (infrastructure)", "at": iso(start + timedelta(seconds=30))},
                       {"reason": "out of memory while loading (infrastructure)", "at": iso(start + timedelta(seconds=210))}]
        # trace file
        if not running:
            close = {"schema": "trace-close/1", "n_events": len(events_out), "last_hash": prev}
            events_out.append(close)
        lines = "\n".join(json.dumps(e, ensure_ascii=False) for e in events_out) + "\n"
        if running:
            (rdir / "trace.jsonl").write_text(lines)
        else:
            (rdir / "trace.jsonl.zst").write_bytes(zstandard.ZstdCompressor(level=6).compress(lines.encode()))
        (rdir / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n")
        canary_ok_start = {"passed": True, "hash": sha256_hex(f"canary|{idx // 6}|start")}
        canary_end = None if running else {"passed": not aborted, "hash": sha256_hex(f"canary|{idx // 6}|end{'-DRIFT' if aborted else ''}")}
        ilist = {"path": f"data/items/{p.bench}.json", "sha256": sha256_hex("items|" + "|".join(i.item_id for i in ITEMS[p.bench])), "n": len(ITEMS[p.bench])}
        run = {
            "schema": "run/1", "run_id": rid, "config_id": cfg.config_id, "bench": p.bench, "seed": p.seed,
            "artifact_manifest_sha256": manifest_sha[cfg.config_id],
            "item_list": ilist,
            "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 2048, "enable_thinking": False},
            "code": {"samebits_commit_or_tree_sha256": sha256_hex("FIXTURE tree"), "dirty_diff_sha256": None},
            "env": {"uv_lock_sha256": sha256_hex("FIXTURE lock"), "python": "3.12.0", **PINNED},
            "machine": {"chip": "FIXTURE (synthetic, not a real machine)", "ram_gb": 24, "macos": "FIXTURE", "on_ac_power": True, "low_power_mode": False},
            "simulator": ({"provider": "gemini", "model": "FIXTURE-simulator", "temperature": 0} if p.bench == "tau2" else None),
            "canary_start": canary_ok_start, "canary_end": canary_end,
            "started_utc": iso(start), "ended_utc": None if running else iso(datetime.fromtimestamp(end_ts, timezone.utc)),
            "trace_last_hash": None if running else prev,
            "retries": retries,
            # the run's peak footprints (decision 18); synthetic here, and absent while a run is still going
            **({} if running else {"memory": {
                "measure": "ri_lifetime_max_phys_footprint",
                "model_process": {"process": "llama-server" if cfg.runtime == "gguf" else "proxy", "peak_bytes": int(run_peak * 1e9)},
                "proxy": {"process": "proxy", "peak_bytes": int(PROXY_GB * 1e9)} if cfg.runtime == "gguf" else None}}),
        }
        (rdir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        cursor = datetime.fromtimestamp(end_ts, timezone.utc) + timedelta(seconds=20)
        if idx == gap_after:
            cursor += timedelta(seconds=sessions_gap)

    # --- ledger (Gemini). Sorted by time.
    ledger.sort(key=lambda r: r["ts"])
    (root / "runs" / "api_ledger.jsonl").write_text("\n".join(json.dumps(r) for r in ledger) + ("\n" if ledger else ""))
    write_items_parquet(root / "data" / "items.parquet", items_rows)
    n_runs = len(sims)
    print(f"fixture: {n_runs} runs, {len(items_rows)} episodes, {len(ledger)} ledger lines -> {root}")


def ev_secs(prompt_tokens_: int, out_tokens: int, pre_tps: float, dec_tps: float, bench: str) -> float:
    """Wall seconds of one model call plus the harness gap (simulator latency for tau2)."""
    return prompt_tokens_ / pre_tps + out_tokens / dec_tps + 0.025 + (2.5 if bench == "tau2" else 0.4)


def hash_int(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:12], 16)


def prompt_tokens(ep: Episode, i: int) -> int:
    ev = ep.events[i]
    base = int(len(json.dumps(ev.messages)) / 3.6) + int(len(json.dumps([TOOLS[n] for n in ep.item.tools])) / 3.6) + 40
    if ep.item.ctx_target:   # StateCarry: the tool results are padded in the real bench; nominal context grows to the target
        frac = (i + 1) / max(1, len(ep.events))
        return max(base, int(ep.item.ctx_target * (0.15 + 0.85 * frac)))
    return base


def score_blob(ep: Episode) -> tuple[dict, dict]:
    it = ep.item
    if it.bench == "bfcl":
        official = {"valid": ep.success, "error_type": None if ep.success else "fixture:wrong_call_sequence"}
    elif it.bench == "tau2":
        official = {"reward": 1.0 if ep.success else 0.0, "reward_info": {"action_match": ep.success, "fixture": True}}
    else:
        official = {"correct": ep.success}
    expected = {"calls": it.expected_calls(), "answer": it.answer}
    return official, expected


SCHEMA = pa.schema([
    ("run_id", pa.string()), ("config_id", pa.string()), ("model", pa.string()), ("size_b", pa.float64()), ("runtime", pa.string()),
    ("quant", pa.string()), ("tier", pa.string()), ("bpw_all", pa.float64()),
    ("bench", pa.string()), ("category", pa.string()), ("item_id", pa.string()), ("seed", pa.int32()),
    ("success", pa.bool_()), ("strict_success", pa.bool_()),
    ("needs_tool", pa.bool_()), ("called_tool", pa.bool_()), ("wrong_tool", pa.bool_()), ("hallucinated_tool", pa.bool_()), ("arg_exact", pa.bool_()),
    ("malformed", pa.bool_()), ("malformed_kinds", pa.list_(pa.string())),
    ("n_turns", pa.int32()), ("loop", pa.bool_()), ("recovered", pa.bool_()),
    ("ctx_tokens_max", pa.int32()),
    ("prefill_tps", pa.float64()), ("decode_tps", pa.float64()), ("peak_mem_gb", pa.float64()), ("proxy_peak_mem_gb", pa.float64()),
    ("sim_calls", pa.int32()), ("sim_cost_usd", pa.float64()),
    ("trace_first_seq", pa.int64()), ("trace_last_seq", pa.int64()),
])


def write_items_parquet(path: Path, rows: list[dict]) -> None:
    cols = {f.name: [r.get(f.name) for r in rows] for f in SCHEMA}
    pq.write_table(pa.table(cols, schema=SCHEMA), path, compression="zstd")


if __name__ == "__main__":
    sys.exit(main())
