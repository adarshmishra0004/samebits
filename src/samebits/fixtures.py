"""Fixed prompts for the runtime-parity check. They cover the decision types the
study measures: call vs. don't call, which tool, typed arguments, parallel calls,
multi-turn with tool results, and a longer context."""
from __future__ import annotations

from typing import Any

TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name, e.g. 'Pune'"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "search_flights", "description": "Search one-way flights.",
        "parameters": {"type": "object", "properties": {
            "origin": {"type": "string", "description": "IATA code"},
            "destination": {"type": "string", "description": "IATA code"},
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "max_stops": {"type": "integer", "minimum": 0},
            "max_price_usd": {"type": "number"}},
            "required": ["origin", "destination", "date"]}}},
    {"type": "function", "function": {
        "name": "create_event", "description": "Create a calendar event.",
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string"},
            "start": {"type": "string", "description": "ISO 8601 datetime"},
            "duration_minutes": {"type": "integer"},
            "attendees": {"type": "array", "items": {"type": "string"}},
            "reminder": {"type": "object", "properties": {"minutes_before": {"type": "integer"}}},
            "private": {"type": "boolean"}},
            "required": ["title", "start"]}}},
    {"type": "function", "function": {
        "name": "run_sql", "description": "Run a read-only SQL query on the sales database.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]

SYSTEM = "You are a precise assistant. Use a tool when it is needed; otherwise answer directly."

_FILLER = (
    "Order log entry {i}: customer C{c:04d} bought {q} units of SKU-{s:05d} for ${p}.{cents:02d}; "
    "shipping status: {st}.\n"
)


def _long_context(n: int = 60) -> str:
    sts = ["delivered", "in transit", "returned", "processing"]
    return "".join(
        _FILLER.format(i=i, c=(i * 37) % 9973, q=1 + i % 7, s=(i * 811) % 99991, p=10 + (i * 13) % 490,
                       cents=(i * 29) % 100, st=sts[i % 4])
        for i in range(n)
    )


def _tc(name: str, args: dict[str, Any], cid: str) -> dict[str, Any]:
    import json

    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def parity_fixtures() -> list[dict[str, Any]]:
    f: list[dict[str, Any]] = []

    def add(fid: str, cat: str, messages: list[dict], tools: list[dict] | None = TOOLS) -> None:
        f.append({"id": fid, "category": cat, "messages": [{"role": "system", "content": SYSTEM}, *messages], "tools": tools})

    # should call
    add("call_weather", "should_call", [{"role": "user", "content": "What's the weather in Pune right now, in celsius?"}])
    add("call_flights_typed", "should_call", [{"role": "user", "content": "Find flights from BOM to SFO on 2027-01-15 with at most 1 stop under 900 dollars."}])
    add("call_event_nested", "should_call", [{"role": "user", "content": "Book 'Design review' on 2027-01-20T15:00:00+05:30 for 45 minutes with asha@example.com and ravi@example.com, remind me 10 minutes before, keep it private."}])
    add("call_sql", "should_call", [{"role": "user", "content": "How many orders were returned last month? Query the sales DB."}])
    add("call_parallel", "should_call", [{"role": "user", "content": "Get the weather in Delhi and in Mumbai."}])
    # should NOT call (tools available but irrelevant)
    add("nocall_math", "should_not_call", [{"role": "user", "content": "What is 17 * 23?"}])
    add("nocall_chitchat", "should_not_call", [{"role": "user", "content": "Write one sentence about why the sky is blue."}])
    add("nocall_capability", "should_not_call", [{"role": "user", "content": "Can you order me a pizza?"}])
    # missing info: should ask, not invent
    add("ask_missing_date", "should_clarify", [{"role": "user", "content": "Find me a flight from BLR to DEL."}])
    # multi-turn with tool results
    add("mt_after_result", "multi_turn", [
        {"role": "user", "content": "What's the weather in Pune?"},
        {"role": "assistant", "content": "", "tool_calls": [_tc("get_weather", {"city": "Pune"}, "c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"temp_c": 31, "condition": "sunny", "humidity": 40}'},
    ])
    add("mt_chain", "multi_turn", [
        {"role": "user", "content": "Find the cheapest BOM->DXB flight on 2027-02-01 and add it to my calendar."},
        {"role": "assistant", "content": "", "tool_calls": [_tc("search_flights", {"origin": "BOM", "destination": "DXB", "date": "2027-02-01"}, "c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": '[{"flight":"EK501","depart":"2027-02-01T04:30:00+05:30","price_usd":212},{"flight":"AI983","depart":"2027-02-01T09:10:00+05:30","price_usd":189}]'},
    ])
    add("mt_tool_error", "multi_turn", [
        {"role": "user", "content": "Weather in Bengaluru please."},
        {"role": "assistant", "content": "", "tool_calls": [_tc("get_weather", {"city": "Bengaluru"}, "c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"error": "unknown city \'Bengaluru\'. Did you mean \'Bangalore\'?"}'},
    ])
    # long context: the answer depends on a value buried in a tool result
    log = _long_context(80)
    add("long_lookup", "long_context", [
        {"role": "user", "content": "Load the order log."},
        {"role": "assistant", "content": "", "tool_calls": [_tc("run_sql", {"query": "SELECT * FROM order_log"}, "c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": log},
        {"role": "user", "content": "Which customer placed order log entry 42, and what was its shipping status? Answer in one line."},
    ])
    # no tools at all (pure chat path)
    add("plain_no_tools", "no_tools", [{"role": "user", "content": "Give me three short tips for writing clear commit messages."}], tools=None)
    add("plain_code", "no_tools", [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively."}], tools=None)
    return f


# Text that stresses tokenizers (unicode, code, whitespace runs, special-looking strings).
TOKENIZER_STRESS = [
    "नमस्ते दुनिया — Hello, 世界! 🚀🔥 café naïve",
    "def f(x):\n\tif x  >  0:\n\t\treturn x**2   # square\n\n\n    return None",
    "   leading and trailing spaces   \n\n\n",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nPune\n</parameter>\n</function>\n</tool_call>",
    "<think>\nhmm\n</think>\n\nanswer",
    '{"a": [1, 2.5e-3, true, null], "b": "\\u00e9\\n"}',
    "x" * 300 + " 1234567890 " + "ab" * 150,
]
