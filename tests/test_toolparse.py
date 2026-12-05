from samebits.fixtures import TOOLS
from samebits.toolparse import coerce_value, parse


def xml_call(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def test_typed_arguments_follow_schema():
    text = xml_call(
        "create_event", title="Design review", start="2027-01-20T15:00:00+05:30", duration_minutes="45",
        attendees='["a@x.com", "b@x.com"]', reminder='{"minutes_before": 10}', private="true",
    )
    out = parse(text, TOOLS)
    assert out.strict_ok, out.to_diag()
    [c] = out.calls
    assert c.name == "create_event"
    assert c.arguments == {
        "title": "Design review", "start": "2027-01-20T15:00:00+05:30", "duration_minutes": 45,
        "attendees": ["a@x.com", "b@x.com"], "reminder": {"minutes_before": 10}, "private": True,
    }


def test_number_and_integer_coercion():
    assert coerce_value("3", {"type": "number"}) == (3, True)
    assert coerce_value("2.5", {"type": "number"}) == (2.5, True)
    assert coerce_value("1e3", {"type": "number"}) == (1000.0, True)
    assert coerce_value("4.0", {"type": "integer"}) == (4, True)
    assert coerce_value("two", {"type": "integer"}) == ("two", False)
    assert coerce_value("null", {"type": ["string", "null"]}) == (None, True)
    assert coerce_value("[1, 2]", {"type": ["array", "string"]}) == ([1, 2], True)
    assert coerce_value("hello", {"type": ["integer", "string"]}) == ("hello", True)


def test_multiline_string_value_is_preserved():
    out = parse(xml_call("run_sql", query="SELECT *\nFROM orders\nWHERE status = 'returned'"), TOOLS)
    assert out.calls[0].arguments["query"] == "SELECT *\nFROM orders\nWHERE status = 'returned'"
    assert out.strict_ok


def test_parallel_calls_and_leading_content():
    text = "Checking both cities.\n\n" + xml_call("get_weather", city="Delhi") + "\n" + xml_call("get_weather", city="Mumbai")
    out = parse(text, TOOLS)
    assert out.content == "Checking both cities."
    assert [c.arguments["city"] for c in out.calls] == ["Delhi", "Mumbai"]
    assert out.strict_ok


def test_plain_answer_has_no_calls():
    out = parse("17 * 23 = 391.", TOOLS)
    assert out.calls == [] and out.content == "17 * 23 = 391." and out.strict_ok


def test_text_after_call_is_flagged():
    out = parse(xml_call("get_weather", city="Pune") + "\nHope that helps!", TOOLS)
    assert "text_after_tool_call" in out.errors
    assert out.calls[0].name == "get_weather"


def test_schema_violations_are_recorded_not_dropped():
    out = parse(xml_call("search_flights", origin="BOM", date="2027-01-15", max_stops="one", extra="x"), TOOLS)
    errs = out.calls[0].errors
    assert "missing_required:destination" in errs
    assert "type_error:max_stops" in errs
    assert "unknown_parameter:extra" in errs
    assert out.calls[0].arguments["max_stops"] == "one"  # kept raw
    assert not out.strict_ok


def test_hallucinated_tool_and_enum_violation():
    out = parse(xml_call("book_hotel", city="Goa") + xml_call("get_weather", city="Goa", unit="kelvin"), TOOLS)
    assert "unknown_tool" in out.calls[0].errors
    assert "enum_violation:unit" in out.calls[1].errors
    assert len(out.valid_calls) == 2


def test_unclosed_blocks_are_recovered():
    out = parse("<tool_call>\n<function=get_weather>\n<parameter=city>\nPune\n<parameter=unit>\ncelsius\n", TOOLS)
    assert "unclosed_tool_call" in out.errors
    c = out.calls[0]
    assert c.arguments == {"city": "Pune", "unit": "celsius"}
    assert "unclosed_function" in c.errors and "unclosed_parameter:city" in c.errors


def test_json_format_drift_is_accepted_but_flagged():
    out = parse('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Pune", "unit": "celsius"}}\n</tool_call>', TOOLS)
    c = out.calls[0]
    assert c.format == "json" and "json_format" in c.errors
    assert c.arguments == {"city": "Pune", "unit": "celsius"}


def test_bad_json_yields_no_valid_call():
    out = parse('<tool_call>\n{"name": "get_weather", "arguments": {city: Pune}\n</tool_call>', TOOLS)
    assert out.valid_calls == [] and "bad_json" in out.calls[0].errors


def test_missing_wrapper_is_recovered_and_flagged():
    out = parse("<function=get_weather>\n<parameter=city>\nPune\n</parameter>\n</function>", TOOLS)
    assert "missing_tool_call_wrapper" in out.errors
    assert out.calls[0].arguments == {"city": "Pune"}


def test_thinking_split():
    out = parse("The user wants weather.\n</think>\n\n" + xml_call("get_weather", city="Pune"), TOOLS, thinking=True)
    assert out.reasoning == "The user wants weather."
    assert out.calls[0].name == "get_weather" and out.strict_ok

    unclosed = parse("still thinking about it", TOOLS, thinking=True)
    assert unclosed.reasoning == "still thinking about it" and "unclosed_think" in unclosed.errors

    stray = parse("<think>\nhmm\n</think>\n\nhello", TOOLS, thinking=False)
    assert stray.content == "hello" and "unexpected_think" in stray.errors


def test_call_without_tools_is_flagged():
    out = parse(xml_call("get_weather", city="Pune"), None)
    assert "tool_call_without_tools" in out.errors
    assert out.calls[0].errors == []  # no schema to validate against
