"""Shared tool-call parser.

Every backend's tokens are decoded by the same HF tokenizer and parsed here, so a
difference in parsed tool calls between two configs can only come from the tokens
the model produced, never from a runtime's own parser.

Primary format (Qwen3.5 / qwen3_coder style):

    <tool_call>
    <function=NAME>
    <parameter=P>
    VALUE
    </parameter>
    </function>
    </tool_call>

Parameter values are plain strings in the markup; they are converted to JSON types
using the tool's JSON schema. Hermes-style JSON inside <tool_call> is accepted too,
but flagged ("json_format"), because a quant drifting to a different format is a
finding in itself.

Parsing is lenient (recover what can be recovered) and every deviation is recorded
as a diagnostic code, so both "lenient" and "strict" success can be scored later.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

_FUNC_RE = re.compile(r"<function=([^>\n]*)>(.*?)(</function>|\Z)", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]*)>(.*?)(</parameter>|(?=<parameter=)|(?=</function>)|\Z)", re.S)
_INT_RE = re.compile(r"[+-]?\d+")


@dataclass
class ParsedCall:
    name: str
    arguments: dict[str, Any]
    raw: str
    format: str  # "xml" | "json"
    errors: list[str] = field(default_factory=list)


@dataclass
class ParsedOutput:
    content: str
    reasoning: str | None
    calls: list[ParsedCall]
    errors: list[str]

    @property
    def valid_calls(self) -> list[ParsedCall]:
        """Calls that carry a tool name (may still have argument-level errors)."""
        return [c for c in self.calls if c.name]

    @property
    def strict_ok(self) -> bool:
        """True when nothing at all deviated from the expected format/schema."""
        return not self.errors and all(not c.errors for c in self.calls)

    def to_diag(self) -> dict[str, Any]:
        return {
            "errors": list(self.errors),
            "calls": [{"name": c.name, "format": c.format, "errors": list(c.errors)} for c in self.calls],
            "strict_ok": self.strict_ok,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def tool_index(tools: list[dict] | None) -> dict[str, dict]:
    """Map tool name -> JSON schema of its parameters, from OpenAI-style tools."""
    idx: dict[str, dict] = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else None
        if fn and fn.get("name"):
            idx[fn["name"]] = fn.get("parameters") or {"type": "object", "properties": {}}
    return idx


def _schema_types(schema: dict) -> list[str]:
    t = schema.get("type")
    if isinstance(t, list):
        types = [x for x in t if isinstance(x, str)]
    elif isinstance(t, str):
        types = [t]
    else:
        types = []
        for key in ("anyOf", "oneOf"):
            for sub in schema.get(key, []) or []:
                st = sub.get("type")
                if isinstance(st, str):
                    types.append(st)
        if not types and schema.get("enum") and all(isinstance(v, str) for v in schema["enum"]):
            types = ["string"]
    # "string" always succeeds, so try it last in a union
    return sorted(dict.fromkeys(types), key=lambda x: x == "string")


def coerce_value(value: str, schema: dict | None) -> tuple[Any, bool]:
    """Convert a raw parameter string to the schema's JSON type. Returns (value, ok)."""
    if schema is None:
        return value, True
    types = _schema_types(schema)
    stripped = value.strip()
    if stripped.lower() == "null" and (not types or "null" in types):
        return None, True
    if not types:
        # untyped parameter: accept JSON if it parses as a container, else keep the string
        if stripped[:1] in "[{":
            try:
                return json.loads(stripped), True
            except json.JSONDecodeError:
                pass
        return value, True
    for ty in types:
        try:
            if ty == "string":
                return value, True
            if ty == "integer":
                if _INT_RE.fullmatch(stripped):
                    return int(stripped), True
                f = float(stripped)
                if f.is_integer():
                    return int(f), True
                raise ValueError
            if ty == "number":
                return (int(stripped) if _INT_RE.fullmatch(stripped) else float(stripped)), True
            if ty == "boolean":
                if stripped.lower() in ("true", "false"):
                    return stripped.lower() == "true", True
                raise ValueError
            if ty in ("object", "array"):
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    obj = ast.literal_eval(stripped)
                if ty == "object" and not isinstance(obj, dict):
                    raise ValueError
                if ty == "array" and not isinstance(obj, list):
                    raise ValueError
                return obj, True
            if ty == "null" and stripped.lower() == "null":
                return None, True
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
    return value, False


def _validate(call: ParsedCall, tools: dict[str, dict], typed: bool) -> None:
    """Schema checks. typed=False means values are raw strings that still need coercion."""
    if not tools:
        return
    schema = tools.get(call.name)
    if schema is None:
        call.errors.append("unknown_tool")
        return
    props: dict = schema.get("properties") or {}
    for pname in list(call.arguments):
        if pname not in props:
            call.errors.append(f"unknown_parameter:{pname}")
            continue
        pschema = props[pname]
        if not typed:
            val, ok = coerce_value(call.arguments[pname], pschema)
            call.arguments[pname] = val
            if not ok:
                call.errors.append(f"type_error:{pname}")
        if "enum" in pschema and call.arguments[pname] not in pschema["enum"]:
            call.errors.append(f"enum_violation:{pname}")
    for req in schema.get("required") or []:
        if req not in call.arguments:
            call.errors.append(f"missing_required:{req}")


def _parse_block(raw: str, tools: dict[str, dict]) -> ParsedCall:
    s = raw.strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return ParsedCall("", {}, raw, "json", ["bad_json"])
        if not isinstance(obj, dict):
            return ParsedCall("", {}, raw, "json", ["bad_json"])
        args = obj.get("arguments", obj.get("parameters", {}))
        errors = ["json_format"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                errors.append("bad_json")
                args = {}
        if not isinstance(args, dict):
            errors.append("bad_json")
            args = {}
        call = ParsedCall(str(obj.get("name") or ""), args, raw, "json", errors)
        if not call.name:
            call.errors.append("empty_tool_call")
            return call
        _validate(call, tools, typed=True)
        return call

    m = _FUNC_RE.search(s)
    if not m:
        return ParsedCall("", {}, raw, "xml", ["empty_tool_call"])
    name = m.group(1).strip()
    body = m.group(2)
    errors: list[str] = [] if m.group(3) == "</function>" else ["unclosed_function"]
    args: dict[str, Any] = {}
    for pm in _PARAM_RE.finditer(body):
        pname = pm.group(1).strip()
        val = pm.group(2)
        if pm.group(3) != "</parameter>":
            errors.append(f"unclosed_parameter:{pname}")
        # the template writes exactly one newline after the open tag and before the close tag
        if val.startswith("\n"):
            val = val[1:]
        if val.endswith("\n"):
            val = val[:-1]
        if pname in args:
            errors.append(f"duplicate_parameter:{pname}")
        args[pname] = val
    call = ParsedCall(name, args, raw, "xml", errors)
    if not name:
        call.errors.append("empty_tool_call")
        return call
    _validate(call, tools, typed=False)
    return call


def split_reasoning(text: str, thinking: bool) -> tuple[str | None, str, list[str]]:
    """Separate <think> reasoning from the visible answer.

    In thinking mode the prompt already ends with "<think>\\n", so the generation is
    "reasoning </think> answer". In non-thinking mode the prompt ends with an empty
    think block, so any </think> in the output is unexpected.
    """
    errors: list[str] = []
    if THINK_CLOSE in text:
        before, after = text.split(THINK_CLOSE, 1)
        if before.lstrip().startswith(THINK_OPEN):
            before = before.lstrip()[len(THINK_OPEN):]
        if not thinking:
            errors.append("unexpected_think")
        return before.strip(), after.lstrip("\n"), errors
    if thinking:
        errors.append("unclosed_think")
        return text.strip(), "", errors
    if THINK_OPEN in text:
        errors.append("unexpected_think")
    return None, text, errors


def parse(text: str, tools: list[dict] | None = None, *, thinking: bool = False) -> ParsedOutput:
    """Parse one assistant generation (stop token already removed)."""
    tidx = tool_index(tools)
    reasoning, content, errors = split_reasoning(text, thinking)

    first = content.find(TOOL_OPEN)
    raw_blocks: list[str] = []
    if first == -1:
        fpos = content.find("<function=")
        if fpos == -1:
            return ParsedOutput(content.strip(), reasoning, [], errors)
        # a function block without the <tool_call> wrapper: recover it, but flag it
        errors.append("missing_tool_call_wrapper")
        prefix = content[:fpos]
        raw_blocks.append(content[fpos:])
    else:
        prefix = content[:first]
        pos = first
        while True:
            start = content.find(TOOL_OPEN, pos)
            if start == -1:
                if content[pos:].strip():
                    errors.append("text_after_tool_call")
                break
            if raw_blocks and content[pos:start].strip():
                errors.append("text_between_tool_calls")
            end = content.find(TOOL_CLOSE, start)
            if end == -1:
                raw_blocks.append(content[start + len(TOOL_OPEN):])
                errors.append("unclosed_tool_call")
                break
            raw_blocks.append(content[start + len(TOOL_OPEN):end])
            pos = end + len(TOOL_CLOSE)

    calls = [_parse_block(b, tidx) for b in raw_blocks]
    if not tidx and calls:
        errors.append("tool_call_without_tools")
    return ParsedOutput(prefix.strip(), reasoning, calls, errors)
