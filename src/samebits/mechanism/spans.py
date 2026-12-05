"""One kind per character of a generation: where the shared parser (``samebits.toolparse``) finds the tool-call
opener, the tool name and the argument values, what is call markup, and what is prose.

The block and parameter rules are the parser's own (its regexes are imported, its scan is mirrored), so a span
exists exactly where the parser reads something. :func:`check_against_parser` proves that on any text.

Kinds:

* ``opener``    ``<tool_call>`` (or, when the wrapper is missing, ``<function=``): the decision to call
* ``name``      the tool name
* ``value``     the text of one argument value, without the template's two newlines around it
* ``scaffold``  all other call markup: ``<function=``, ``<parameter=KEY>``, closing tags, JSON braces, quotes, keys
* ``prose``     visible text outside tool calls
* ``reasoning`` a ``<think>`` block (thinking is off in the primary analysis, so this is unexpected)
"""
from __future__ import annotations

import json
from typing import Any, Iterator

from samebits import toolparse

OPENER, NAME, VALUE, SCAFFOLD, PROSE, REASONING = "opener", "name", "value", "scaffold", "prose", "reasoning"
_FUNC_TAG = "<function="


def _paint(kinds: list[str], start: int, end: int, kind: str) -> None:
    for i in range(max(start, 0), min(end, len(kinds))):
        kinds[i] = kind


# ---------------------------------------------------------------------------- JSON calls
def _ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\r\n":
        i += 1
    return i


def _entries(s: str, i: int) -> Iterator[tuple[str, int, int, Any]]:
    """(key, value start, value end, value) of the JSON object that opens at ``s[i]``. The text is valid JSON."""
    decoder = json.JSONDecoder()
    i = _ws(s, i + 1)
    while s[i] != "}":
        key, i = decoder.raw_decode(s, i)               # the key is a JSON string
        i = _ws(s, _ws(s, i) + 1)                       # past the colon
        value, end = decoder.raw_decode(s, i)
        yield key, i, end, value
        i = _ws(s, end)
        if s[i] == ",":
            i = _ws(s, i + 1)


def _json_block(kinds: list[str], s: str, off: int) -> None:
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return                                          # bad_json: the parser reads no name and no value
    if not isinstance(obj, dict):
        return
    args_key = "arguments" if "arguments" in obj else "parameters"
    for key, a, b, value in _entries(s, 0):
        if key == "name" and isinstance(value, str):
            _paint(kinds, off + a + 1, off + b - 1, NAME)
        elif key == args_key and isinstance(value, dict):
            for _, va, vb, v in _entries(s, a):
                quoted = isinstance(v, str)
                _paint(kinds, off + va + quoted, off + vb - quoted, VALUE)
        elif key == args_key and isinstance(value, str):  # double-encoded arguments: one string value
            _paint(kinds, off + a + 1, off + b - 1, VALUE)


# ---------------------------------------------------------------------------- XML calls
def _value_bounds(match: Any) -> tuple[int, int]:
    """The parameter value without the one newline the template writes after the open tag and before the close tag."""
    a, b = match.span(2)
    value = match.group(2)
    if value.startswith("\n"):
        a, value = a + 1, value[1:]
    if value.endswith("\n"):
        b -= 1
    return a, b


def _block(kinds: list[str], raw: str, off: int) -> None:
    """One tool-call block's inner text, starting at character ``off``: everything is scaffold but names and values."""
    _paint(kinds, off, off + len(raw), SCAFFOLD)
    s = raw.strip()
    off += len(raw) - len(raw.lstrip())
    if s.startswith("{"):
        _json_block(kinds, s, off)
        return
    m = toolparse._FUNC_RE.search(s)
    if not m:
        return
    name = m.group(1)
    start = off + m.start(1) + (len(name) - len(name.lstrip()))
    _paint(kinds, start, start + len(name.strip()), NAME)
    body_off = off + m.start(2)
    for pm in toolparse._PARAM_RE.finditer(m.group(2)):
        a, b = _value_bounds(pm)
        _paint(kinds, body_off + a, body_off + b, VALUE)


# ---------------------------------------------------------------------------- the whole generation
def char_kinds(text: str, *, thinking: bool = False) -> list[str]:
    """``len(text)`` kinds. ``text`` is a generation with the stop token removed (the trace's ``text``)."""
    kinds = [PROSE] * len(text)
    base = 0
    content = text
    if toolparse.THINK_CLOSE in text:
        cut = text.index(toolparse.THINK_CLOSE) + len(toolparse.THINK_CLOSE)
        after = text[cut:]
        content = after.lstrip("\n")
        base = cut + (len(after) - len(content))
        _paint(kinds, 0, cut, REASONING)
        _paint(kinds, cut, base, SCAFFOLD)
    elif thinking:
        _paint(kinds, 0, len(text), REASONING)
        return kinds

    open_, close = toolparse.TOOL_OPEN, toolparse.TOOL_CLOSE
    first = content.find(open_)
    if first == -1:
        fpos = content.find(_FUNC_TAG)
        if fpos != -1:                                   # missing wrapper: the parser recovers the function block
            _block(kinds, content[fpos:], base + fpos)
            _paint(kinds, base + fpos, base + fpos + len(_FUNC_TAG), OPENER)
        return kinds
    pos = first
    while True:
        start = content.find(open_, pos)
        if start == -1:
            return kinds                                 # text after the last call stays prose
        _paint(kinds, base + start, base + start + len(open_), OPENER)
        end = content.find(close, start)
        if end == -1:
            _block(kinds, content[start + len(open_):], base + start + len(open_))
            return kinds
        _block(kinds, content[start + len(open_):end], base + start + len(open_))
        _paint(kinds, base + end, base + end + len(close), SCAFFOLD)
        pos = end + len(close)


def runs(kinds: list[str], kind: str) -> list[tuple[int, int]]:
    """Maximal [start, end) runs of ``kind``."""
    out: list[tuple[int, int]] = []
    for i, k in enumerate(kinds):
        if k != kind:
            continue
        if out and out[-1][1] == i:
            out[-1] = (out[-1][0], i + 1)
        else:
            out.append((i, i + 1))
    return out


def check_against_parser(text: str, *, thinking: bool = False) -> list[str]:
    """Disagreements between the spans and what ``toolparse.parse`` reads (names and raw XML values). [] = agree."""
    kinds = char_kinds(text, thinking=thinking)
    parsed = toolparse.parse(text, None, thinking=thinking)      # no schema: values stay the raw strings
    names = [text[a:b] for a, b in runs(kinds, NAME)]
    values = [text[a:b] for a, b in runs(kinds, VALUE)]
    want_names = [c.name for c in parsed.calls if c.name]
    problems: list[str] = []
    if names != want_names:
        problems.append(f"names {names!r} != parser {want_names!r}")
    if all(c.format == "xml" and not any(e.startswith("duplicate") for e in c.errors) for c in parsed.calls):
        want_values = [v for c in parsed.calls for v in c.arguments.values() if v]
        if values != want_values:
            problems.append(f"values {values!r} != parser {want_values!r}")
    return problems
