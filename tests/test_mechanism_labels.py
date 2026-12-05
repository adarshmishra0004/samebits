"""Token classes of the mechanism test: hand-built tokens, then (if the tokenizer is on disk) the Week-1 parity
generations. No model is loaded."""
import json
import os
from pathlib import Path

import pytest

from samebits.mechanism import labels, spans


class Pieces:
    """A tokenizer whose vocabulary is the list of byte strings of the test."""

    def __init__(self, pieces):
        self.vocab = [p.encode("utf-8") if isinstance(p, str) else p for p in pieces]

    def decode(self, ids, skip_special_tokens=False):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


def classes_of(pieces, stop=True):
    tok = Pieces(list(pieces) + ["<|im_end|>"])
    lab = labels.label(tok, range(len(pieces)), len(pieces) if stop else None)
    assert spans.check_against_parser(lab.text) == []
    return list(lab.classes)


def test_every_token_of_a_call_after_prose_gets_its_class():
    pieces = [("I'll", "reply_start"), (" check", "prose"), (".", "prose"), ("\n\n", "other"),
              ("<tool_call>", "opener"), ("\n", "scaffold"), ("<function", "scaffold"), ("=get", "name"),
              ("_weather", "name"), (">\n", "scaffold"), ("<parameter", "scaffold"), ("=city", "scaffold"),
              (">\n", "scaffold"), ("New", "value"), (" Delhi", "value"), ("\n", "scaffold"),
              ("</parameter>\n", "scaffold"), ("<parameter=unit>\n", "scaffold"), ("celsius", "value"),
              ("\n</parameter>\n", "scaffold"), ("</function>\n", "scaffold"), ("</tool_call>", "scaffold")]
    assert classes_of([p for p, _ in pieces]) == [c for _, c in pieces] + ["stop"]


def test_a_reply_that_starts_with_the_call_and_text_after_it():
    pieces = ["<tool_call>", "\n<function=", "f", ">\n<parameter=a>\n", "line one", "\n", "line two",
              "\n</parameter>\n</function>\n", "</tool_call>", "\n", "Done", "."]
    assert classes_of(pieces, stop=False) == ["opener", "scaffold", "name", "scaffold", "value", "value", "value",
                                              "scaffold", "scaffold", "other", "prose", "prose"]


def test_a_character_split_over_tokens_shares_one_class():
    e = "é".encode()
    rocket = "\U0001F680".encode()
    pieces = ["Caf", e[:1], e[1:], " ", rocket[:2], rocket[2:3], rocket[3:], "<tool_call>", "\n<function=f>\n<parameter=a>\n",
              e[:1], e[1:], "\n</parameter>\n</function>\n</tool_call>"]
    got = classes_of(pieces, stop=False)
    assert got[1:3] == ["prose", "prose"] and got[4:7] == ["prose"] * 3 and got[9:11] == ["value", "value"]
    tok = Pieces(pieces)
    text, offsets = labels.token_offsets(tok, range(len(pieces)))
    assert text == tok.decode(range(len(pieces))) and offsets[1] == offsets[2] and offsets[4] == offsets[6]


def runs(text, kind):
    return [text[a:b] for a, b in spans.runs(spans.char_kinds(text), kind)]


def test_json_format_calls_name_and_values():
    text = '<tool_call>\n{"name": "f", "arguments": {"a": "x y", "n": 3, "l": [1, 2]}}\n</tool_call>'
    assert runs(text, spans.NAME) == ["f"]
    assert runs(text, spans.VALUE) == ["x y", "3", "[1, 2]"]
    assert runs(text, spans.OPENER) == ["<tool_call>"]


def test_missing_wrapper_unclosed_call_and_think_block():
    text = "Sure.\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>"
    assert (runs(text, spans.OPENER), runs(text, spans.NAME), runs(text, spans.VALUE)) == (["<function="], ["f"], ["1"])
    assert runs("<tool_call>\n<function=f>\n<parameter=a>\nabc", spans.VALUE) == ["abc"]
    thought = "<think>\nhmm\n</think>\n\nHello"
    assert runs(thought, spans.PROSE) == ["Hello"] and runs(thought, spans.REASONING) == ["<think>\nhmm\n</think>"]


@pytest.mark.parametrize("text", [
    "plain answer, no call",
    "<tool_call></tool_call>",
    '<tool_call>\n{"name": "f", \n</tool_call>',
    "<tool_call>\n<function=a>\n</function>\n</tool_call>\nand\n<tool_call>\n<function=b>\n<parameter=x>\n\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=a>\n<parameter=x>\n1\n<parameter=y>\n2\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function= spaced name >\n<parameter=x>\n  padded  \n</parameter>\n</function>\n</tool_call>",
])
def test_spans_agree_with_the_shared_parser(text):
    assert spans.check_against_parser(text) == []


# ---------------------------------------------------------------------------- the real tokenizer, real generations
TOKENIZER = Path(os.path.expanduser("~/llm-models/samebits/hf/Qwen3.5-4B"))
PARITY = Path(__file__).resolve().parents[1] / "results" / "parity"


@pytest.mark.skipif(not TOKENIZER.exists(), reason="the Qwen3.5 tokenizer is not on this machine")
def test_parity_generations_get_the_same_labels_from_both_runtimes():
    pytest.importorskip("transformers")
    from samebits.chat import ChatRenderer

    tok = ChatRenderer.from_pretrained(str(TOKENIZER)).tokenizer

    def load(name):
        rows = [json.loads(line) for line in open(PARITY / name, encoding="utf-8")]
        return {r["fixture"]: r for r in rows if r["type"] == "gen" and r["repeat"] == 0}

    a, b = load("qwen35-4b-gguf-BF16.jsonl"), load("qwen35-4b-mlx-bf16.jsonl")
    same = 0
    for fixture, ra in a.items():
        la = labels.label(tok, ra["gen_ids"], ra["stop_token"])
        assert la.text == ra["text"] and spans.check_against_parser(la.text) == []
        if ra["gen_ids"] == b[fixture]["gen_ids"]:
            lb = labels.label(tok, b[fixture]["gen_ids"], b[fixture]["stop_token"])
            assert lb.classes == la.classes and lb.targets == la.targets
            same += 1
    assert same >= 10
    weather = labels.label(tok, a["call_weather"]["gen_ids"], a["call_weather"]["stop_token"])
    by_class = {}
    for t, c in zip(weather.targets, weather.classes):
        by_class.setdefault(c, []).append(tok.decode([t], skip_special_tokens=False))
    assert by_class["opener"] == ["<tool_call>"] and "".join(by_class["value"]) == "Punecelsius"
    assert "get_weather" in "".join(by_class["name"]) and by_class["stop"] == ["<|im_end|>"]
