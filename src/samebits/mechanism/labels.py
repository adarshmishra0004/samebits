"""One class per generated token, from the shared parser's character spans and the HF tokenizer's offsets.

The offsets come from the ids the model actually produced (decoded piece by piece with the same tokenizer), never
from re-encoding the text. Only generated tokens get a class: prompt, tool results and user turns are never scored.

A position is labelled by the token it predicts: the distribution at position ``i`` is the next-token distribution
given ``prompt + output[:i]``, and its class is the class of ``output[i]`` (the reference's own token). The stop
token, when the reference produced one, is one last position of class ``stop``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from . import spans
from .design import DECISION

REPLACEMENT = "�"
_PRIORITY = (spans.OPENER, spans.NAME, spans.VALUE, spans.SCAFFOLD)     # decision spans win over markup


class LabelError(ValueError):
    """The pieces do not rebuild the decoded text: the labels would be guesses."""


def _decode(tokenizer: Any, ids: Sequence[int]) -> str:
    return tokenizer.decode(list(ids), skip_special_tokens=False)


def token_offsets(tokenizer: Any, ids: Sequence[int]) -> tuple[str, list[tuple[int, int]]]:
    """(decoded text, [start, end) of every token). Tokens that together spell one multi-byte character share it."""
    ids = list(ids)
    pieces: list[str] = []
    offsets: list[tuple[int, int]] = []
    length = 0
    first = 0
    for i in range(len(ids)):
        chunk = _decode(tokenizer, ids[first:i + 1])
        if chunk.endswith(REPLACEMENT) and i < len(ids) - 1 and i - first < 8:
            continue                                     # an unfinished UTF-8 sequence: take the next token too
        offsets += [(length, length + len(chunk))] * (i + 1 - first)
        pieces.append(chunk)
        length += len(chunk)
        first = i + 1
    text = "".join(pieces)
    if ids and text != _decode(tokenizer, ids):
        raise LabelError("token pieces do not rebuild the decoded text")
    return text, offsets


@dataclass(frozen=True)
class Labelled:
    text: str
    targets: tuple[int, ...]       # output ids, then the stop token if there was one
    classes: tuple[str, ...]       # one per target

    def decision_mask(self) -> list[bool]:
        return [c in DECISION for c in self.classes]


def label(tokenizer: Any, output_ids: Sequence[int], stop_token: int | None, *, thinking: bool = False) -> Labelled:
    text, offsets = token_offsets(tokenizer, output_ids)
    kinds = spans.char_kinds(text, thinking=thinking)
    classes: list[str] = []
    for i, (a, b) in enumerate(offsets):
        here = set(kinds[a:b])
        for k in _PRIORITY:
            if k in here:
                cls = k
                break
        else:
            cls = "prose" if spans.PROSE in here and text[a:b].strip() else "other"
        if i == 0 and cls != "opener":
            cls = "reply_start"                          # the call-or-answer choice: neither prose nor a decision span
        classes.append(cls)
    targets = list(output_ids)
    if stop_token is not None:
        targets.append(stop_token)
        classes.append("stop")
    return Labelled(text, tuple(int(t) for t in targets), tuple(classes))
