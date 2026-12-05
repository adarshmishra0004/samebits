"""Which positions are scored. On the cached route: all of them. If the cache check fails, llama.cpp re-reads the
whole prompt at every position, which for every position costs hundreds of GPU-hours, so the fallback scope applies:

* decision positions: of each episode, a seeded simple random sample of ``FALLBACK_DECISION_PER_EPISODE`` (all, if
  it has no more), so d_e stays an unbiased mean over the episode's decision positions;
* prose positions: of each size's whole set, ONE seeded simple random sample of ``FALLBACK_PROSE_PER_SIZE``, every
  prose position equally likely, so g(b) still estimates the token-weighted prose rate;
* call-or-answer positions (``reply_start``, secondary): of each episode, up to ``FALLBACK_REPLY_PER_EPISODE``;
* nothing else (call markup, stop tokens, whitespace enter no registered number).

The sample depends only on the token classes of the reference trajectories and the seed. It therefore exists before
any quant is replayed, and it is the same for every config of a size, in both runtimes (``records`` keeps only these
positions for MLX too). The verdict rule does not change.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Mapping, Sequence

from samebits.ledger import canonical, sha256_hex

from .design import (DECISION, FALLBACK_DECISION_PER_EPISODE, FALLBACK_PROSE_PER_SIZE, FALLBACK_REPLY_PER_EPISODE,
                     FALLBACK_SEED, PROSE)
from .trajectories import Call

ALL, FALLBACK = "all", "fallback"
Selection = Mapping[str, Sequence[int]]          # call_id -> indices into that call's targets


def parameters() -> dict[str, int]:
    return {"seed": FALLBACK_SEED, "decision_per_episode": FALLBACK_DECISION_PER_EPISODE,
            "reply_per_episode": FALLBACK_REPLY_PER_EPISODE, "prose_per_size": FALLBACK_PROSE_PER_SIZE}


def _draw(candidates: list[tuple[str, int]], k: int, stream: str) -> list[tuple[str, int]]:
    """A simple random sample without replacement; the stream is named, so no draw moves another."""
    if len(candidates) <= k:
        return candidates
    return random.Random(f"mechanism-fallback/{FALLBACK_SEED}/{stream}").sample(candidates, k)


def select(calls: Sequence[Call], model: str) -> dict[str, list[int]]:
    """The fallback scope of one size's shared set: call_id -> sorted indices to score (possibly none)."""
    ordered = sorted(calls, key=lambda c: (c.episode_id, c.seq))
    chosen: dict[str, set[int]] = {c.call_id: set() for c in ordered}
    episodes: dict[str, list[Call]] = {}
    for c in ordered:
        episodes.setdefault(c.episode_id, []).append(c)

    def positions(group: Sequence[Call], classes: tuple[str, ...]) -> list[tuple[str, int]]:
        return [(c.call_id, i) for c in group for i, cls in enumerate(c.classes) if cls in classes]

    picked: list[tuple[str, int]] = []
    for episode_id, group in episodes.items():
        picked += _draw(positions(group, DECISION), FALLBACK_DECISION_PER_EPISODE, f"{model}/decision/{episode_id}")
        picked += _draw(positions(group, ("reply_start",)), FALLBACK_REPLY_PER_EPISODE, f"{model}/reply/{episode_id}")
    picked += _draw(positions(ordered, (PROSE,)), FALLBACK_PROSE_PER_SIZE, f"{model}/prose")
    for call_id, i in picked:
        chosen[call_id].add(i)
    return {call_id: sorted(indices) for call_id, indices in chosen.items()}


def digest(selection: Selection) -> str:
    return sha256_hex(canonical({k: list(v) for k, v in selection.items()}))


def class_counts(calls: Sequence[Call], selection: Selection) -> dict[str, int]:
    return dict(Counter(c.classes[i] for c in calls for i in selection.get(c.call_id, ())))


def prefix_tokens(calls: Sequence[Call], selection: Selection | None = None) -> int:
    """Prompt tokens read if every scored position re-reads its whole prefix."""
    total = 0
    for c in calls:
        indices = range(len(c.targets)) if selection is None else selection.get(c.call_id, ())
        total += sum(len(c.prompt_ids) + i for i in indices)
    return total
