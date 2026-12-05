"""The check of the scoring route (Decision 17). Generation is a prompt prefill followed by one-token steps, and both
runtimes are scored that way. For up to 24 positions per config, the config generates greedily in ONE uninterrupted
request; the same tokens are then forced through the scoring route and the two top-256 lists are compared.

* **llama.cpp:** forced through the cached route, one request per position; a call's first request reads its whole
  prompt with the cache off. Before a sampled call, the episode's preceding call is replayed, so that the call is
  reached the way the replay reaches it (nothing may carry over from one call to the next). It passes
  if shared ids agree within 1e-3, and every id present in only one list has a logprob within 1e-3 of that list's
  256th. If it fails, every llama.cpp replay uses full prefill and the fallback scope applies to both runtimes.
* **MLX:** forced one token at a time through the model's own cache, under the same rule. A failure stops the study
  step until it is explained; there is no fallback for it.

Reported beside the verdict, deciding nothing: whether the 256 ids are identical, and the forced route against the
runtime's batched computation (llama.cpp: an uncached full prefill; MLX: one pass in 256-position chunks). Those are
different kernels with different rounding, so they are not the reference.
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Any, Callable, Iterable, Sequence

from .design import (CACHE_DEPTH, CACHE_EPISODE_CALLS, CACHE_LONGEST_CALLS, CACHE_PROBES, CACHE_TOL, MLX_BATCH_CHUNK,
                     MLX_STEP_CHUNK, TOP_M)
from .scope import Selection, prefix_tokens
from .trajectories import Call

CACHED, FULL_PREFILL = "cached", "full_prefill"          # the study's route, decided by the llama.cpp check
MLX_STEPS, MLX_BATCHED = "mlx-steps", "mlx-batched"      # how MLX replays under each
TopList = Sequence[tuple[int, float]]


def mlx_route(route: str) -> str:
    return MLX_STEPS if route == CACHED else MLX_BATCHED


def sample(calls: Sequence[Call]) -> list[Call]:
    """Deterministic: the calls with the most targets (long chains of one-token steps) and the first calls of the
    episode with the most calls (reuse from one call to the next), in replay order."""
    longest = sorted(calls, key=lambda c: (-len(c.targets), c.call_id))[:CACHE_LONGEST_CALLS]
    counts = Counter(c.episode_id for c in calls)
    busiest = min(counts, key=lambda e: (-counts[e], e)) if counts else None
    first = sorted((c for c in calls if c.episode_id == busiest), key=lambda c: c.seq)[:CACHE_EPISODE_CALLS]
    chosen = {c.call_id: c for c in (*longest, *first)}
    return sorted(chosen.values(), key=lambda c: (c.episode_id, c.seq))


def predecessor(calls: Sequence[Call], call: Call) -> Call | None:
    """The call the replay scores just before ``call`` in the same episode."""
    earlier = [c for c in calls if c.episode_id == call.episode_id and c.seq < call.seq]
    return max(earlier, key=lambda c: c.seq) if earlier else None


def probes(available: Sequence[bool]) -> list[int]:
    """Of the generated positions that have a reference distribution: the first, two inner ones, the last."""
    have = [i for i, ok in enumerate(available) if ok]
    if len(have) <= CACHE_PROBES:
        return have
    return [have[round(k * (len(have) - 1) / (CACHE_PROBES - 1))] for k in range(CACHE_PROBES)]


def compare_lists(cached: TopList, fresh: TopList, tol: float = CACHE_TOL) -> dict[str, Any]:
    """``passed`` is the registered rule. ``strict_passed`` (the same ids) is a diagnostic."""
    a, b = dict(cached), dict(fresh)
    shared = set(a) & set(b)
    delta = max((abs(a[t] - b[t]) for t in shared), default=float("inf"))
    same_ids = set(a) == set(b)
    swaps_at_the_cut = all(a[t] - min(a.values()) <= tol for t in set(a) - shared) and \
        all(b[t] - min(b.values()) <= tol for t in set(b) - shared)
    return {"passed": delta <= tol and swaps_at_the_cut, "strict_passed": delta <= tol and same_ids,
            "same_ids": same_ids, "ids_in_one_list_only": len(set(a) ^ set(b)), "max_abs_delta": delta,
            "argmax_differs": max(a, key=lambda t: (a[t], -t)) != max(b, key=lambda t: (b[t], -t))}


def _summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {"positions": len(results), "passed_positions": sum(r["passed"] for r in results),
            "same_ids_positions": sum(r["same_ids"] for r in results),
            "max_abs_delta": max((r["max_abs_delta"] for r in results), default=None),
            "argmax_differs": sum(r["argmax_differs"] for r in results)}


def check(backend: Any, calls: Sequence[Call], runtime: str, *, stop_ids: frozenset[int] = frozenset(),
          top_m: int = TOP_M, tol: float = CACHE_TOL, clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    """One config's report. ``backend`` has ``generate_positions`` and ``score_positions``; ``runtime`` is ``gguf`` or
    ``mlx``."""
    if runtime not in ("gguf", "mlx"):
        raise ValueError(f"unknown runtime {runtime!r}")
    # every uninterrupted generation first, so that no forced pass can start from a generation's own state
    generated = [(c, *backend.generate_positions(list(c.prompt_ids), CACHE_DEPTH, top_m, stop_ids)) for c in sample(calls)]
    results: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    seconds, read, without = 0.0, 0, 0
    for c, tokens, reference in generated:
        without += sum(r is None for r in reference)
        wanted = probes([r is not None for r in reference])
        if not wanted:
            continue
        prompt, upto = list(c.prompt_ids), list(tokens[: wanted[-1] + 1])
        if runtime == "gguf":
            before = predecessor(calls, c)
            if before is not None:
                backend.score_positions(list(before.prompt_ids), list(before.targets), top_m, cache=True)
            forced = backend.score_positions(prompt, upto, top_m, cache=True)
        else:
            forced = backend.score_positions(prompt, upto, top_m, chunk=MLX_STEP_CHUNK)
            batched = backend.score_positions(prompt, upto, top_m, chunk=MLX_BATCH_CHUNK)
        for j in wanted:
            where = {"call": c.call_id, "position": j, "prefix_tokens": len(prompt) + j}
            results.append({**where, **compare_lists(reference[j], forced[j], tol)})
            if runtime == "gguf":
                started = clock()
                other = backend.score_positions(prompt + upto[:j], [upto[j]], top_m, cache=False)[0]
                seconds += clock() - started
                read += len(prompt) + j
            else:
                other = batched[j]
            others.append({**where, **compare_lists(forced[j], other, tol)})
    summary = _summary(results)
    n = summary["positions"]
    return {"runtime": runtime, "tolerance": tol, "top_m": top_m, **summary,
            "passed": n > 0 and all(r["passed"] for r in results),
            "strict_passed": n > 0 and all(r["strict_passed"] for r in results),          # diagnostic only
            "strict_passed_positions": sum(r["strict_passed"] for r in results),
            "failures": [r for r in results if not r["passed"]][:10], "compared": results,
            "generated_tokens": sum(len(t) for _, t, _ in generated), "generated_without_distribution": without,
            "diagnostic": {"forced_against": "an uncached full prefill" if runtime == "gguf" else "one batched pass",
                           **_summary(others)},                                           # decides nothing
            "uncached_seconds": seconds, "uncached_prefix_tokens": read}


def route_of(reports: Iterable[dict[str, Any]]) -> str:
    """One route for the whole runtime: cached only if every checked config passed."""
    reports = list(reports)
    return CACHED if reports and all(r["passed"] for r in reports) else FULL_PREFILL


def full_prefill_hours(calls: Sequence[Call], reports: Iterable[dict[str, Any]],
                       selection: Selection | None = None) -> float | None:
    """What re-reading the whole prompt at every position of ``calls`` (or of the selected ones) would take, at the
    speed the check measured."""
    reports = list(reports)
    tokens = sum(r["uncached_prefix_tokens"] for r in reports)
    if not tokens:
        return None
    return prefix_tokens(calls, selection) * sum(r["uncached_seconds"] for r in reports) / tokens / 3600
