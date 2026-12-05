"""The statistic functions of Decision 17. Pure: arrays in, numbers out. No files, no clock, no seed of their own:
every function that resamples takes the caller's ``rng`` (``samebits.analysis.h3`` passes the claim's stream).

**D (per quant x its same-runtime reference).** Decision tokens are often near-certain, so each is compared with the
prose tokens the reference was equally sure of:

    g(b)  = mean value over all prose positions whose reference margin falls in bin b
    d_e   = mean over the decision positions t of episode e of [ value_t - g(bin_t) ]
    D     = mean of d_e over the episodes that have a decision position

``value`` is the top-1 flip (the verdict) or the KL (secondary). D > 0: the quant disturbs decision tokens more
than equally certain prose.

**Inference.** Percentile bootstrap of episodes within strata (``bench/category``), g recomputed in every resample.
``p`` is a sign-flip permutation on d_e with g held fixed. It is DESCRIPTIVE ONLY (d is not symmetric under the
null) and no verdict reads it. The bootstrap draws come first from ``rng``, then the permutations.

**Verdict.** A (size, runtime) cell is supported if D > 0, the CI excludes 0 and D exceeds the floor: the larger
absolute end of the CI of D computed between the two runtimes' references (pure numerical noise).

``columns`` below are the columns of ``positions.parquet`` as numpy arrays (see ``docs/mechanism.md``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .design import DECISION, MARGIN_EDGES, MIN_PROSE_PER_BIN, PROSE

N_BOOT = 10_000
N_PERM = 10_000
SUPPORTED, NOT_SUPPORTED, NOT_COMPUTABLE = "supported", "not supported", "not computable"
RATE_CLASSES = ("opener", "name", "value", "reply_start")   # reply_start = the call-or-answer choice
FLOAT_ZERO = 1e-12      # a difference this small next to its two terms is 0: it is floating-point rounding


@dataclass
class Episode:
    episode_id: str
    stratum: str
    classes: np.ndarray          # str, one per scored position
    values: np.ndarray           # float: flip (0/1) or KL
    margins: np.ndarray          # float: the reference's top1 - top2 logprob


# ---------------------------------------------------------------------------- from columns
def select(columns: Mapping[str, np.ndarray], **equals: Any) -> dict[str, np.ndarray]:
    """The rows where every named column equals the given value, e.g. ``comparison="matched", size="4B"``."""
    mask = np.ones(len(columns["episode_id"]), dtype=bool)
    for name, value in equals.items():
        mask &= np.asarray(columns[name]) == value
    return {k: np.asarray(v)[mask] for k, v in columns.items()}


def episodes(columns: Mapping[str, np.ndarray], value: str = "flip") -> list[Episode]:
    """One :class:`Episode` per episode of ONE comparison (select it first), in episode id order."""
    ids = np.asarray(columns["episode_id"]).astype(str)
    if ids.size == 0:
        return []
    names, which = np.unique(ids, return_inverse=True)
    order = np.argsort(which, kind="stable")
    cuts = np.flatnonzero(np.diff(which[order])) + 1
    out = []
    for name, rows in zip(names, np.split(order, cuts)):
        strata = {f"{columns['bench'][i]}/{columns['category'][i]}" for i in rows}
        if len(strata) != 1:
            raise ValueError(f"episode {name} spans several strata {sorted(strata)}: select one comparison first")
        out.append(Episode(str(name), strata.pop(), np.asarray(columns["token_class"])[rows].astype(str),
                           np.asarray(columns[value])[rows].astype(float), np.asarray(columns["margin"])[rows].astype(float)))
    return out


def fractions(columns: Mapping[str, np.ndarray]) -> dict[str, float | int | None]:
    """Ties and support tokens missing from the quant's list, over the rows given."""
    n = len(columns["episode_id"])
    support = int(np.sum(columns["n_support"]))
    return {"positions": n,
            "ref_ties": float(np.mean(columns["ref_tie"])) if n else None,
            "q_ties": float(np.mean(columns["q_tie"])) if n else None,
            "floored_support": float(np.sum(columns["n_floored"]) / support) if support else None}


# ---------------------------------------------------------------------------- the statistic
def margin_bin(margins: np.ndarray, edges: Sequence[float] = MARGIN_EDGES) -> np.ndarray:
    return np.searchsorted(np.asarray(edges), np.asarray(margins, dtype=np.float64), side="right")


def merged_edges(eps: Sequence[Episode], edges: Sequence[float] = MARGIN_EDGES,
                 min_prose: int = MIN_PROSE_PER_BIN) -> tuple[float, ...]:
    """Drop edges until every bin holds at least ``min_prose`` prose positions (a thin bin joins its lower
    neighbour; the lowest one joins its upper neighbour). Decided on the full sample, before any resampling."""
    prose = np.concatenate([e.margins[e.classes == PROSE] for e in eps] or [np.empty(0)])
    kept = list(edges)
    while kept:
        counts = np.bincount(margin_bin(prose, kept), minlength=len(kept) + 1)
        thin = [b for b in range(len(kept) + 1) if counts[b] < min_prose]
        if not thin:
            break
        kept.pop(max(thin[-1] - 1, 0))
    return tuple(kept)


def tables(eps: Sequence[Episode], edges: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per episode and margin bin: (sum, count) of decision positions and (sum, count) of prose positions."""
    n_bins = len(edges) + 1
    out = [np.zeros((len(eps), n_bins)) for _ in range(4)]
    for i, e in enumerate(eps):
        bins = margin_bin(e.margins, edges)
        for mask, s, n in ((np.isin(e.classes, DECISION), out[0], out[1]), (e.classes == PROSE, out[2], out[3])):
            s[i] = np.bincount(bins[mask], weights=e.values[mask], minlength=n_bins)
            n[i] = np.bincount(bins[mask], minlength=n_bins)
    return out[0], out[1], out[2], out[3]


def bootstrap_weights(strata: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_episodes) multiplicities of a within-stratum bootstrap (strata drawn in sorted order)."""
    strata = np.asarray(strata)
    weights = np.zeros((n_boot, strata.size))
    rows = np.arange(n_boot)[:, None]
    for s in np.unique(strata):
        pos = np.flatnonzero(strata == s)
        draw = rng.integers(0, pos.size, size=(n_boot, pos.size))
        np.add.at(weights, (np.broadcast_to(rows, draw.shape), pos[draw]), 1.0)
    return weights


def _minus(x: Any, y: Any, scale: Any = None) -> Any:
    """``x - y``, with 0 where only rounding keeps it from 0. D subtracts shares that are not exact in floating point,
    so a D (or a resample of it) that is exactly 0 comes out as +-1e-17, and an interval that ends at 0, or lies on
    it, would count as excluding it. ``scale``: the size of the terms behind x and y (default: of x and y)."""
    delta = np.asarray(x) - np.asarray(y)
    scale = np.abs(x) + np.abs(y) if scale is None else scale
    return np.where(np.abs(delta) <= FLOAT_ZERO * scale, 0.0, delta)


class _Fit:
    """The tables of one comparison and D under any resampling weights."""

    def __init__(self, eps: Sequence[Episode], edges: Sequence[float], min_prose: int):
        self.edges = merged_edges(eps, edges, min_prose)
        self.sd, self.nd, self.sp, self.np_ = tables(eps, self.edges)
        n_dec = self.nd.sum(axis=1)
        self.has = n_dec > 0
        self.total_prose = self.np_.sum(axis=0)
        self.ok = bool(self.has.any()) and bool((self.total_prose > 0).all())
        self.a = np.where(self.has, self.sd.sum(axis=1) / np.maximum(n_dec, 1), 0.0)    # raw decision mean
        self.c = self.nd / np.maximum(n_dec, 1)[:, None]                                # the episode's bin mix
        if self.ok:
            self.g = self.sp.sum(axis=0) / self.total_prose
            matched = self.c @ self.g
            self.d = (self.a - matched)[self.has]
            self.estimate = float(_minus(self.d.mean(), 0.0, (np.abs(self.a) + np.abs(matched))[self.has].mean()))

    def resample(self, w: np.ndarray) -> np.ndarray:
        """D under each row of weights (NaN where a resample drew no episode with a decision position)."""
        denom = w @ self.np_
        gb = np.where(denom > 0, (w @ self.sp) / np.maximum(denom, 1e-300), self.g)
        num = _minus(w @ (self.a * self.has), np.sum((w @ (self.c * self.has[:, None])) * gb, axis=1))
        count = w @ self.has.astype(float)
        return np.where(count > 0, num / np.maximum(count, 1), np.nan)


def _interval(samples: np.ndarray) -> list[float]:
    lo, hi = np.quantile(samples[~np.isnan(samples)], [0.025, 0.975])
    return [float(lo), float(hi)]


def excess(eps: Sequence[Episode], rng: np.random.Generator, *, edges: Sequence[float] = MARGIN_EDGES,
           min_prose: int = MIN_PROSE_PER_BIN, n_boot: int = N_BOOT, n_perm: int = N_PERM) -> dict[str, Any]:
    """D with its bootstrap CI, the descriptive permutation p and the per-bin table. ``estimate`` is None when there
    is no decision position or no prose position to compare with."""
    eps = sorted(eps, key=lambda e: e.episode_id)
    out: dict[str, Any] = {"estimate": None, "ci": None, "p": None, "n_episodes": 0, "n_episodes_total": len(eps)}
    if not eps:
        return out
    fit = _Fit(eps, edges, min_prose)
    out.update(edges=list(fit.edges), n_episodes=int(fit.has.sum()), n_decision=int(fit.nd.sum()),
               n_prose=int(fit.total_prose.sum()))
    if not fit.ok:
        return out
    boot = fit.resample(bootstrap_weights(np.array([e.stratum for e in eps]), n_boot, rng))
    signs = 2 * rng.integers(0, 2, size=(n_perm, fit.d.size), dtype=np.int8) - 1
    permuted = np.abs((signs * fit.d).sum(axis=1))
    tolerance = 1e-9 * max(1.0, float(np.abs(fit.d).sum()))
    p = (1 + int(np.count_nonzero(permuted >= abs(fit.d.sum()) - tolerance))) / (n_perm + 1)
    prose_n = fit.np_.sum(axis=1)
    out.update(
        estimate=fit.estimate, ci=_interval(boot), p=float(p),
        decision_mean=float(fit.a[fit.has].mean()),                      # per episode first, then over episodes
        matched_prose_mean=float((fit.c @ fit.g)[fit.has].mean()),
        prose_mean=float((fit.sp.sum(axis=1)[prose_n > 0] / prose_n[prose_n > 0]).mean()),
        bins=[{"lo": 0.0 if b == 0 else float(fit.edges[b - 1]), "hi": float(fit.edges[b]) if b < len(fit.edges) else None,
               "n_decision": int(fit.nd[:, b].sum()), "n_prose": int(fit.total_prose[b]),
               "decision": float(fit.sd[:, b].sum() / fit.nd[:, b].sum()) if fit.nd[:, b].sum() else None,
               "prose": float(fit.g[b])} for b in range(len(fit.edges) + 1)],
    )
    return out


def difference(a: Sequence[Episode], b: Sequence[Episode], rng: np.random.Generator, *,
               edges: Sequence[float] = MARGIN_EDGES, min_prose: int = MIN_PROSE_PER_BIN,
               n_boot: int = N_BOOT) -> dict[str, Any]:
    """D(a) - D(b) on the episodes both have (D(MLX) - D(GGUF): the same shared set), each with its own bins and g,
    resampled together."""
    by_a, by_b = {e.episode_id: e for e in a}, {e.episode_id: e for e in b}
    shared = sorted(set(by_a) & set(by_b))
    out: dict[str, Any] = {"estimate": None, "ci": None, "a": None, "b": None, "n_episodes_total": len(shared)}
    if not shared:
        return out
    if any(by_a[i].stratum != by_b[i].stratum for i in shared):
        raise ValueError("the two comparisons disagree about an episode's stratum")
    fa, fb = (_Fit([by[i] for i in shared], edges, min_prose) for by in (by_a, by_b))
    if not (fa.ok and fb.ok):
        return out
    w = bootstrap_weights(np.array([by_a[i].stratum for i in shared]), n_boot, rng)
    out.update(estimate=float(_minus(fa.estimate, fb.estimate)), ci=_interval(_minus(fa.resample(w), fb.resample(w))),
               a=fa.estimate, b=fb.estimate)
    return out


def class_rates(eps: Sequence[Episode], rng: np.random.Generator, *, classes: Sequence[str] = RATE_CLASSES,
                n_boot: int = N_BOOT) -> dict[str, dict[str, Any]]:
    """Secondary: per class, the mean over episodes of the episode's mean value, with a bootstrap CI."""
    eps = sorted(eps, key=lambda e: e.episode_id)
    out: dict[str, dict[str, Any]] = {}
    if not eps:
        return {c: {"mean": None, "ci": None, "n_episodes": 0, "n_positions": 0} for c in classes}
    w = bootstrap_weights(np.array([e.stratum for e in eps]), n_boot, rng)
    for cls in classes:
        has = np.array([(e.classes == cls).any() for e in eps])
        per = np.array([float(e.values[e.classes == cls].mean()) if h else 0.0 for e, h in zip(eps, has)])
        count = w @ has.astype(float)
        out[cls] = {"mean": float(per[has].mean()) if has.any() else None,
                    "ci": _interval(np.where(count > 0, (w @ per) / np.maximum(count, 1), np.nan)) if has.any() else None,
                    "n_episodes": int(has.sum()), "n_positions": int(sum((e.classes == cls).sum() for e in eps))}
    return out


# ---------------------------------------------------------------------------- floors and verdicts
def floor_of(placebo: Mapping[str, Any]) -> float | None:
    """max(|L|, |U|) of the CI of a reference-vs-reference D."""
    ci = placebo.get("ci")
    return None if ci is None else max(abs(ci[0]), abs(ci[1]))


def floor_for(size: str, runtime: str, floors: Mapping[tuple[str, str], float | None]) -> float | None:
    """``floors[(size, runtime)]`` for the 2B and 4B; the 9B takes the larger of those two for the same runtime and
    needs both."""
    if size != "9B":
        return floors.get((size, runtime))
    both = [floors.get((s, runtime)) for s in ("2B", "4B")]
    return None if any(f is None for f in both) else max(both)


def cell_verdict(claim: Mapping[str, Any], floor: float | None) -> str:
    """Reads the estimate and its CI, never p."""
    if claim.get("estimate") is None or floor is None:
        return NOT_COMPUTABLE
    ok = claim["estimate"] > 0 and claim["ci"][0] > 0 and claim["estimate"] > floor
    return SUPPORTED if ok else NOT_SUPPORTED


def size_verdict(cells: Mapping[str, str]) -> str:
    """``cells`` = {"gguf": verdict, "mlx": verdict}: a size is supported only if both runtimes are."""
    values = [cells.get("gguf", NOT_COMPUTABLE), cells.get("mlx", NOT_COMPUTABLE)]
    if all(v == SUPPORTED for v in values):
        return SUPPORTED
    return NOT_SUPPORTED if NOT_SUPPORTED in values else NOT_COMPUTABLE


def overall_verdict(sizes: Mapping[str, str]) -> str:
    """Supported if supported at two or more of the three sizes."""
    n = sum(v == SUPPORTED for v in sizes.values())
    if n >= 2:
        return SUPPORTED
    missing = sum(v == NOT_COMPUTABLE for v in sizes.values())
    return NOT_COMPUTABLE if n + missing >= 2 else NOT_SUPPORTED
