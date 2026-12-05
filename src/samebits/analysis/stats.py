"""Resampling and tests (PREREGISTRATION Decision 16).

* 95% CIs: percentile bootstrap, resampling items **within** strata, so per-stratum counts stay fixed.
* p: two-sided sign-flip permutation test on item-level effects, p = (1 + #{|T*| >= |T|}) / (n_perm + 1).
* Holm step-down adjustment over a family of fixed size.
* One random stream per claim: numpy PCG64 seeded from the study seed and sha256(claim id), so a new claim
  never moves another claim's resamples. A claim that needs both draws its bootstrap first, then its permutations.
"""
from __future__ import annotations

import hashlib
from typing import Mapping

import numpy as np

from .design import STUDY_SEED

N_BOOT = 10_000
N_PERM = 10_000
LEVEL = 0.95


def claim_rng(claim_id: str, study_seed: int = STUDY_SEED) -> np.random.Generator:
    digest = hashlib.sha256(claim_id.encode("utf-8")).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([study_seed, int.from_bytes(digest, "big")])))


def bootstrap_means(values: np.ndarray, strata: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified paired bootstrap of means.

    ``values`` is (n,) or (k, n): k quantities per item, resampled together. Returns (n_boot,) or (n_boot, k):
    the mean over all n items of each resample.
    """
    v = np.asarray(values, dtype=np.float64)
    one = v.ndim == 1
    v = np.atleast_2d(v)
    k, n = v.shape
    strata = np.asarray(strata)
    if n == 0 or strata.shape != (n,):
        raise ValueError("bootstrap needs at least one item and one stratum label per item")
    sums = np.zeros((k, n_boot))
    for s in np.unique(strata):                       # sorted: the draw order is part of the stream
        pos = np.flatnonzero(strata == s)
        draw = rng.integers(0, pos.size, size=(n_boot, pos.size))
        for j in range(k):
            sums[j] += v[j, pos][draw].sum(axis=1)
    means = sums / n
    return means[0] if one else means.T


def percentile_ci(samples: np.ndarray, level: float = LEVEL) -> tuple[float, float]:
    lo, hi = np.quantile(np.asarray(samples, dtype=np.float64), [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def excludes_zero(ci: tuple[float, float]) -> bool:
    return ci[0] > 0 or ci[1] < 0


def signflip_p(effects: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    """Two-sided sign-flip permutation test of mean(effects) = 0."""
    d = np.asarray(effects, dtype=np.float64)
    if d.size == 0:
        raise ValueError("the permutation test needs at least one item")
    observed = abs(d.sum())                           # the sum orders like the mean, and is exact for integer effects
    signs = 2 * rng.integers(0, 2, size=(n_perm, d.size), dtype=np.int8) - 1
    permuted = np.abs((signs * d).sum(axis=1))
    tolerance = 1e-9 * max(1.0, float(np.abs(d).sum()))
    return (1 + int(np.count_nonzero(permuted >= observed - tolerance))) / (n_perm + 1)


def holm(p_values: Mapping[str, float | None], m: int | None = None) -> dict[str, float | None]:
    """Holm step-down adjusted p-values.

    ``m`` is the size of the family (default: the number of entries). A member without a p-value (``None``) keeps
    its place in the family, as if its p were 1, and gets no adjusted value.
    """
    m = len(p_values) if m is None else m
    if len(p_values) > m:
        raise ValueError(f"{len(p_values)} tests in a family of size {m}")
    adjusted: dict[str, float | None] = {k: None for k in p_values}
    running = 0.0
    for rank, (p, key) in enumerate(sorted((p, k) for k, p in p_values.items() if p is not None)):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return adjusted
