"""Per-position comparison of two next-token distributions, each given as a top-M list (token ids, natural-log
probabilities normalised over the WHOLE vocabulary in float32). The same code and the same lists serve both runtimes:
nothing is read from a runtime's full logits that the other cannot report.

* argmax: the largest logprob; exact ties go to the lowest token id (never to the order a runtime returned).
* flip: the quant's argmax is not the reference's.
* margin: the reference's top-1 minus top-2 logprob (nats). 0 = an exact tie (MLX bfloat16 logits have them).
* kl: KL(ref || quant) over K + 1 outcomes: the reference's top-K tokens and one "rest". It uses the true
  probabilities (no renormalisation, so mass the quant moves outside the support still counts) and is a lower bound
  of the full-vocabulary KL. A support token missing from the quant's list gets the list's smallest logprob.
* kl_renorm: KL over the top-K support alone, both sides renormalised on it (reported for comparison).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .design import PROB_EPS, Q_FLOOR, TOP_K


@dataclass(frozen=True)
class Position:
    flip: bool
    margin: float
    kl: float
    kl_renorm: float
    floored: int              # support tokens the quant's list did not contain
    ref_tie: bool
    q_tie: bool
    ref_argmax: int
    q_argmax: int


def ordered(ids: np.ndarray, lps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best first, ties by token id. Entries with id < 0 are padding and dropped."""
    ids = np.asarray(ids, dtype=np.int64)
    lps = np.asarray(lps, dtype=np.float64)
    keep = ids >= 0
    ids, lps = ids[keep], lps[keep]
    if ids.size < 2:
        raise ValueError("a distribution needs at least two entries")
    if np.unique(ids).size != ids.size:
        raise ValueError("duplicate token id in a top list")
    if np.isnan(lps).any() or (lps > 1e-4).any():
        raise ValueError("logprobs must be finite or -inf and not above 0")
    order = np.lexsort((ids, -lps))
    return ids[order], np.minimum(lps[order], 0.0)


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    p = p / p.sum()
    q = q / q.sum()
    nz = p > 0
    return max(float(np.sum(p[nz] * (np.log(p[nz]) - np.log(q[nz])))), 0.0)


def compare(ref_ids: np.ndarray, ref_lps: np.ndarray, q_ids: np.ndarray, q_lps: np.ndarray, *, k: int = TOP_K) -> Position:
    ri, rl = ordered(ref_ids, ref_lps)
    qi, ql = ordered(q_ids, q_lps)
    support = ri[:k]
    p = np.exp(rl[:k])
    by_id = np.argsort(qi)
    at = np.clip(np.searchsorted(qi[by_id], support), 0, qi.size - 1)
    found = qi[by_id][at] == support
    lq = np.where(found, ql[by_id][at], ql[-1])
    q = np.maximum(np.exp(lq), Q_FLOOR)
    p_full = np.append(p, max(1.0 - p.sum(), PROB_EPS))
    q_full = np.append(q, max(1.0 - q.sum(), PROB_EPS))
    return Position(
        flip=bool(qi[0] != ri[0]),
        margin=float(rl[0] - rl[1]),
        kl=_kl(p_full, q_full),
        kl_renorm=_kl(p, q),
        floored=int((~found).sum()),
        ref_tie=bool(rl[0] == rl[1]),
        q_tie=bool(ql[0] == ql[1]),
        ref_argmax=int(ri[0]),
        q_argmax=int(qi[0]),
    )
