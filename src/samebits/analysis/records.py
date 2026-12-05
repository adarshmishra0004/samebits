"""One record per number in ``claims.json``, and the verdict words."""
from __future__ import annotations

import math
from typing import Any, Sequence

DECIMALS = 6
KEYS = ("id", "kind", "hypothesis", "size", "bench", "configs", "n_items", "n_dropped", "estimate", "ci", "p",
        "p_holm", "floor", "verdict")

SUPPORTED = "supported"
NOT_SUPPORTED = "not supported"
HOLDS = "holds"
DOES_NOT_HOLD = "does not hold"
NOT_APPLICABLE = "not applicable"
NOT_COMPUTABLE = "not computable"                       # a number the verdict needs is missing (e.g. a floor)
ALL_EXCLUDED = "not testable: every category excluded"  # Decision 11 left nothing to pool
NOT_RUN = "not run"                                     # a test without data; in the Holm family it counts as p = 1
NOT_RUN_EXCLUDED = "not run: every category excluded"
NOT_RUN_ANY = (NOT_RUN, NOT_RUN_EXCLUDED)
NOT_RECORDED = "not recorded"                           # a cost figure the evidence does not hold
DESCRIPTIVE = "descriptive"                             # numbers no verdict is drawn from
EXCLUDED = "excluded"
KEPT = "kept"
EXPLORATORY = "exploratory"


def record(claim_id: str, kind: str, *, hypothesis: str | None = None, size: str | None = None,
           bench: str | None = None, configs: Sequence[str] = (), n_items: int | None = None,
           n_dropped: int | None = None, estimate: float | None = None, ci: Sequence[float] | None = None,
           p: float | None = None, p_holm: float | None = None, floor: float | None = None,
           verdict: str | None = None) -> dict[str, Any]:
    return {"id": claim_id, "kind": kind, "hypothesis": hypothesis, "size": size, "bench": bench,
            "configs": list(configs), "n_items": n_items, "n_dropped": n_dropped, "estimate": estimate,
            "ci": None if ci is None else list(ci), "p": p, "p_holm": p_holm, "floor": floor, "verdict": verdict}


def jsonable(x: Any) -> Any:
    """Floats rounded to 6 decimals, no -0.0, non-finite -> null, numpy scalars -> Python."""
    if hasattr(x, "item") and getattr(x, "shape", None) == ():
        x = x.item()
    if isinstance(x, bool) or x is None or isinstance(x, (int, str)):
        return x
    if isinstance(x, float):
        return round(x, DECIMALS) + 0.0 if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    raise TypeError(f"cannot write {type(x).__name__} into claims.json")
