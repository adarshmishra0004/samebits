"""What every claim builder needs: the items, the resample counts, the exclusions and the noise floors."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .design import STUDY_SEED
from .load import Items
from .rules import Floors, Keep, ReferenceScore, excluded_categories, noise_floors, reference_scores
from .stats import N_BOOT, N_PERM, bootstrap_means, claim_rng, percentile_ci


class Analysis:
    def __init__(self, items: Items, *, n_boot: int = N_BOOT, n_perm: int = N_PERM, study_seed: int = STUDY_SEED,
                 scores: dict[tuple[str, str, str], ReferenceScore] | None = None,
                 manifests: Mapping[str, Mapping[str, Any]] | None = None,
                 ledger: Sequence[Mapping[str, Any]] | None = None,
                 results: Mapping[str, Mapping[str, Any] | None] | None = None):
        self.items = items
        self.manifests = dict(manifests or {})                    # config id -> artifact manifest (cost records)
        self.ledger = None if ledger is None else list(ledger)    # the Gemini spend ledger's lines (cost records)
        self.results = dict(results or {})                        # run id -> its saved results (see runfiles)
        self.n_boot, self.n_perm = n_boot, n_perm
        self.study_seed = study_seed
        self.reference_scores = reference_scores(items) if scores is None else scores
        self.floors: Floors = noise_floors(items, keep_format=self.keep, keep_single=self.keep, n_boot=n_boot,
                                           study_seed=study_seed)

    # ------------------------------------------------------------ category filters
    def excluded(self, size: str, bench: str) -> frozenset[str]:
        return excluded_categories(self.reference_scores, size, bench)

    def keep(self, size: str, apply: bool = True) -> Keep:
        """Decision 11 for one size (``apply`` False: keep everything)."""
        if not apply:
            return lambda bench, category: True
        return lambda bench, category: category not in self.excluded(size, bench)

    # ------------------------------------------------------------ resampling
    def rng(self, claim_id: str) -> np.random.Generator:
        return claim_rng(claim_id, self.study_seed)

    def boot(self, claim_id: str, values: np.ndarray, strata: np.ndarray) -> np.ndarray:
        return bootstrap_means(values, strata, self.n_boot, self.rng(claim_id))

    def mean_ci(self, claim_id: str, values: np.ndarray, strata: np.ndarray) -> tuple[float | None, Any]:
        """(mean, percentile CI) of per-item values; (None, None) without items."""
        if values.size == 0:
            return None, None
        return float(values.mean()), percentile_ci(self.boot(claim_id, values, strata))

    def ratio_ci(self, claim_id: str, num: np.ndarray, den: np.ndarray, strata: np.ndarray,
                 transform=lambda r: r) -> tuple[float | None, Any]:
        """(transform(mean(num) / mean(den)), CI) from one paired bootstrap; undefined if a denominator is 0."""
        if num.size == 0 or den.mean() == 0:
            return None, None
        estimate = float(transform(num.mean() / den.mean()))
        boot = self.boot(claim_id, np.vstack([num, den]), strata)
        if np.any(boot[:, 1] == 0):
            return estimate, None
        return estimate, percentile_ci(transform(boot[:, 0] / boot[:, 1]))
