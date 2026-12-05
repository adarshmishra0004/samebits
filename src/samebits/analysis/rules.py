"""The two rules that gate every test: Decision 11's floor/ceiling exclusion and Decision 16's noise floors."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .design import BENCHES, MAIN_SEED, NF_SEED, NF_SIZES, RUNTIMES, SIZE_BENCHES, SIZES, reference_id
from .load import Items, Paired
from .stats import bootstrap_means, claim_rng, percentile_ci

Keep = Callable[[str, str], bool]


# ------------------------------------------------------------------ Decision 11
@dataclass(frozen=True)
class ReferenceScore:
    """One category's reference score: the size's two references pooled, main run only."""

    size: str
    bench: str
    category: str
    n_success: int
    n_rows: int
    n_items: int
    n_one_sided: int          # items only one of the two references has

    @property
    def score(self) -> float:
        return self.n_success / self.n_rows

    @property
    def excluded(self) -> bool:
        """Below 10% or above 95%, in integers so that exactly 10% and exactly 95% are kept."""
        return 10 * self.n_success < self.n_rows or 20 * self.n_success > 19 * self.n_rows


def reference_scores(items: Items) -> dict[tuple[str, str, str], ReferenceScore]:
    """Reads reference rows of run seed 0 and nothing else, so no quantized config can move an exclusion."""
    out: dict[tuple[str, str, str], ReferenceScore] = {}
    for size in SIZES:
        for bench in BENCHES:
            rows: dict[str, list] = defaultdict(list)
            for runtime in RUNTIMES:
                for item_id, r in items.cell(reference_id(size, runtime), bench, MAIN_SEED).items():
                    rows[r["category"]].append((item_id, bool(r["success"])))
            for category in sorted(rows):
                got = rows[category]
                seen = [i for i, _ in got]
                n_items = len(set(seen))
                out[(size, bench, category)] = ReferenceScore(
                    size, bench, category, sum(s for _, s in got), len(got), n_items, 2 * n_items - len(got))
    return out


def excluded_categories(scores: dict[tuple[str, str, str], ReferenceScore], size: str, bench: str) -> frozenset[str]:
    return frozenset(c for (s, b, c), r in scores.items() if s == size and b == bench and r.excluded)


# ------------------------------------------------------------------ noise floors
@dataclass(frozen=True)
class Placebo:
    """A contrast between run seeds 0 and 1 of the same reference config(s), on the noise-floor half."""

    configs: tuple[str, ...]
    n_items: int
    n_dropped: int
    mean: float | None
    ci: tuple[float, float] | None
    all_excluded: bool = False

    @property
    def floor(self) -> float | None:
        """The larger absolute end of the placebo mean's 95% CI."""
        return None if self.ci is None else max(abs(self.ci[0]), abs(self.ci[1]))


def _placebo(claim_id: str, items: Items, configs: tuple[str, ...], signs: tuple[int, ...], bench: str,
             keep: Keep | None, n_boot: int, study_seed: int) -> Placebo:
    """``signs``: the weight of each (config, seed 0), (config, seed 1) pair in the per-item contrast."""
    specs = [(c, s) for c in configs for s in (MAIN_SEED, NF_SEED)]
    half = [(c, NF_SEED) for c in configs]
    paired: Paired = items.pair(specs, [bench], keep=keep, universe=half)
    if paired.n == 0:
        unfiltered = items.pair(specs, [bench], universe=half)
        return Placebo(configs, 0, paired.n_dropped, None, None, all_excluded=unfiltered.n > 0)
    d = np.zeros(paired.n)
    for i, sign in enumerate(signs):
        d += sign * (paired.values[2 * i] - paired.values[2 * i + 1])
    boot = bootstrap_means(d, paired.strata, n_boot, claim_rng(claim_id, study_seed))
    return Placebo(configs, paired.n, paired.n_dropped, float(d.mean()), percentile_ci(boot))


def format_placebo(items: Items, size: str, bench: str, keep: Keep | None, n_boot: int, study_seed: int) -> Placebo:
    """(refM_s0 - refM_s1) - (refG_s0 - refG_s1)."""
    configs = (reference_id(size, "mlx"), reference_id(size, "gguf"))
    return _placebo(f"floor/format/{size}/{bench}", items, configs, (1, -1), bench, keep, n_boot, study_seed)


def single_placebo(items: Items, size: str, runtime: str, bench: str, keep: Keep | None, n_boot: int,
                   study_seed: int) -> Placebo:
    """ref_s0 - ref_s1 of one runtime's reference."""
    configs = (reference_id(size, runtime),)
    return _placebo(f"floor/single/{size}/{bench}/{runtime}", items, configs, (1,), bench, keep, n_boot, study_seed)


@dataclass(frozen=True)
class Floors:
    format_placebos: dict[tuple[str, str], Placebo]            # (size, bench), 2B and 4B
    single_placebos: dict[tuple[str, str, str], Placebo]       # (size, bench, runtime), 2B and 4B
    format: dict[tuple[str, str], float | None]                # (size, bench), every size
    single: dict[tuple[str, str], float | None]                # (size, bench), every size: the larger runtime


def _largest(values: list[float | None]) -> float | None:
    """The larger of the floors; undefined if any of them is missing."""
    return None if any(v is None for v in values) else max(v for v in values if v is not None)


def noise_floors(items: Items, keep_format: Callable[[str], Keep], keep_single: Callable[[str], Keep], n_boot: int,
                 study_seed: int) -> Floors:
    """``keep_*(size)`` is the category filter of the comparison the floor gates (the same contrast, same pool).

    The 9B has no noise-floor run: it takes the larger of the 2B and 4B floors of the same benchmark.
    """
    fp: dict[tuple[str, str], Placebo] = {}
    sp: dict[tuple[str, str, str], Placebo] = {}
    fmt: dict[tuple[str, str], float | None] = {}
    single: dict[tuple[str, str], float | None] = {}
    for size in NF_SIZES:
        for bench in SIZE_BENCHES[size]:
            fp[(size, bench)] = format_placebo(items, size, bench, keep_format(size), n_boot, study_seed)
            fmt[(size, bench)] = fp[(size, bench)].floor
            for runtime in RUNTIMES:
                sp[(size, bench, runtime)] = single_placebo(items, size, runtime, bench, keep_single(size), n_boot,
                                                            study_seed)
            single[(size, bench)] = _largest([sp[(size, bench, r)].floor for r in RUNTIMES])
    for bench in SIZE_BENCHES["9B"]:
        fmt[("9B", bench)] = _largest([fmt.get((s, bench)) for s in NF_SIZES])
        single[("9B", bench)] = _largest([single.get((s, bench)) for s in NF_SIZES])
    return Floors(fp, sp, fmt, single)
