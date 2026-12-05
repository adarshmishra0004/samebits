"""H1 robustness (Decision 16, Scope): the 4B bit-width curves compared at common bpw. Descriptive.

A format's curve holds every uncalibrated 4B config of that format in T1-T3, its BF16 reference included (damage 0
there). Damage is interpolated linearly in measured bpw between adjacent points. The format difference, MLX - GGUF,
is reported every 0.25 bpw (at multiples of 0.25) inside the overlap of the two curves. All points of one benchmark
share one set of paired bootstrap resamples over the items every curve point has.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .context import Analysis
from .design import CURVE_BENCHES, CURVE_POINTS, CURVE_SIZE, CURVE_STEP_BPW, MAIN_SEED, RUNTIMES, config_id, \
    reference_id
from .records import DESCRIPTIVE, NOT_COMPUTABLE, NOT_RUN, NOT_RUN_EXCLUDED, record
from .stats import percentile_ci

Record = dict[str, Any]


def curve_configs() -> dict[str, list[str]]:
    return {r: [config_id(CURVE_SIZE, r, q) for q in CURVE_POINTS[r]] for r in RUNTIMES}


def bpw_grid(curves: dict[str, list[float]], step: float = CURVE_STEP_BPW) -> list[float]:
    """Multiples of ``step`` inside the range both curves cover."""
    lo = max(min(x) for x in curves.values())
    hi = min(max(x) for x in curves.values())
    return [k * step for k in range(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1)]


def interpolation_weights(x: list[float], grid: list[float]) -> np.ndarray:
    """(len(grid), len(x)) weights of linear interpolation between adjacent points; ``x`` in any order, no repeats."""
    if len(set(x)) != len(x):
        raise ValueError(f"two curve points have the same bpw: {sorted(x)}")
    order = np.argsort(x)
    sorted_x = np.asarray(x)[order]
    weights = np.zeros((len(grid), len(x)))
    for row, value in enumerate(grid):
        i = int(np.clip(np.searchsorted(sorted_x, value, side="right") - 1, 0, len(x) - 2))
        t = (value - sorted_x[i]) / (sorted_x[i + 1] - sorted_x[i])
        weights[row, order[i]] += 1 - t
        weights[row, order[i + 1]] += t
    return weights


def bitwidth_records(an: Analysis) -> list[Record]:
    out = []
    points = curve_configs()
    refs = {r: reference_id(CURVE_SIZE, r) for r in RUNTIMES}                 # each is also a point of its curve
    every = [c for r in RUNTIMES for c in points[r]]
    specs = [(c, MAIN_SEED) for c in every]
    for bench in CURVE_BENCHES:
        stem = f"H1-robustness/{CURVE_SIZE}/{bench}"
        paired = an.items.pair(specs, [bench], keep=an.keep(CURVE_SIZE))
        common: dict[str, Any] = {"hypothesis": "H1", "size": CURVE_SIZE, "bench": bench, "n_items": paired.n,
                                  "n_dropped": paired.n_dropped}
        placeholder = None
        bpw: dict[str, float] = {}
        if paired.n == 0:
            placeholder = NOT_RUN_EXCLUDED if an.items.pair(specs, [bench]).n else NOT_RUN
        else:
            for config in every:
                value = next(iter(an.items.cell(config, bench, MAIN_SEED).values()))["bpw_all"]
                if value is None:
                    placeholder = f"{NOT_COMPUTABLE}: a curve point has no measured bpw"
                else:
                    bpw[config] = value
        grid = [] if placeholder else bpw_grid({r: [bpw[c] for c in points[r]] for r in RUNTIMES})
        if not grid:
            out.append(record(stem, "bitwidth_curve", configs=every,
                              verdict=placeholder or f"{NOT_COMPUTABLE}: the curves do not overlap", **common))
            continue
        row = {c: i for i, (c, _) in enumerate(specs)}
        damage = np.vstack([paired.values[row[refs[r]]] - paired.values[row[c]] for r in RUNTIMES for c in points[r]])
        boot = an.boot(stem, damage, paired.strata)                                       # (n_boot, points), joint
        value, samples, offset = {}, {}, 0
        for runtime in RUNTIMES:
            k = len(points[runtime])
            weights = interpolation_weights([bpw[c] for c in points[runtime]], grid)
            value[runtime] = (weights * damage[offset:offset + k].mean(axis=1)[None, :]).sum(axis=1)
            samples[runtime] = np.einsum("bk,gk->bg", boot[:, offset:offset + k], weights)
            offset += k
        value["difference"] = value["mlx"] - value["gguf"]
        samples["difference"] = samples["mlx"] - samples["gguf"]
        for g, x in enumerate(grid):
            for name, kind, used in (("gguf", "damage_at_bpw", points["gguf"]), ("mlx", "damage_at_bpw", points["mlx"]),
                                     ("difference", "format_difference_at_bpw_mlx_minus_gguf", every)):
                out.append(record(f"{stem}/bpw{x:.2f}/{name}", kind, configs=used, estimate=float(value[name][g]),
                                  ci=percentile_ci(samples[name][:, g]), verdict=DESCRIPTIVE, **common))
    return out
