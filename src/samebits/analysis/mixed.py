"""The mixed model of Decision 16: secondary and descriptive, it decides no hypothesis.

Per benchmark, run seed 0, the references and the matched 4-bit pair of every size that runs the benchmark, on the
items every one of those configs has (so StateCarry's 64k bucket drops out) and without Decision 11 exclusions:
``logit P(success) ~ runtime x {ref, q4} x size + (1 | item)``, treatment-coded against gguf, ref and 2B.
"""
from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np

from .context import Analysis
from .design import BENCHES, MAIN_SEED, MATCHED, RUNTIMES, SIZE_BENCHES, SIZES, config_id, reference_id
from .glmm import BOUNDARY, OK, fit_random_intercept_logistic
from .records import EXPLORATORY, NOT_COMPUTABLE, NOT_RUN, record

LEVELS = ("ref", "q4")


def design_matrix(cells: list[tuple[str, str, str]], sizes: tuple[str, ...]) -> tuple[list[str], np.ndarray]:
    """``cells``: (runtime, level, size) per row. Full factorial, treatment coding."""
    runtime = [("", lambda c: 1.0), ("runtime[mlx]", lambda c: float(c[0] == "mlx"))]
    level = [("", lambda c: 1.0), ("level[q4]", lambda c: float(c[1] == "q4"))]
    size = [("", lambda c: 1.0)] + [(f"size[{s}]", lambda c, s=s: float(c[2] == s)) for s in sizes[1:]]
    terms = []
    for parts in product(runtime, level, size):
        name = ":".join(n for n, _ in parts if n) or "intercept"
        terms.append((name, [f for _, f in parts]))
    terms.sort(key=lambda t: (0 if t[0] == "intercept" else t[0].count(":") + 1))      # stable: main effects first
    X = np.array([[float(np.prod([f(c) for f in fs])) for _, fs in terms] for c in cells])
    return [n for n, _ in terms], X


def mixed_model_records(an: Analysis) -> list[dict[str, Any]]:
    out = []
    for bench in BENCHES:
        sizes = tuple(s for s in SIZES if bench in SIZE_BENCHES[s])
        cells, configs = [], []
        for size, runtime, level in product(sizes, RUNTIMES, LEVELS):
            cells.append((runtime, level, size))
            configs.append(reference_id(size, runtime) if level == "ref" else config_id(size, runtime, MATCHED[runtime]))

        specs = [(c, MAIN_SEED) for c in configs]
        paired = an.items.pair(specs, [bench])
        names, X_cells = design_matrix(cells, sizes)
        fit = None
        if paired.n:
            X = np.repeat(X_cells, paired.n, axis=0)                    # config by config, item by item
            y = paired.values.reshape(-1)
            groups = np.tile(np.arange(paired.n), len(configs))
            fit = fit_random_intercept_logistic(X, y, groups)
        if fit is None:
            verdict = NOT_RUN
        elif fit.status == OK:
            verdict = EXPLORATORY
        elif fit.status == BOUNDARY:
            verdict = f"{EXPLORATORY}: {BOUNDARY}"
        else:
            verdict = f"{NOT_COMPUTABLE}: {fit.status}"
        common: dict[str, Any] = {"bench": bench, "n_items": paired.n, "n_dropped": paired.n_dropped, "verdict": verdict}
        usable = fit if fit is not None and fit.usable else None

        def add(claim_id: str, kind: str, size: str | None, used: list[str], contrast: np.ndarray) -> None:
            estimate, ci = (None, None) if usable is None else usable.contrast(contrast)
            out.append(record(claim_id, kind, size=size, configs=used, estimate=estimate, ci=ci, **common))

        for i, name in enumerate(names):
            add(f"glmm/{bench}/coef/{name}", "glmm_coefficient", None, configs, np.eye(len(names))[i])
        out.append(record(f"glmm/{bench}/sigma_item", "glmm_item_sd", configs=configs,
                          estimate=None if usable is None else usable.sigma,
                          ci=None if usable is None else usable.sigma_ci(), **common))
        for size in sizes:
            row = {(r, lv): X_cells[cells.index((r, lv, size))] for r, lv in product(RUNTIMES, LEVELS)}
            damage = {r: row[(r, "ref")] - row[(r, "q4")] for r in RUNTIMES}       # log-odds lost to 4 bits
            for runtime in RUNTIMES:
                used = [reference_id(size, runtime), config_id(size, runtime, MATCHED[runtime])]
                add(f"glmm/{bench}/damage_logodds/{runtime}/{size}", "glmm_damage_logodds", size, used, damage[runtime])
            used = [c for c, cell in zip(configs, cells) if cell[2] == size]
            add(f"glmm/{bench}/format_effect_logodds/{size}", "glmm_format_effect_logodds", size, used,
                damage["mlx"] - damage["gguf"])
    return out
