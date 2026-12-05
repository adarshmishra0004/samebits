"""H3 (Decision 17).

(a) **The behavioural failure composition**: for each config, the items it broke (the same-runtime reference solved
    them in run seed 0, the config did not), classified by the first flag that applies. Beside it, the same
    breakdown of the references' seed-0 vs seed-1 breaks on the noise-floor half. Described, not tested.
(b) **The confirmatory teacher-forcing test**: :func:`h3`. ``samebits.mechanism`` measures and writes
    ``<root>/data/mechanism/positions.parquet``; D, its CI, the floors and the verdicts come from the statistic
    functions of ``samebits.mechanism.aggregate``, each given this analysis's random stream for the claim. No
    Decision 11 exclusion applies, and the sign-flip p is descriptive: it is outside the Holm family.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from samebits.mechanism import aggregate as agg
from samebits.mechanism import records as mech

from .context import Analysis
from .design import (MAIN_SEED, NF_SEED, NF_SIZES, RUNTIMES, SIZE_BENCHES, SIZE_OF, SIZES, is_reference,
                     parse_config_id, reference_id, reference_of)
from .load import Row, Spec
from .records import DESCRIPTIVE, NOT_COMPUTABLE, NOT_RUN, record
from .stats import percentile_ci

Record = dict[str, Any]

CLASSES = ("malformed", "hallucinated_tool", "wrong_tool", "missing_call", "unneeded_call", "wrong_args",
           "non_decision")                       # in Decision 17's order: the first that applies
ALL_BENCHES = "all"
COMPOSITION_NOTE = (f"{DESCRIPTIVE}: every category counted (the failure composition is exempt from Decision 11), "
                    "so totals can differ from the flips")


def failure_class(r: Row) -> str:
    """The class of a broken episode. A flag that is null (not defined for the item) does not apply.

    "Wrong tool" is counted only where a tool is needed: a call on a no-tool item, which scoring also flags
    ``wrong_tool``, is an *unneeded* call (Decision 16, Scope).
    """
    if r["malformed"]:
        return "malformed"
    if r["hallucinated_tool"]:
        return "hallucinated_tool"
    if r["wrong_tool"] and r["needs_tool"] is True:
        return "wrong_tool"
    if r["needs_tool"] is True and not r["called_tool"]:
        return "missing_call"
    if r["needs_tool"] is False and r["called_tool"]:
        return "unneeded_call"
    if r["arg_exact"] is False:
        return "wrong_args"
    return "non_decision"


def _breakdown(an: Analysis, stem: str, kind: str, specs: Sequence[Spec], benches: Sequence[str], size: str,
               bench: str, universe: Sequence[Spec] | None = None) -> list[Record]:
    """``specs``: the run that solved, then the run whose breaks are classified. One claim: its counts and shares
    come from the same resamples."""
    paired = an.items.pair(specs, benches, universe=universe)
    configs = tuple(dict.fromkeys(c for c, _ in reversed(specs)))
    common: dict[str, Any] = {"hypothesis": "H3", "size": size, "bench": bench, "configs": configs,
                              "n_items": paired.n, "n_dropped": paired.n_dropped}
    if paired.n == 0:
        return [record(f"{stem}/broke", f"{kind}_total", verdict=NOT_RUN, **common)]
    broke = paired.values[0] * (1 - paired.values[1])
    config, seed = specs[1]
    names = [failure_class(an.items.cell(config, b, seed)[item]) if broke[i] else None
             for i, (b, _, item) in enumerate(paired.keys)]
    flags = np.array([[float(n == c) for n in names] for c in CLASSES])
    boot = an.boot(stem, np.vstack([flags, broke]), paired.strata)                        # (n_boot, classes + 1)
    total = int(broke.sum())
    common["verdict"] = COMPOSITION_NOTE
    out = [record(f"{stem}/broke", f"{kind}_total", estimate=total, **common)]
    resolved = bool(total) and bool(np.all(boot[:, -1] > 0))
    for i, name in enumerate(CLASSES):
        count = int(flags[i].sum())
        out.append(record(f"{stem}/{name}/count", f"{kind}_count", estimate=count, **common))
        out.append(record(f"{stem}/{name}/share", f"{kind}_share", estimate=count / total if total else None,
                          ci=percentile_ci(boot[:, i] / boot[:, -1]) if resolved else None, **common))
    return out


def composition_records(an: Analysis) -> list[Record]:
    out: list[Record] = []
    for config in an.items.configs():
        if is_reference(config):
            continue
        size = parse_config_id(config)[0]
        specs = [(reference_of(config), MAIN_SEED), (config, MAIN_SEED)]
        benches = an.items.benches(config)
        for bench, members in [(b, [b]) for b in benches] + ([(ALL_BENCHES, benches)] if benches else []):
            out += _breakdown(an, f"H3/composition/{config}/{bench}", "h3_broken", specs, members, size, bench)
    for size in NF_SIZES:
        for runtime in RUNTIMES:
            ref = reference_id(size, runtime)
            specs = [(ref, MAIN_SEED), (ref, NF_SEED)]
            planned = list(SIZE_BENCHES[size])
            for bench, members in [(b, [b]) for b in planned] + [(ALL_BENCHES, planned)]:
                out += _breakdown(an, f"H3/composition_baseline/{ref}/{bench}", "h3_baseline_broken", specs, members,
                                  size, bench, universe=[(ref, NF_SEED)])
    return out


# ------------------------------------------------------------------ (b) teacher forcing
POSITIONS_RELPATH = "data/mechanism/positions.parquet"
VALUES = ("flip", "kl")                                   # the verdict reads flips; KL is secondary


def h3(an: Analysis, root: str | Path | None = None) -> list[Record]:
    """The claims of Decision 17's teacher-forcing test from ``<root>/data/mechanism/positions.parquet``. Without
    that file (or without a comparison in it) the claims are written as "not run"."""
    columns, meta = None, {}
    if root is not None and (Path(root) / POSITIONS_RELPATH).is_file():
        columns, meta = mech.read(Path(root))
    configs = {(c, SIZE_OF[model], runtime): (quant, ref) for c, model, runtime, ref, quant in mech.comparisons()}
    dropped = {(c["comparison"], c["size"], c["runtime"]): len(c["dropped"]) for c in meta.get("comparisons", [])}

    def rows(comparison: str, size: str, runtime: str):
        if columns is None:
            return None
        got = agg.select(columns, comparison=comparison, size=size, runtime=runtime)
        return got if len(got["episode_id"]) else None

    def episodes(comparison: str, size: str, runtime: str, value: str = "flip") -> list:
        got = rows(comparison, size, runtime)
        return [] if got is None else agg.episodes(got, value)

    def benches(size: str) -> str:
        return "+".join(b for b in SIZE_BENCHES[size] if b != "statecarry")        # no prose in a StateCarry reply

    def claim(claim_id: str, kind: str, comparison: str, size: str, runtime: str, eps: list, result: dict,
              **fields: Any) -> Record:
        common: dict[str, Any] = {"hypothesis": "H3", "size": size, "bench": benches(size),
                                  "configs": configs[(comparison, size, runtime)], "n_items": result["n_episodes"],
                                  "n_dropped": dropped.get((comparison, size, runtime)),
                                  "estimate": result["estimate"], "ci": result["ci"],
                                  "verdict": DESCRIPTIVE if eps else NOT_RUN}
        return record(claim_id, kind, **{**common, **fields})

    def excess(claim_id: str, eps: list) -> dict:
        return agg.excess(eps, an.rng(claim_id), n_boot=an.n_boot, n_perm=an.n_perm)

    out: list[Record] = []
    # noise floors: reference against reference (2B, 4B); the 9B takes the larger of the two for the same runtime
    floors: dict[tuple[str, str], float | None] = {}
    for size in NF_SIZES:
        for runtime in RUNTIMES:
            cid = f"H3/placebo/{size}/{runtime}"
            eps = episodes("placebo", size, runtime)
            result = excess(cid, eps)
            floors[(size, runtime)] = agg.floor_of(result)
            out.append(claim(cid, "noise_floor_teacher_forcing", "placebo", size, runtime, eps, result,
                             floor=floors[(size, runtime)]))
    for runtime in RUNTIMES:
        value = agg.floor_for("9B", runtime, floors)
        out.append(record(f"H3/placebo/9B/{runtime}", "noise_floor_teacher_forcing", hypothesis="H3",
                          size="9B", bench=benches("9B"),
                          configs=[c for s in NF_SIZES for c in configs[("placebo", s, runtime)]], floor=value,
                          verdict=DESCRIPTIVE if value is not None else NOT_RUN))

    # the verdicts: matched pair, on flips
    primary: dict[tuple[str, str], dict] = {}
    sizes: dict[str, str] = {}
    for size in SIZES:
        cells: dict[str, str] = {}
        for runtime in RUNTIMES:
            cid = f"H3/matched/{size}/{runtime}"
            eps = episodes("matched", size, runtime)
            result = primary[(size, runtime)] = excess(cid, eps)
            floor = agg.floor_for(size, runtime, floors)
            cells[runtime] = agg.cell_verdict(result, floor) if eps else NOT_RUN
            out.append(claim(cid, "teacher_forcing_excess_flip", "matched", size, runtime, eps, result,
                             p=result["p"], floor=floor, verdict=cells[runtime]))
            for name in ("decision_mean", "matched_prose_mean", "prose_mean"):
                part = {**result, "estimate": result.get(name), "ci": None}
                out.append(claim(f"{cid}/{name}", f"teacher_forcing_{name}", "matched", size, runtime, eps, part))
        sizes[size] = (NOT_RUN if set(cells.values()) == {NOT_RUN}
                       else agg.size_verdict({r: NOT_COMPUTABLE if v == NOT_RUN else v for r, v in cells.items()}))
        out.append(record(f"H3/{size}", "size_verdict", hypothesis="H3", size=size, bench=benches(size),
                          estimate=sum(v == agg.SUPPORTED for v in cells.values()), verdict=sizes[size]))
    # a size that cannot be computed counts as not supported (Decision 16, Scope); with no replay at all there is
    # nothing to judge, and the headline says so
    overall = (NOT_RUN if set(sizes.values()) == {NOT_RUN}
               else agg.overall_verdict({s: v if v == agg.SUPPORTED else agg.NOT_SUPPORTED for s, v in sizes.items()}))
    out.append(record("H3", "headline", hypothesis="H3", estimate=sum(v == agg.SUPPORTED for v in sizes.values()),
                      verdict=overall))

    # secondary: nothing below decides anything
    for size in SIZES:
        for runtime in RUNTIMES:
            for value in VALUES:
                eps = episodes("matched", size, runtime, value)
                result = primary[(size, runtime)]
                if value == "kl":
                    stem = f"H3/kl/{size}/{runtime}"
                    result = excess(stem, eps)
                    out.append(claim(stem, "teacher_forcing_excess_kl", "matched", size, runtime, eps, result))
                for b in result.get("bins", []):                     # the per-bin table, bins merged as for D
                    label = f"{b['lo']:g}-{'inf' if b['hi'] is None else format(b['hi'], 'g')}"
                    for side, count in (("decision", b["n_decision"]), ("prose", b["n_prose"])):
                        out.append(claim(f"H3/bin/{value}/{size}/{runtime}/{label}/{side}", f"h3_bin_{side}_{value}",
                                         "matched", size, runtime, eps,
                                         {"n_episodes": count, "estimate": b[side], "ci": None}))
                cid = f"H3/class_rate/{value}/{size}/{runtime}"
                rates = agg.class_rates(eps, an.rng(cid), n_boot=an.n_boot)
                for name, got in rates.items():
                    out.append(claim(f"{cid}/{name}", f"h3_class_rate_{value}", "matched", size, runtime, eps,
                                     {"n_episodes": got["n_episodes"], "estimate": got["mean"], "ci": got["ci"]}))
        cid = f"H3/mlx_minus_gguf/{size}"
        a, b = (episodes("matched", size, r) for r in ("mlx", "gguf"))
        result = agg.difference(a, b, an.rng(cid), n_boot=an.n_boot)
        out.append(record(cid, "teacher_forcing_excess_flip_difference", hypothesis="H3", size=size,
                          bench=benches(size),
                          configs=[*configs[("matched", size, "mlx")], *configs[("matched", size, "gguf")]],
                          n_items=result["n_episodes_total"], estimate=result["estimate"], ci=result["ci"],
                          verdict=DESCRIPTIVE if result["estimate"] is not None else NOT_RUN))
    for comparison, size, runtime in sorted(configs):
        if comparison == "calibrated":
            for value in VALUES:
                cid = f"H3/calibrated/{value}/{size}/{runtime}"
                eps = episodes(comparison, size, runtime, value)
                result = excess(cid, eps)
                out.append(claim(cid, f"teacher_forcing_excess_{value}", comparison, size, runtime, eps, result,
                                 floor=floors.get((size, runtime)) if value == "flip" else None))
        got = rows(comparison, size, runtime)
        shares = {"positions": 0} if got is None else agg.fractions(got)
        for name in ("ref_ties", "q_ties", "floored_support"):
            out.append(record(f"H3/fractions/{comparison}/{size}/{runtime}/{name}", f"h3_fraction_{name}",
                              hypothesis="H3", size=size, bench=benches(size),
                              configs=configs[(comparison, size, runtime)], n_items=shares["positions"],
                              estimate=shares.get(name), verdict=DESCRIPTIVE if got is not None else NOT_RUN))
    return out
