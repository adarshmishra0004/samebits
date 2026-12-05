"""Everything outside the 12 core tests: headline numbers, secondary contrasts, flips, pass^k, the decision-metric
table, per-category results, and the reference scores and floors behind them (Decision 16). The bit-width curves are
in :mod:`.curves`, the cost figures in :mod:`.cost`."""
from __future__ import annotations

from typing import Any, Callable, Sequence

from samebits.score import FORMAT_FAMILIES

from .context import Analysis
from .design import (DEFAULT_RECIPE, FP32HEAD, FP32HEAD_BASE, FP32HEAD_SIZE, H2_BENCHES, H2_SIZES, MAIN_SEED, MATCHED,
                     NF_SEED, NF_SIZES, RUNTIMES, SECOND_PAIR, SIZE_BENCHES, SIZES, config_id, is_reference, pair_configs,
                     parse_config_id, reference_id, reference_of)
from .hypotheses import format_effect, pair_format
from .load import Paired, Row
from .records import ALL_EXCLUDED, EXCLUDED, EXPLORATORY, KEPT, NOT_COMPUTABLE, record

Record = dict[str, Any]


def _cells(an: Analysis, seed: int = MAIN_SEED) -> list[tuple[str, str]]:
    """Every (config, bench) with rows, in a fixed order."""
    return [(c, b) for c in an.items.configs() for b in an.items.benches(c, seed)]


def _quant_cells(an: Analysis) -> list[tuple[str, str]]:
    return [(c, b) for c, b in _cells(an) if not is_reference(c)]


def _missing(an: Analysis, paired: Paired, specs: Sequence[tuple[str, int]], bench: str) -> str | None:
    """Why a comparison has no items."""
    if paired.n:
        return None
    return ALL_EXCLUDED if an.items.pair(specs, [bench]).n else NOT_COMPUTABLE


# ------------------------------------------------------------------ what gates the tests
def reference_score_records(an: Analysis) -> list[Record]:
    return [record(f"ref_score/{s}/{b}/{c}", "reference_score", size=s, bench=b,
                   configs=(reference_id(s, "gguf"), reference_id(s, "mlx")), n_items=r.n_items,
                   n_dropped=r.n_one_sided, estimate=r.score, verdict=EXCLUDED if r.excluded else KEPT)
            for (s, b, c), r in sorted(an.reference_scores.items())]


def floor_records(an: Analysis) -> list[Record]:
    """2B and 4B: estimate and ci are the placebo's, floor = max(|L|, |U|). Combined and 9B records carry the floor."""
    out = []
    floors = an.floors
    for (size, bench), p in sorted(floors.format_placebos.items()):
        out.append(record(f"floor/format/{size}/{bench}", "noise_floor_format", size=size, bench=bench,
                          configs=p.configs, n_items=p.n_items, n_dropped=p.n_dropped, estimate=p.mean, ci=p.ci,
                          floor=p.floor, verdict=None if p.n_items else (ALL_EXCLUDED if p.all_excluded else NOT_COMPUTABLE)))
    for (size, bench, runtime), p in sorted(floors.single_placebos.items()):
        out.append(record(f"floor/single/{size}/{bench}/{runtime}", "noise_floor_single_runtime", size=size,
                          bench=bench, configs=p.configs, n_items=p.n_items, n_dropped=p.n_dropped, estimate=p.mean,
                          ci=p.ci, floor=p.floor,
                          verdict=None if p.n_items else (ALL_EXCLUDED if p.all_excluded else NOT_COMPUTABLE)))
    for (size, bench), value in sorted(floors.single.items()):
        sources = NF_SIZES if size == "9B" else (size,)
        out.append(record(f"floor/single/{size}/{bench}", "noise_floor_single", size=size, bench=bench,
                          configs=[reference_id(s, r) for s in sources for r in RUNTIMES], floor=value,
                          verdict=None if value is not None else NOT_COMPUTABLE))
    for bench in SIZE_BENCHES["9B"]:
        value = floors.format[("9B", bench)]
        out.append(record(f"floor/format/9B/{bench}", "noise_floor_format", size="9B", bench=bench,
                          configs=[reference_id(s, r) for s in NF_SIZES for r in ("mlx", "gguf")], floor=value,
                          verdict=None if value is not None else NOT_COMPUTABLE))
    return out


# ------------------------------------------------------------------ scores, damage, retention, headline gap
def score_records(an: Analysis) -> list[Record]:
    out = []
    for config, bench in _cells(an):
        size = parse_config_id(config)[0]
        specs = [(config, MAIN_SEED)]
        for kind, column in (("score", "success"), ("strict_score", "strict_success")):
            cid = f"{kind}/{config}/{bench}"
            paired = an.items.pair(specs, [bench], keep=an.keep(size), value=lambda r: float(r[column]))
            estimate, ci = an.mean_ci(cid, paired.values[0], paired.strata)
            out.append(record(cid, kind, size=size, bench=bench, configs=(config,), n_items=paired.n,
                              n_dropped=paired.n_dropped, estimate=estimate, ci=ci,
                              verdict=_missing(an, paired, specs, bench)))
    return out


def damage_retention_records(an: Analysis) -> list[Record]:
    """damage = reference - quant; retention = mean(quant) / mean(reference), both within the same runtime."""
    out = []
    for config, bench in _quant_cells(an):
        size = parse_config_id(config)[0]
        ref = reference_of(config)
        specs = [(ref, MAIN_SEED), (config, MAIN_SEED)]
        paired = an.items.pair(specs, [bench], keep=an.keep(size))
        why = _missing(an, paired, specs, bench)
        _, runtime, quant = parse_config_id(config)
        label = why or (None if quant == MATCHED[runtime] else EXPLORATORY)    # only the matched pair is primary
        common: dict[str, Any] = {"size": size, "bench": bench, "configs": (config, ref), "n_items": paired.n,
                                  "n_dropped": paired.n_dropped, "verdict": label}
        cid = f"damage/{config}/{bench}"
        estimate, ci = an.mean_ci(cid, paired.values[0] - paired.values[1], paired.strata)
        out.append(record(cid, "damage", estimate=estimate, ci=ci, floor=an.floors.single.get((size, bench)), **common))
        cid = f"retention/{config}/{bench}"
        estimate, ci = an.ratio_ci(cid, paired.values[1], paired.values[0], paired.strata)
        out.append(record(cid, "agent_retention", estimate=estimate, ci=ci, **common))
    return out


def format_gap_records(core: Sequence[Record]) -> list[Record]:
    """format gap (pp) = 100 x the H1 estimate, from the same resamples."""
    def pp(x: float | None) -> float | None:
        return None if x is None else 100 * x

    return [record(f"format_gap_pp/{r['size']}/{r['bench']}", "format_gap_pp", hypothesis="H1", size=r["size"],
                   bench=r["bench"], configs=r["configs"], n_items=r["n_items"], n_dropped=r["n_dropped"],
                   estimate=pp(r["estimate"]), ci=None if r["ci"] is None else [100 * v for v in r["ci"]],
                   floor=pp(r["floor"]))
            for r in core if r["kind"] == "format_effect" and r["hypothesis"] == "H1"]


# ------------------------------------------------------------------ secondary contrasts
def contrast_records(an: Analysis) -> list[Record]:
    out = []
    plans = [("default_recipe", DEFAULT_RECIPE, [(s, b) for s in SIZES for b in SIZE_BENCHES[s]]),
             ("second_pair", SECOND_PAIR, [(s, b) for s in H2_SIZES for b in H2_BENCHES])]
    for name, quants, cells in plans:
        for size, bench in cells:
            cid = f"contrast/{name}/{size}/{bench}"
            configs, paired, emptied = pair_format(an, size, bench, quants)
            estimate, ci = an.mean_ci(cid, format_effect(paired.values), paired.strata)
            out.append(record(cid, "format_effect", size=size, bench=bench, configs=configs, n_items=paired.n,
                              n_dropped=paired.n_dropped, estimate=estimate, ci=ci,
                              floor=an.floors.format.get((size, bench)),
                              verdict=EXPLORATORY if paired.n else (ALL_EXCLUDED if emptied else NOT_COMPUTABLE)))
    size = FP32HEAD_SIZE
    head, base = config_id(size, "mlx", FP32HEAD), config_id(size, "mlx", FP32HEAD_BASE)
    for bench in H2_BENCHES:                                  # T4 runs BFCL and StateCarry
        cid = f"contrast/fp32head_minus_{FP32HEAD_BASE}/{size}/{bench}"
        specs = [(head, MAIN_SEED), (base, MAIN_SEED)]
        paired = an.items.pair(specs, [bench], keep=an.keep(size))
        estimate, ci = an.mean_ci(cid, paired.values[0] - paired.values[1], paired.strata)
        out.append(record(cid, "score_difference", size=size, bench=bench, configs=(head, base), n_items=paired.n,
                          n_dropped=paired.n_dropped, estimate=estimate, ci=ci,
                          floor=an.floors.single.get((size, bench)),
                          verdict=_missing(an, paired, specs, bench) or EXPLORATORY))
    return out


# ------------------------------------------------------------------ flips
def _flip_group(an: Analysis, group: str, paired: Paired, configs: Sequence[str], size: str, bench: str,
                why: str | None, rates: Sequence[str]) -> list[Record]:
    """``paired.values``: row 0 the run compared against, row 1 the compared run. ``group``: "" or "_baseline"."""
    before, after = paired.values[0], paired.values[1]
    broke = before * (1 - after)
    fixed = (1 - before) * after
    per_item = {"broke": broke, "fixed": fixed, "net": broke - fixed, "changed": broke + fixed}
    common: dict[str, Any] = {"size": size, "bench": bench, "configs": configs, "n_items": paired.n,
                              "n_dropped": paired.n_dropped, "verdict": why}
    stem = f"{configs[0]}/{bench}"
    out = [record(f"flips{group}/{stem}/{name}", f"flips{group}_count",
                  estimate=int(per_item[name].sum()) if paired.n else None, **common)
           for name in ("broke", "fixed", "net")]
    for name in rates:
        cid = f"flip_rate{group}/{stem}/{name}"
        estimate, ci = an.mean_ci(cid, per_item[name], paired.strata)
        out.append(record(cid, f"flip_rate{group}", estimate=estimate, ci=ci, **common))
    return out


def flip_records(an: Analysis) -> list[Record]:
    """broke = the reference solved it and the quant failed; fixed = the reverse; net = broke - fixed.

    The net rate of a quant is its damage record, so it is not repeated. The baseline is the same count between
    run seeds 0 and 1 of each 2B/4B reference, on the noise-floor half.
    """
    out = []
    for config, bench in _quant_cells(an):
        size = parse_config_id(config)[0]
        ref = reference_of(config)
        specs = [(ref, MAIN_SEED), (config, MAIN_SEED)]
        paired = an.items.pair(specs, [bench], keep=an.keep(size))
        out += _flip_group(an, "", paired, (config, ref), size, bench, _missing(an, paired, specs, bench),
                           ("broke", "fixed", "changed"))
    for size in NF_SIZES:
        for runtime in RUNTIMES:
            ref = reference_id(size, runtime)
            for bench in SIZE_BENCHES[size]:
                specs = [(ref, MAIN_SEED), (ref, NF_SEED)]
                paired = an.items.pair(specs, [bench], keep=an.keep(size), universe=[(ref, NF_SEED)])
                why = None if paired.n else (
                    ALL_EXCLUDED if an.items.pair(specs, [bench], universe=[(ref, NF_SEED)]).n else NOT_COMPUTABLE)
                out += _flip_group(an, "_baseline", paired, (ref,), size, bench, why,
                                   ("broke", "fixed", "net", "changed"))
    return out


# ------------------------------------------------------------------ tau2 pass^k
def passk_records(an: Analysis, scores: Sequence[Record]) -> list[Record]:
    """pass^1 for every config (the tau2 score, same resamples); pass^2 for the four references on the NF half."""
    out = [{**r, "id": f"pass1/{r['configs'][0]}", "kind": "pass1"}
           for r in scores if r["kind"] == "score" and r["bench"] == "tau2"]
    for size in NF_SIZES:
        for runtime in RUNTIMES:
            ref = reference_id(size, runtime)
            cid = f"pass2/{ref}"
            specs = [(ref, MAIN_SEED), (ref, NF_SEED)]
            half = [(ref, NF_SEED)]
            paired = an.items.pair(specs, ["tau2"], keep=an.keep(size), universe=half)
            why = None if paired.n else (
                ALL_EXCLUDED if an.items.pair(specs, ["tau2"], universe=half).n else NOT_COMPUTABLE)
            estimate, ci = an.mean_ci(cid, paired.values[0] * paired.values[1], paired.strata)
            out.append(record(cid, "pass2", size=size, bench="tau2", configs=(ref,), n_items=paired.n,
                              n_dropped=paired.n_dropped, estimate=estimate, ci=ci, verdict=why))
    return out


# ------------------------------------------------------------------ decision, format and process metrics
def _flag(column: str, negate: bool = False) -> Callable[[Row], float | None]:
    def value(r: Row) -> float | None:
        v = r[column]
        return None if v is None else float((not v) if negate else v)

    return value


def _needs(expected: bool) -> Callable[[Row], bool]:
    return lambda r: r["needs_tool"] is expected


def _has_kind(family: set[str]) -> Callable[[Row], float]:
    return lambda r: float(bool(family.intersection(r["malformed_kinds"] or ())))


# name -> (rate as reported, items it is defined on, relative drop: True/False = a higher rate is better/worse,
#          None = the registered list of success-oriented rates does not include it)
DECISION_METRICS: dict[str, tuple[Callable[[Row], float | None], Callable[[Row], bool] | None, bool | None]] = {
    "recall": (_flag("called_tool"), _needs(True), True),
    "abstention": (_flag("called_tool", negate=True), _needs(False), True),
    "wrong_tool": (_flag("wrong_tool"), _needs(True), False),
    "hallucinated_tool": (_flag("hallucinated_tool"), None, None),
    "arg_exact": (_flag("arg_exact"), None, True),
    "malformed": (_flag("malformed"), None, False),
}
# rates only: malformed calls by type (PLAN §3) and the process metrics
OTHER_METRICS: dict[str, Callable[[Row], float | None]] = {
    **{f"malformed_{name}": _has_kind(set(codes)) for name, codes in sorted(FORMAT_FAMILIES.items())},
    "loop": _flag("loop"),
    "turns": lambda r: None if r["n_turns"] is None else float(r["n_turns"]),
    "recovered": _flag("recovered"),
}


def _good(value: Callable[[Row], float | None], higher_is_better: bool) -> Callable[[Row], float | None]:
    if higher_is_better:
        return value
    return lambda r: None if (v := value(r)) is None else 1.0 - v


def decision_records(an: Analysis) -> list[Record]:
    """A rate per config and benchmark; for a quant also the relative drop (reference - quant) / reference of the
    success-oriented rate: recall, abstention, right tool, exact arguments, well formed. No Decision 11 exclusion."""
    out = []
    metrics = [(n, v, w) for n, (v, w, _) in DECISION_METRICS.items()] + [(n, v, None) for n, v in OTHER_METRICS.items()]
    for config, bench in _cells(an):
        size = parse_config_id(config)[0]
        for name, value, where in metrics:
            paired = an.items.pair([(config, MAIN_SEED)], [bench], value=value, where=where)
            if paired.n == 0:
                continue                                      # the metric is not defined on this benchmark
            cid = f"decision/{config}/{bench}/{name}"
            estimate, ci = an.mean_ci(cid, paired.values[0], paired.strata)
            out.append(record(cid, "decision_rate", size=size, bench=bench, configs=(config,), n_items=paired.n,
                              n_dropped=paired.n_dropped, estimate=estimate, ci=ci, verdict=EXPLORATORY))
        if is_reference(config):
            continue
        ref = reference_of(config)
        for name, (value, where, higher) in DECISION_METRICS.items():
            if higher is None:
                continue
            paired = an.items.pair([(ref, MAIN_SEED), (config, MAIN_SEED)], [bench], value=_good(value, higher),
                                   where=where)
            if paired.n == 0:
                continue
            cid = f"decision_drop/{config}/{bench}/{name}"
            estimate, ci = an.ratio_ci(cid, paired.values[1], paired.values[0], paired.strata,
                                       transform=lambda ratio: 1 - ratio)
            out.append(record(cid, "decision_relative_drop", size=size, bench=bench, configs=(config, ref),
                              n_items=paired.n, n_dropped=paired.n_dropped, estimate=estimate, ci=ci,
                              verdict=EXPLORATORY))
    return out


# ------------------------------------------------------------------ per category
def category_records(an: Analysis) -> list[Record]:
    """Every category, including those Decision 11 leaves out of the pooled numbers."""
    out = []
    for config, bench in _cells(an):
        size = parse_config_id(config)[0]
        for category in an.items.categories(config, bench):
            only = lambda b, c: c == category
            cid = f"category_score/{config}/{bench}/{category}"
            paired = an.items.pair([(config, MAIN_SEED)], [bench], keep=only)
            estimate, ci = an.mean_ci(cid, paired.values[0], paired.strata)
            out.append(record(cid, "category_score", size=size, bench=bench, configs=(config,), n_items=paired.n,
                              n_dropped=paired.n_dropped, estimate=estimate, ci=ci, verdict=EXPLORATORY))
            if is_reference(config):
                continue
            ref = reference_of(config)
            cid = f"category_damage/{config}/{bench}/{category}"
            paired = an.items.pair([(ref, MAIN_SEED), (config, MAIN_SEED)], [bench], keep=only)
            estimate, ci = an.mean_ci(cid, paired.values[0] - paired.values[1], paired.strata)
            out.append(record(cid, "category_damage", size=size, bench=bench, configs=(config, ref), n_items=paired.n,
                              n_dropped=paired.n_dropped, estimate=estimate, ci=ci,
                              verdict=EXPLORATORY if paired.n else NOT_COMPUTABLE))
    for size in SIZES:
        configs = pair_configs(size, MATCHED)
        specs = [(c, MAIN_SEED) for c in configs]
        for bench in SIZE_BENCHES[size]:
            for category in sorted({c for config in configs for c in an.items.categories(config, bench)}):
                cid = f"category_format_effect/{size}/{bench}/{category}"
                paired = an.items.pair(specs, [bench], keep=lambda b, c: c == category)
                estimate, ci = an.mean_ci(cid, format_effect(paired.values), paired.strata)
                out.append(record(cid, "category_format_effect", size=size, bench=bench, configs=configs,
                                  n_items=paired.n, n_dropped=paired.n_dropped, estimate=estimate, ci=ci,
                                  verdict=EXPLORATORY if paired.n else NOT_COMPUTABLE))
    return out
