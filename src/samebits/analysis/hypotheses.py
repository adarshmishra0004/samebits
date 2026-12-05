"""H1, H2 and the 12-test Holm family, H4, H5 and H0-runtime (PREREGISTRATION Decision 16). H3 is in :mod:`.h3`.

The per-item **format effect** is (ref_MLX - q_MLX) - (ref_GGUF - q_GGUF): positive means MLX lost more.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .context import Analysis
from .design import (ALPHA, BUCKET_TOKENS, CALIBRATED, H0_SIZES, H1_MIN_BENCHES, H1_MIN_SIZES, H2_BENCHES, H2_SIZES,
                     H4_DROPPED_BUCKET, H5_BENCHES, H5_BUCKETS, HOLM_FAMILY, MAIN_SEED, MATCHED, RUNTIMES, SIZE_BENCHES, SIZES, config_id,
                     pair_configs, reference_id)
from .load import Paired
from .records import (DESCRIPTIVE, DOES_NOT_HOLD, HOLDS, NOT_APPLICABLE, NOT_COMPUTABLE, NOT_RUN, NOT_RUN_ANY, NOT_RUN_EXCLUDED,
                      NOT_SUPPORTED, SUPPORTED, record)
from .stats import bootstrap_means, excludes_zero, holm, percentile_ci, signflip_p

Record = dict[str, Any]


def format_effect(values: np.ndarray) -> np.ndarray:
    """``values`` rows in the order of :func:`.design.pair_configs`: refM, qM, refG, qG."""
    ref_m, q_m, ref_g, q_g = values[:4]
    return (ref_m - q_m) - (ref_g - q_g)


def pair_format(an: Analysis, size: str, bench: str, quants: dict[str, str], apply_exclusions: bool = True,
                categories: tuple[str, ...] | None = None) -> tuple[tuple[str, ...], Paired, bool]:
    """The four configs of a format contrast paired on their common items. Also says whether exclusions left nothing."""
    configs = pair_configs(size, quants)
    specs = [(c, MAIN_SEED) for c in configs]
    in_scope = (lambda b, c: True) if categories is None else (lambda b, c: c in categories)
    excl = an.keep(size, apply_exclusions)
    paired = an.items.pair(specs, [bench], keep=lambda b, c: in_scope(b, c) and excl(b, c))
    emptied = paired.n == 0 and an.items.pair(specs, [bench], keep=in_scope).n > 0
    return configs, paired, emptied


# ------------------------------------------------------------------ H1, H2 and Holm
def _h1_cell(an: Analysis, size: str, bench: str) -> Record:
    cid = f"H1/{size}/{bench}"
    configs, paired, emptied = pair_format(an, size, bench, MATCHED)
    rec = record(cid, "format_effect", hypothesis="H1", size=size, bench=bench, configs=configs, n_items=paired.n,
                 n_dropped=paired.n_dropped, floor=an.floors.format.get((size, bench)))
    if paired.n == 0:
        rec["verdict"] = NOT_RUN_EXCLUDED if emptied else NOT_RUN
        return rec
    d = format_effect(paired.values)
    rng = an.rng(cid)
    rec["estimate"] = float(d.mean())
    rec["ci"] = list(percentile_ci(bootstrap_means(d, paired.strata, an.n_boot, rng)))
    rec["p"] = signflip_p(d, an.n_perm, rng)
    return rec


def _h2_cell(an: Analysis, size: str, bench: str) -> tuple[Record, list[Record], float | None]:
    """The interaction record, its companions (e_plain, e_cal, margin) and the margin's upper CI bound.

    All four come from one resampling of the items the six configs share.
    """
    cid = f"H2/{size}/{bench}"
    plain = pair_configs(size, MATCHED)
    cal = pair_configs(size, CALIBRATED)
    configs = (*plain, cal[1], cal[3])                       # refM, q32, refG, qKM, dwq, imat
    specs = [(c, MAIN_SEED) for c in configs]
    paired = an.items.pair(specs, [bench], keep=an.keep(size))
    emptied = paired.n == 0 and an.items.pair(specs, [bench]).n > 0
    common: dict[str, Any] = {"hypothesis": "H2", "size": size, "bench": bench, "n_items": paired.n,
                              "n_dropped": paired.n_dropped}
    main = record(cid, "interaction", configs=configs, **common)
    extras = [record(f"{cid}/e_plain", "e_plain", configs=plain, **common),
              record(f"{cid}/e_cal", "e_cal", configs=cal, **common),
              record(f"{cid}/margin", "abs_e_cal_minus_half_e_plain", configs=configs, **common)]
    if paired.n == 0:
        main["verdict"] = NOT_RUN_EXCLUDED if emptied else NOT_RUN
        return main, extras, None
    v = paired.values
    e_plain = format_effect(v[:4])
    e_cal = format_effect(v[[0, 4, 2, 5]])
    interaction = e_plain - e_cal
    rng = an.rng(cid)
    boot = bootstrap_means(np.vstack([e_plain, e_cal, interaction]), paired.strata, an.n_boot, rng)
    margin = np.abs(boot[:, 1]) - 0.5 * boot[:, 0]
    main.update(estimate=float(interaction.mean()), ci=list(percentile_ci(boot[:, 2])),
                p=signflip_p(interaction, an.n_perm, rng))
    for rec, estimate, samples in ((extras[0], e_plain.mean(), boot[:, 0]), (extras[1], e_cal.mean(), boot[:, 1]),
                                   (extras[2], abs(e_cal.mean()) - 0.5 * e_plain.mean(), margin)):
        rec.update(estimate=float(estimate), ci=list(percentile_ci(samples)))
    return main, extras, percentile_ci(margin)[1]


def _roll_up(verdicts: list[str], passing: str, need: int, yes: str, no: str) -> str:
    """``yes`` if at least ``need`` units meet the criterion. A unit that was not run does not (its p counts as 1);
    one whose verdict cannot be computed yet leaves the roll-up open."""
    if all(v in NOT_RUN_ANY for v in verdicts):
        return NOT_RUN
    passed = sum(v == passing for v in verdicts)
    if passed >= need:
        return yes
    return NOT_COMPUTABLE if passed + sum(v == NOT_COMPUTABLE for v in verdicts) >= need else no


def h1_h2(an: Analysis) -> list[Record]:
    """H1 and H2 are judged together: their 12 p-values form one Holm family."""
    h1 = {(s, b): _h1_cell(an, s, b) for s in SIZES for b in SIZE_BENCHES[s]}
    h2 = {(s, b): _h2_cell(an, s, b) for s in H2_SIZES for b in H2_BENCHES}
    family = [*h1.values(), *(main for main, _, _ in h2.values())]
    assert len(family) == HOLM_FAMILY
    adjusted = holm({r["id"]: r["p"] for r in family}, m=HOLM_FAMILY)
    for r in family:
        r["p_holm"] = adjusted[r["id"]]

    for r in h1.values():
        if r["verdict"] is not None:
            continue
        if r["floor"] is None:
            r["verdict"] = NOT_COMPUTABLE
            continue
        ok = (r["estimate"] > 0 and excludes_zero(r["ci"]) and r["estimate"] > r["floor"] and r["p_holm"] < ALPHA)
        r["verdict"] = SUPPORTED if ok else NOT_SUPPORTED

    out: list[Record] = list(h1.values())
    sizes: list[Record] = []
    for size in SIZES:
        cells = [h1[(size, b)] for b in SIZE_BENCHES[size]]
        verdicts = [c["verdict"] for c in cells]
        sizes.append(record(f"H1/{size}", "size_verdict", hypothesis="H1", size=size,
                            estimate=verdicts.count(SUPPORTED), configs=pair_configs(size, MATCHED),
                            verdict=_roll_up(verdicts, SUPPORTED, H1_MIN_BENCHES, HOLDS, DOES_NOT_HOLD)))
    verdicts = [r["verdict"] for r in sizes]
    out += sizes
    out.append(record("H1", "headline", hypothesis="H1", estimate=verdicts.count(HOLDS),
                      verdict=_roll_up(verdicts, HOLDS, H1_MIN_SIZES, SUPPORTED, NOT_SUPPORTED)))

    for key, (main, extras, margin_upper) in h2.items():
        parent = h1[key]["verdict"]
        if main["verdict"] in NOT_RUN_ANY:
            pass                                             # reported as not run, whatever H1 says
        elif parent == NOT_COMPUTABLE:
            main["verdict"] = NOT_COMPUTABLE
        elif parent != SUPPORTED:
            main["verdict"] = NOT_APPLICABLE
        else:
            ok = excludes_zero(main["ci"]) and main["p_holm"] < ALPHA and margin_upper < 0
            main["verdict"] = SUPPORTED if ok else NOT_SUPPORTED
        out += [main, *extras]
    return out


# ------------------------------------------------------------------ H4
def slope_weights(x: np.ndarray) -> np.ndarray | None:
    """Weights w with mean(w * y) = the OLS slope of y on x. None if x does not vary."""
    centred = x - x.mean()
    sxx = float((centred ** 2).sum())
    return None if sxx <= 1e-12 else x.size * centred / sxx


FLOAT_ZERO = 1e-9       # a slope this small is 0: with these buckets any other value is above 0.001 in size


def _snap(values: np.ndarray) -> np.ndarray:
    """The slope's weights are not exact in floating point, so a resample whose slope is 0 comes out as +-1e-17, and
    an interval that ends at 0 would count as excluding it."""
    return np.where(np.abs(values) < FLOAT_ZERO, 0.0, values)


def _h4_slope(an: Analysis, claim_id: str, kind: str, size: str, buckets: tuple[str, ...] | None) -> Record:
    configs, paired, _ = pair_format(an, size, "statecarry", MATCHED, categories=buckets,
                                     apply_exclusions=False)                # the buckets are what is under test
    rec = record(claim_id, kind, hypothesis="H4", size=size, bench="statecarry", configs=configs, n_items=paired.n,
                 n_dropped=paired.n_dropped)
    x = np.array([np.log2(BUCKET_TOKENS[c]) for _, c, _ in paired.keys])
    w = slope_weights(x) if paired.n else None
    if w is None:
        rec["verdict"] = NOT_COMPUTABLE if paired.n else NOT_RUN
    else:
        z = w * format_effect(paired.values)
        boot = _snap(an.boot(claim_id, z, paired.strata))
        rec.update(estimate=float(_snap(z.mean())), ci=list(percentile_ci(boot)))
    return rec


def h4(an: Analysis) -> list[Record]:
    """OLS slope of the per-item format effect on log2(bucket tokens). Strata are the buckets, so x stays fixed
    in every resample and the slope is a weighted mean of the resampled effects.

    Beside each, the same slope without the 4k bucket (Decision 19): a descriptive record that decides nothing."""
    out = []
    later = tuple(b for b in BUCKET_TOKENS if b != H4_DROPPED_BUCKET)
    for size in SIZES:
        main = _h4_slope(an, f"H4/{size}", "slope_per_doubling", size, None)
        if main["verdict"] is None:
            main["verdict"] = SUPPORTED if main["estimate"] > 0 and excludes_zero(main["ci"]) else NOT_SUPPORTED
        extra = _h4_slope(an, f"H4/{size}/without_{H4_DROPPED_BUCKET}",
                          f"slope_per_doubling_without_{H4_DROPPED_BUCKET}", size, later)
        extra["verdict"] = extra["verdict"] or DESCRIPTIVE
        out += [main, extra]
    return out


# ------------------------------------------------------------------ H5
def h5(an: Analysis) -> list[Record]:
    """Damage at the matched pair on what every size shares, items paired across sizes."""
    configs = [c for size in SIZES for runtime in RUNTIMES
               for c in (reference_id(size, runtime), config_id(size, runtime, MATCHED[runtime]))]

    def in_scope(bench: str, category: str) -> bool:
        return bench != "statecarry" or category in H5_BUCKETS

    def keep(bench: str, category: str) -> bool:
        if not in_scope(bench, category):
            return False
        return all(category not in an.excluded(s, bench) for s in SIZES)       # excluded anywhere: dropped everywhere

    specs = [(c, MAIN_SEED) for c in configs]
    paired = an.items.pair(specs, H5_BENCHES, keep=keep)
    emptied = paired.n == 0 and an.items.pair(specs, H5_BENCHES, keep=in_scope).n > 0
    bench = "+".join(H5_BENCHES)
    missing = NOT_RUN_EXCLUDED if emptied else NOT_RUN
    row = {c: i for i, c in enumerate(configs)}
    out: list[Record] = []
    ordered, separate = True, True
    for runtime in RUNTIMES:
        damage = {}
        for size in SIZES:
            ref, q = reference_id(size, runtime), config_id(size, runtime, MATCHED[runtime])
            cid = f"H5/damage/{runtime}/{size}"
            damage[size] = paired.values[row[ref]] - paired.values[row[q]]
            estimate, ci = an.mean_ci(cid, damage[size], paired.strata)
            out.append(record(cid, "damage", hypothesis="H5", size=size, bench=bench, configs=(ref, q),
                              n_items=paired.n, n_dropped=paired.n_dropped, estimate=estimate, ci=ci,
                              verdict=None if paired.n else missing))
        cid = f"H5/diff_2B_9B/{runtime}"
        estimate, ci = an.mean_ci(cid, damage["2B"] - damage["9B"], paired.strata)
        out.append(record(cid, "damage_difference_2B_9B", hypothesis="H5", bench=bench,
                          configs=[c for c in configs if f"/{runtime}/" in c and "qwen35-4b" not in c],
                          n_items=paired.n, n_dropped=paired.n_dropped, estimate=estimate, ci=ci,
                          verdict=None if paired.n else missing))
        if paired.n:
            ordered &= bool(damage["2B"].sum() > damage["4B"].sum() > damage["9B"].sum())
            separate &= excludes_zero(ci)
    verdict = missing if not paired.n else (SUPPORTED if ordered and separate else NOT_SUPPORTED)
    out.append(record("H5", "headline", hypothesis="H5", bench=bench, configs=configs, n_items=paired.n,
                      n_dropped=paired.n_dropped, verdict=verdict))
    return out


# ------------------------------------------------------------------ H0-runtime
def h0_runtime(an: Analysis) -> list[Record]:
    """BF16 llama.cpp vs BF16 MLX: holds if the 95% CI of the difference lies within +- the single-config floor."""
    out = []
    for size in H0_SIZES:
        for bench in SIZE_BENCHES[size]:
            cid = f"H0-runtime/{size}/{bench}"
            configs = (reference_id(size, "mlx"), reference_id(size, "gguf"))
            specs = [(c, MAIN_SEED) for c in configs]
            paired = an.items.pair(specs, [bench], keep=an.keep(size))
            emptied = paired.n == 0 and an.items.pair(specs, [bench]).n > 0
            floor = an.floors.single.get((size, bench))
            estimate, ci = an.mean_ci(cid, paired.values[0] - paired.values[1], paired.strata)
            if paired.n == 0:
                verdict = NOT_RUN_EXCLUDED if emptied else NOT_RUN
            elif floor is None:
                verdict = NOT_COMPUTABLE
            else:
                verdict = HOLDS if -floor <= ci[0] and ci[1] <= floor else DOES_NOT_HOLD
            out.append(record(cid, "runtime_difference_mlx_minus_gguf", hypothesis="H0-runtime", size=size,
                              bench=bench, configs=configs, n_items=paired.n, n_dropped=paired.n_dropped,
                              estimate=estimate, ci=ci, floor=floor, verdict=verdict))
    return out
