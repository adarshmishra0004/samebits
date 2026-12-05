"""Null calibration of H1, H2, H4 and H5: how often their intervals cover the truth, and how often their tests and
verdicts fire, when no quantized config differs from its reference.

    .venv/bin/python -m samebits.analysis.calibrate --reps 4000 --workers 4 --work <scratch dir> --out docs/calibration.md

Each replication draws a synthetic study with :func:`.synth.null_effects` (the study's config ids, item lists,
categories and counts; every config succeeds with its reference's probability, so every effect is truly 0) and runs
the analysis code itself with the registered resample counts. Replication ``r`` draws its data with seed ``r`` and its
resamples with study seed ``1000000 + r``. Finished replications are kept in ``<work>/null-calibration.jsonl``, so an
interrupted run continues where it stopped; use an empty folder after any change to the code.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from . import design
from .context import Analysis
from .hypotheses import h1_h2, h4, h5
from .load import Items
from .records import HOLDS, SUPPORTED
from .stats import N_BOOT, N_PERM, excludes_zero
from .synth import Effects, generate, null_effects, study_cells, to_table

SEED_BASE = 1_000_000
RESULTS = "null-calibration.jsonl"
Z = 1.96                                       # a rate is flagged if it is further than this many MC errors off


def needed_cells() -> list:
    """The cells H1, H2, H4, H5 and the noise floors read: the matched and calibrated pairs and the references."""
    used = {c for s in design.SIZES for c in design.pair_configs(s, design.MATCHED)}
    used |= {c for s in design.H2_SIZES for c in design.pair_configs(s, design.CALIBRATED)}
    return [cell for cell in study_cells() if cell[0] in used]


# ------------------------------------------------------------------ one replication
def replicate(rep: int, n_boot: int = N_BOOT, n_perm: int = N_PERM, cells: list | None = None,
              effects: Effects | None = None) -> dict[str, Any]:
    rows, _ = generate(effects or null_effects(), seed=rep, cells=cells if cells is not None else needed_cells())
    an = Analysis(Items.from_table(to_table(rows)), n_boot=n_boot, n_perm=n_perm, study_seed=SEED_BASE + rep)
    records = {r["id"]: r for r in [*h1_h2(an), *h4(an), *h5(an)]}
    out: dict[str, Any] = {"rep": rep, "hits": {}, "n": {}}
    hits: dict[str, bool] = out["hits"]

    def interval(group: str, r: dict) -> None:
        lo, hi = r["ci"]
        hits[f"{group}|{r['id']}|coverage"] = bool(lo <= 1e-12 and hi >= -1e-12)
        hits[f"{group}|{r['id']}|excludes0"] = bool(excludes_zero(r["ci"]))
        hits[f"{group}|{r['id']}|above0"] = bool(lo > 0)
        out["n"][r["id"]] = r["n_items"]

    for r in records.values():
        if r["ci"] is None:
            continue
        kind = r["kind"]
        if kind == "format_effect":
            group = "H1 format effect"
        elif kind == "interaction":
            group = "H2 interaction"
        elif kind in ("e_plain", "e_cal"):
            group = "H2 companions"
        elif kind == "slope_per_doubling":
            group = "H4 slope"
        elif kind.startswith("slope_per_doubling_without"):
            group = "H4 slope without 4k"
        elif kind == "damage":
            group = "H5 damage"
        elif kind == "damage_difference_2B_9B":
            group = "H5 damage 2B - 9B"
        else:
            continue                          # the H2 margin: |x| - y/2 sits on a kink at 0, so it has no coverage
        interval(group, r)
        if r["p"] is not None:
            hits[f"{group}|{r['id']}|p<0.05"] = r["p"] < 0.05

    family = [r for r in records.values() if r["p_holm"] is not None]
    hits["verdicts|any of the 12 core tests: Holm p<0.05|rate"] = any(r["p_holm"] < 0.05 for r in family)
    for r in records.values():
        if r["kind"] == "format_effect" and r["hypothesis"] == "H1":
            hits[f"verdicts|{r['id']} supported|rate"] = r["verdict"] == SUPPORTED
        elif r["kind"] == "interaction":
            hits[f"verdicts|{r['id']} supported|rate"] = r["verdict"] == SUPPORTED
            margin = records[r["id"] + "/margin"]["ci"]
            hits[f"verdicts|{r['id']} margin upper bound < 0|rate"] = bool(margin is not None and margin[1] < 0)
        elif r["kind"] == "slope_per_doubling":
            hits[f"verdicts|{r['id']} supported|rate"] = r["verdict"] == SUPPORTED
    for size in design.SIZES:
        hits[f"verdicts|H1 holds at {size}|rate"] = records[f"H1/{size}"]["verdict"] == HOLDS
    hits["verdicts|H1 headline supported|rate"] = records["H1"]["verdict"] == SUPPORTED
    hits["verdicts|H5 headline supported|rate"] = records["H5"]["verdict"] == SUPPORTED
    return out


# ------------------------------------------------------------------ the run
_CELLS: list = []


def _start() -> None:
    _CELLS.extend(needed_cells())


def _one(job: tuple[int, int, int]) -> tuple[dict[str, Any], float]:
    began = time.process_time()
    got = replicate(job[0], job[1], job[2], cells=_CELLS)
    return got, time.process_time() - began


def run(work: Path, reps: int, workers: int, n_boot: int = N_BOOT, n_perm: int = N_PERM) -> list[dict[str, Any]]:
    work.mkdir(parents=True, exist_ok=True)
    path = work / RESULTS
    done: dict[int, dict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                got = json.loads(line)
            except ValueError:
                continue                                    # a line cut off by an interruption
            if (got["n_boot"], got["n_perm"]) != (n_boot, n_perm):
                raise SystemExit(f"{path} holds replications with other resample counts; use an empty folder")
            done[got["rep"]] = got
    jobs = [(r, n_boot, n_perm) for r in range(reps) if r not in done]
    if jobs:
        with path.open("a", encoding="utf-8") as f, get_context("spawn").Pool(workers, initializer=_start) as pool:
            f.write("\n")                                    # never append to a cut-off line
            for count, (got, cpu) in enumerate(pool.imap_unordered(_one, jobs, chunksize=4), start=1):
                got.update(n_boot=n_boot, n_perm=n_perm, cpu_s=round(cpu, 3))
                f.write(json.dumps(got, sort_keys=True) + "\n")
                f.flush()
                done[got["rep"]] = got
                if count % 250 == 0:
                    print(f"{count}/{len(jobs)} replications", flush=True)
    return [done[r] for r in range(reps)]


# ------------------------------------------------------------------ the report
def nominal(column: str) -> float | None:
    return {"coverage": 0.95, "excludes0": 0.05, "above0": 0.025, "p<0.05": 0.05}.get(column)


def _cell(values: np.ndarray, target: float | None) -> str:
    """``values``: one number per replication (a flag, or the share of a group's cells that fired)."""
    rate = float(values.mean())
    if target is None:
        return f"{rate:.4f}"
    # the error a rate at its nominal level would have; for a pooled group the replications' own spread, since the
    # cells of one replication share their data
    n = len(values)
    flags = np.all((values == 0) | (values == 1))
    se = math.sqrt(target * (1 - target) / n) if flags else float(values.std(ddof=1) / math.sqrt(n))
    mark = "" if abs(rate - target) <= Z * se else (" ▲" if rate > target else " ▼")
    return f"{rate:.4f} ± {se:.4f}{mark}"


def report(results: list[dict[str, Any]], workers: int) -> str:
    reps = len(results)
    keys = list(results[0]["hits"])
    flag = {k: np.array([float(r["hits"].get(k, False)) for r in results]) for k in keys}
    columns = ("coverage", "excludes0", "above0", "p<0.05")
    groups: dict[str, list[str]] = {}
    for k in keys:
        group, cid, _ = k.split("|")
        if group != "verdicts" and cid not in groups.setdefault(group, []):
            groups[group].append(cid)

    def row(label: str, group: str, ids: list[str], extra: str) -> str:
        cells = []
        for column in columns:
            names = [f"{group}|{i}|{column}" for i in ids]
            if names[0] not in flag:
                cells.append("–")
                continue
            cells.append(_cell(np.mean([flag[n] for n in names], axis=0), nominal(column)))
        return f"| {label} | {extra} | " + " | ".join(cells) + " |"

    def items(ids: list[str]) -> str:
        means = [float(np.mean([r["n"][i] for r in results])) for i in ids]
        lo, hi = min(means), max(means)
        return f"{lo:.0f}" if f"{lo:.0f}" == f"{hi:.0f}" else f"{lo:.0f}–{hi:.0f}"

    head = ["| claim | items | CI covers 0 (0.95) | CI excludes 0 (0.05) | CI above 0 (0.025) | permutation p < 0.05 (0.05) |",
            "|---|---|---|---|---|---|"]
    pooled = [row(f"{g} ({len(ids)} cells)", g, ids, items(ids)) for g, ids in groups.items()]
    single = [row(f"`{i}`", g, [i], items([i])) for g, ids in groups.items() for i in ids]
    verdicts = ["| verdict or condition | rate |", "|---|---|"]
    for k in keys:
        group, label, _ = k.split("|")
        if group == "verdicts":
            target = 0.05 if label.startswith("any of the 12") else (0.025 if label.startswith("H4/") else None)
            text = _cell(flag[k], target) if target else f"{flag[k].mean():.4f} ({int(flag[k].sum())} of {reps})"
            verdicts.append(f"| {label} | {text} |")
    cpu = sum(r["cpu_s"] for r in results) / 60
    se = lambda p: math.sqrt(p * (1 - p) / reps)
    n_boot, n_perm = results[0]["n_boot"], results[0]["n_perm"]
    return "\n".join([
        "# Null calibration of H1, H2, H4 and H5",
        "",
        "Written by `samebits.analysis.calibrate`; do not edit by hand. Synthetic data only: no study result enters.",
        "",
        "```bash",
        f".venv/bin/python -m samebits.analysis.calibrate --reps {reps} --workers {workers} --work <empty scratch dir> "
        "--out docs/calibration.md",
        "```",
        "",
        f"- **Replications:** {reps}, each with {n_boot:,} bootstrap resamples and {n_perm:,} permutations "
        f"(the registered counts). CPU time: {cpu:.0f} minutes.",
        "- **Data:** `synth.null_effects()`: the study's config ids, item lists, categories and counts, with no "
        "quantization damage at all, so every effect is truly 0. A config shares each item's random draw with the "
        f"others with probability {Effects().common_random} (the common random numbers of Decision 9). Two BFCL "
        "categories are planted outside Decision 11's band, so the pooled BFCL cells hold fewer than 216 items.",
        f"- **Monte Carlo error** (one standard error): {se(0.95):.4f} at a rate of 0.95 or 0.05, {se(0.025):.4f} at "
        "0.025. For a group of cells it is the spread over replications of the share of cells.",
        f"- **▲ / ▼:** above or below the nominal value by more than {Z} standard errors. About 1 in 20 such "
        "comparisons is marked by chance alone, and the permutation test and the percentile interval are discrete "
        "here (most paired differences are 0).",
        "",
        "## By hypothesis",
        "",
        *head, *pooled,
        "",
        "## Verdicts",
        "",
        "H1 `supported` also needs the estimate above the noise floor and a Holm-adjusted p below 0.05, and H2 needs "
        "H1 first, so these rates have no nominal value of their own. The family-wise rate is bounded by 0.05, and "
        "H4 `supported` (slope above 0, CI excluding 0) has nominal 0.025.",
        "",
        *verdicts,
        "",
        "## By cell",
        "",
        *head, *single,
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="samebits.analysis.calibrate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--work", type=Path, required=True, help="a scratch folder for the finished replications")
    ap.add_argument("--out", type=Path, required=True, help="the markdown report")
    args = ap.parse_args(argv)
    results = run(args.work, args.reps, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report(results, args.workers), encoding="utf-8")
    print(f"wrote {args.out} ({len(results)} replications)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
