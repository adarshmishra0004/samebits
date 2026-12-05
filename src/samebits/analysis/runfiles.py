"""What ``items.parquet`` does not hold, read from the runs' saved results (``<root>/runs/<run_id>/results.jsonl``),
and the two descriptive records built on it. Neither is in the Holm family and neither carries a verdict.

* **tau2 step limit** (Decision 20): for every config, the share of its conversations that ended at the step limit
  (the benchmark's ``termination_reason``).
* **StateCarry failure types** (Decision 19): for every config, how many wrong arguments the benchmark labelled
  *superseded*, *other record*, *near miss* or *other* (one episode has up to three), how many episodes
  *looked up again* (the requested action was not called and the record's lookup tool was), and how many are an
  *other failure*: every other failed episode without a labelled argument.

Run seed 0 only. Both describe how a config fails, so **no Decision 11 exclusion applies** (Decision 16, Scope:
"Default", amended 2026-12-04): every category and every context length is counted. A run without a results file,
or a result that does not record the figure (StateCarry version 1 labels no argument), is "not recorded". A results
file that disagrees with ``items.parquet`` is refused: it changed after scoring.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from samebits.bench.statecarry2.scenarios import SCENARIOS
from samebits.bench.statecarry2.scoring import FAILURE_TYPES

from .context import Analysis
from .design import MAIN_SEED, parse_config_id
from .load import RESULTS_RELPATH, Items, LoadError, Paired
from .records import DESCRIPTIVE, NOT_COMPUTABLE, NOT_RECORDED, record

Record = dict[str, Any]
Results = dict[str, "dict[str, dict[str, Any]] | None"]      # run id -> {item id: its result line}; None: no file

FILE_BENCHES = ("tau2", "statecarry")
STEP_LIMIT = "max_steps"                                      # tau2's TerminationReason.MAX_STEPS
LOOKED_UP_AGAIN = "looked_up_again"
OTHER_FAILURE = "other_failure"
FAILURE_KINDS = (*FAILURE_TYPES, LOOKED_UP_AGAIN, OTHER_FAILURE)


def _parse(blob: bytes, where: str) -> dict[str, dict[str, Any]]:
    lines: dict[str, dict[str, Any]] = {}
    for number, text in enumerate(blob.decode("utf-8").splitlines(), start=1):
        if not text.strip():
            continue
        try:
            line = json.loads(text)
            item = str(line["item_id"])
        except (ValueError, KeyError, TypeError) as e:
            raise LoadError(f"{where}:{number}: not a results line ({type(e).__name__})") from e
        if item in lines:
            raise LoadError(f"{where}:{number}: item {item} appears twice")
        lines[item] = line
    return lines


def read_results(root: str | Path, items: Items) -> tuple[Results, list[dict[str, str]]]:
    """The results of every seed-0 tau2 and StateCarry run that ``items`` names, and the input entries of the files
    read. The lines and the sha256 of a file come from one read."""
    runs: dict[str, list[dict]] = {}
    for r in items.rows:
        if r["bench"] in FILE_BENCHES and r["seed"] == MAIN_SEED:
            runs.setdefault(r["run_id"], []).append(r)
    results: Results = {}
    inputs = []
    for run_id in sorted(runs):
        if run_id in ("", ".", "..") or Path(run_id).name != run_id:
            raise LoadError(f"run id {run_id!r} is not a folder name")
        relpath = RESULTS_RELPATH.format(run_id=run_id)
        path = Path(root) / relpath
        if not path.is_file():
            results[run_id] = None
            continue
        blob = path.read_bytes()
        lines = _parse(blob, relpath)
        scored = {r["item_id"]: bool(r["success"]) for r in runs[run_id]}
        if {i: bool(line.get("success")) for i, line in lines.items()} != scored:
            raise LoadError(f"{relpath} does not match items.parquet (items or outcomes differ); it changed after "
                            "scoring (run: samebits score)")
        results[run_id] = lines
        inputs.append({"path": relpath, "sha256": hashlib.sha256(blob).hexdigest()})
    return results, inputs


# ------------------------------------------------------------------ one episode
def hit_step_limit(line: dict[str, Any]) -> bool | None:
    reason = (line.get("meta") or {}).get("termination_reason")
    return None if reason is None else reason == STEP_LIMIT


def failure_counts(line: dict[str, Any]) -> dict[str, int] | None:
    """{kind: count} of one StateCarry episode, or None if its result does not label failures."""
    official = line.get("official")
    if not isinstance(official, dict) or "arg_failures" not in official:
        return None
    try:
        scenario = SCENARIOS[line["expected"]["raw"]["scenario"]]
        labels = list(official["arg_failures"].values())
        called = [c["name"] for c in official["called"]]
        named = bool(official["name_ok"])
        failed = not line["success"]
    except (KeyError, TypeError, AttributeError) as e:
        raise LoadError(f"StateCarry result {line.get('item_id')}: lacks {e}") from e
    unknown = sorted(set(map(str, labels)) - set(FAILURE_TYPES))
    if unknown:
        raise LoadError(f"StateCarry result {line.get('item_id')}: unknown failure type {unknown}")
    counts = {kind: labels.count(kind) for kind in FAILURE_TYPES}
    counts[LOOKED_UP_AGAIN] = int(not named and scenario.lookup in called)
    counts[OTHER_FAILURE] = int(failed and not labels and not counts[LOOKED_UP_AGAIN])
    return counts


# ------------------------------------------------------------------ the records
def _episodes(an: Analysis, config: str, bench: str, figure: Callable[[dict], Any]
              ) -> tuple[Paired, list[Any], np.ndarray]:
    """All of the config's items (no Decision 11 exclusion), the figure of each, and which have one."""
    paired = an.items.pair([(config, MAIN_SEED)], [bench])
    cell = an.items.cell(config, bench, MAIN_SEED)
    got = []
    for _, _, item in paired.keys:
        lines = an.results.get(cell[item]["run_id"])
        got.append(None if lines is None else figure(lines[item]))
    return paired, got, np.array([g is not None for g in got], dtype=bool)


def _why(paired: Paired, known: np.ndarray) -> str | None:
    if paired.n == 0:
        return NOT_COMPUTABLE
    return None if known.any() else NOT_RECORDED


def _configs(an: Analysis, bench: str) -> list[str]:
    return [c for c in an.items.configs() if an.items.cell(c, bench, MAIN_SEED)]


def step_limit_records(an: Analysis) -> list[Record]:
    out = []
    for config in _configs(an, "tau2"):
        cid = f"tau2_step_limit/{config}"
        paired, got, known = _episodes(an, config, "tau2", hit_step_limit)
        why = _why(paired, known)
        estimate, ci = None, None
        if why is None:
            values = np.array([float(g) for g in got if g is not None])
            estimate, ci = an.mean_ci(cid, values, paired.strata[known])
        out.append(record(cid, "tau2_step_limit_share", size=parse_config_id(config)[0], bench="tau2",
                          configs=(config,), n_items=int(known.sum()), n_dropped=int((~known).sum()),
                          estimate=estimate, ci=ci, verdict=why or DESCRIPTIVE))
    return out


def failure_type_records(an: Analysis) -> list[Record]:
    out = []
    for config in _configs(an, "statecarry"):
        paired, got, known = _episodes(an, config, "statecarry", failure_counts)
        why = _why(paired, known)
        for kind in FAILURE_KINDS:
            total = None if why else sum(g[kind] for g in got if g is not None)
            out.append(record(f"statecarry_failures/{config}/{kind}", "statecarry_failure_count",
                              size=parse_config_id(config)[0], bench="statecarry", configs=(config,),
                              n_items=int(known.sum()), n_dropped=int((~known).sum()), estimate=total,
                              verdict=why or DESCRIPTIVE))
    return out
