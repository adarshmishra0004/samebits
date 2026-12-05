"""Decision 19's level rule: which three consecutive levels the study uses, from the development run.

Only the six reference configs are read from ``data/items.parquet``; no other row can move the choice.

- Each (size, level) score pools the size's two references and both context lengths: 24 episodes.
- A triple qualifies if every size's mean score over its three levels is between 15% and 90%.
- Among the qualifying triples, the one whose mean over the three sizes is closest to 60% wins; a tie goes to the
  easier triple. If none qualifies, nothing is chosen and the ladder has to be revised.

All arithmetic is in exact fractions, so a tie is a tie.
"""
from __future__ import annotations

import collections
import hashlib
from fractions import Fraction
from pathlib import Path
from typing import Any

from samebits.bench import statecarry as v1

from .generate import DEV_BUCKETS, DEV_PER_LEVEL, LEVELS, TRIPLES

REFERENCES: dict[str, tuple[str, str]] = {
    "2B": ("qwen35-2b/gguf/BF16", "qwen35-2b/mlx/bf16"),
    "4B": ("qwen35-4b/gguf/BF16", "qwen35-4b/mlx/bf16"),
    "9B": ("qwen35-9b/gguf/Q8_0", "qwen35-9b/mlx/8bit"),
}
CONFIGS: tuple[str, ...] = tuple(c for pair in REFERENCES.values() for c in pair)
LOW, HIGH, AIM = Fraction(15, 100), Fraction(90, 100), Fraction(60, 100)
PER_CELL = 2 * len(DEV_BUCKETS) * DEV_PER_LEVEL             # 24 episodes per (size, level)
SEED = 0
NO_TRIPLE = 4                                               # exit code: the rule ran and no triple qualifies


def choose(scores: dict[str, dict[int, Fraction]]) -> dict[str, Any]:
    """``scores[size][level]`` -> every triple with its means, and the chosen one (None if none qualifies)."""
    rows = []
    for triple in TRIPLES:
        sizes = {size: sum((scores[size][lv] for lv in triple), Fraction(0)) / len(triple) for size in REFERENCES}
        mean = sum(sizes.values(), Fraction(0)) / len(sizes)
        rows.append({"levels": triple, "by_size": sizes, "mean": mean, "distance": abs(mean - AIM),
                     "qualifies": all(LOW <= v <= HIGH for v in sizes.values())})
    good = [r for r in rows if r["qualifies"]]
    best = min(good, key=lambda r: (r["distance"], r["levels"][0])) if good else None     # lower first level = easier
    return {"triples": rows, "chosen": best["levels"] if best else None}


def read_rows(items_parquet: Path) -> list[dict[str, Any]]:
    """The StateCarry seed-0 rows of the six references; every other row is never loaded."""
    import pyarrow.parquet as pq

    return pq.read_table(items_parquet, columns=["run_id", "config_id", "item_id", "success"],
                         filters=[("config_id", "in", list(CONFIGS)), ("bench", "==", "statecarry"), ("seed", "==", SEED)]
                         ).to_pylist()


def collect(rows: list[dict[str, Any]], dataset: dict[str, Any]) -> dict[tuple[str, str], bool]:
    """{(config, item): success}. Every reference must have every development task exactly once."""
    if dataset.get("set") != "dev":
        raise ValueError("the level rule runs on the development set only")
    want = {(c, t["id"]) for c in CONFIGS for t in dataset["tasks"]}
    got: dict[tuple[str, str], bool] = {}
    for r in rows:
        if r["config_id"] not in CONFIGS:
            continue
        key = (r["config_id"], r["item_id"])
        if key not in want:
            raise ValueError(f"{key[0]} ran {key[1]}, which is not a task of the development set")
        if key in got:
            raise ValueError(f"{key[0]} has {key[1]} twice: score only one run of each reference")
        got[key] = bool(r["success"])
    if missing := sorted(want - set(got)):
        raise ValueError(f"{len(missing)} of {len(want)} reference episodes are missing, the first: {missing[:3]}")
    return got


def level_scores(got: dict[tuple[str, str], bool], dataset: dict[str, Any]) -> dict[str, dict[int, Fraction]]:
    out: dict[str, dict[int, Fraction]] = {}
    for size, pair in REFERENCES.items():
        out[size] = {}
        for level in LEVELS:
            cell = [got[(c, t["id"])] for c in pair for t in dataset["tasks"] if t["level"] == level]
            if len(cell) != PER_CELL:
                raise ValueError(f"{size} level {level} has {len(cell)} episodes, not {PER_CELL}")
            out[size][level] = Fraction(sum(cell), len(cell))
    return out


def _pct(x: Fraction) -> str:
    return f"{float(x) * 100:.1f}%"


def _name(triple: tuple[int, ...]) -> str:
    return "-".join(str(lv) for lv in triple)


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""]


def report(got: dict[tuple[str, str], bool], dataset: dict[str, Any], dataset_sha256: str) -> tuple[str, dict[str, Any]]:
    """(the markdown published with the dataset, the rule's result). Deterministic: no date, no path outside the repo."""
    scores = level_scores(got, dataset)
    result = choose(scores)
    tasks = dataset["tasks"]

    def count(configs: tuple[str, ...], keep: Any) -> str:
        cell = [got[(c, t["id"])] for c in configs for t in tasks if keep(t)]
        by = collections.Counter(cell)
        return f"{by[True]}/{len(cell)}"

    lines = ["# StateCarry version 2: development scores", "",
             f"Development set `statecarry-v2-dev.json`, sha256 `{dataset_sha256}`: {len(tasks)} tasks, seed "
             f"{dataset['seed']}, none used in the study. Run by the six references only. The rule is PREREGISTRATION "
             "Decision 19; this file is written by `python -m samebits.bench.statecarry2 levels`.", "",
             "## Score by size and level", "", f"Both references of a size and both context lengths: {PER_CELL} episodes a cell.", ""]
    lines += _table(["size", *(f"L{lv}" for lv in LEVELS)],
                    [[size, *(f"{count(pair, lambda t, lv=lv: t['level'] == lv)} ({_pct(scores[size][lv])})" for lv in LEVELS)]
                     for size, pair in REFERENCES.items()])
    lines += ["## The rule", "", f"A triple qualifies if every size's mean is between {_pct(LOW)} and {_pct(HIGH)}; the one "
              f"closest to {_pct(AIM)} over the three sizes wins, a tie going to the easier one.", ""]
    lines += _table(["levels", *REFERENCES, "mean of sizes", f"distance from {_pct(AIM)}", "qualifies"],
                    [[_name(r["levels"]), *(_pct(r["by_size"][s]) for s in REFERENCES), _pct(r["mean"]), _pct(r["distance"]),
                      "yes" if r["qualifies"] else "no"] for r in result["triples"]])
    lines += [f"**Chosen: levels {_name(result['chosen'])}.**" if result["chosen"] else
              "**No triple qualifies. The ladder has to be revised and the revision logged in Decision 19.**", "",
              "## By config and level (descriptive)", ""]
    lines += _table(["config", *(f"L{lv}" for lv in LEVELS), "all"],
                    [[f"`{c}`", *(count((c,), lambda t, lv=lv: t["level"] == lv) for lv in LEVELS), count((c,), lambda _: True)]
                     for c in CONFIGS])
    lines += ["## By size and context length (descriptive)", ""]
    lines += _table(["size", *dataset["buckets"]],
                    [[size, *(count(pair, lambda t, b=b: t["bucket"] == b) for b in dataset["buckets"])]
                     for size, pair in REFERENCES.items()])
    return "\n".join(lines), result


def run(items_parquet: Path, dataset_path: Path, out: Path) -> dict[str, Any]:
    dataset = v1.load_dataset(dataset_path, Path(dataset_path).with_suffix(".sha256"))
    got = collect(read_rows(items_parquet), dataset)
    text, result = report(got, dataset, hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(text, encoding="utf-8")
    return {"file": str(out), "chosen": list(result["chosen"]) if result["chosen"] else None,
            "means": {_name(r["levels"]): round(float(r["mean"]), 4) for r in result["triples"]},
            "qualifying": [_name(r["levels"]) for r in result["triples"] if r["qualifies"]]}
