"""The noise-floor item lists (PREREGISTRATION Decision 9): a seeded half of each benchmark's item list.

The noise floor reruns the four 2B/4B reference configs with run seed 1 on half of the items. The half is
stratified by the benchmark's own strata (BFCL category, tau2 domain, StateCarry bucket), seeded with seed 1,
and keeps ``ceil(n / 2)`` items of every stratum, in the parent list's order. Everything is derived from the
parent item list file, so no benchmark library is needed and the result can be checked by anyone.

    .venv/bin/python -m samebits.bench.halves            # writes nf_half_{bfcl,tau2,statecarry2}.json, prints sha256s

StateCarry is version 2 (PREREGISTRATION Decision 19), whose lists have their own file names. Version 1's half,
``nf_half_statecarry.json``, is never rewritten: ``make_half("statecarry", parent=V1_STATECARRY)`` reproduces it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from ..gemini import repo_root

ITEMS_DIR = repo_root() / "src" / "samebits" / "bench" / "items"
SEED = 1
SCHEMA = "nf-half/1"
PARENTS = {   # bench -> (parent item list, the item key that names the stratum, the name of the lists made from it)
    "bfcl": ("bfcl_subset.json", "category", "bfcl"),
    "tau2": ("tau2_subset_60.json", "domain", "tau2"),
    "statecarry": ("statecarry2_150.json", "bucket", "statecarry2"),
}
V1_STATECARRY = ("statecarry_150.json", "bucket", "statecarry")   # version 1: the pilot and the re-checks use its lists


def half_of(items: list[dict[str, Any]], stratum_key: str, seed: int = SEED, label: str = "") -> list[dict[str, Any]]:
    """``ceil(n/2)`` items of every stratum (chosen by a seeded shuffle), in the original order."""
    by: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        by.setdefault(str(it[stratum_key]), []).append(i)
    keep: set[int] = set()
    for stratum, idx in by.items():
        order = list(idx)
        random.Random(f"nf-half/{seed}/{label}/{stratum}").shuffle(order)
        keep.update(order[: -(-len(order) // 2)])
    return [it for i, it in enumerate(items) if i in keep]


def make_half(bench: str, seed: int = SEED, items_dir: Path = ITEMS_DIR,
              parent: tuple[str, str, str] | None = None) -> tuple[dict[str, Any], bytes]:
    parent_name, key, _ = parent or PARENTS[bench]
    blob = (items_dir / parent_name).read_bytes()
    doc = json.loads(blob)
    items = doc["items"] if isinstance(doc, dict) else doc
    half = half_of(items, key, seed, bench)
    out = {"schema": SCHEMA, "bench": bench, "seed": seed, "stratified_by": key, "rule": "ceil(n/2) of every stratum",
           "parent": {"path": f"src/samebits/bench/items/{parent_name}", "sha256": hashlib.sha256(blob).hexdigest(),
                      "n": len(items)}, "n": len(half), "items": half}
    return out, json.dumps(out, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8") + b"\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    summary = {}
    for bench in PARENTS:
        doc, blob = make_half(bench, args.seed)
        path = ITEMS_DIR / f"nf_half_{PARENTS[bench][2]}.json"
        path.write_bytes(blob)
        summary[bench] = {"path": f"src/samebits/bench/items/{path.name}", "n": doc["n"], "parent_n": doc["parent"]["n"],
                          "sha256": hashlib.sha256(blob).hexdigest()}
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
