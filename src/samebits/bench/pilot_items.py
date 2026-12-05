"""The pilot's item lists (docs/briefs/p2-pilot.md, step 2): a seeded 10% of each main item list.

Every list is a **subset of the main list it comes from**, with ``ceil(10% of n)`` items (at least one) from every
stratum: BFCL category, tau2 domain, StateCarry bucket. The selection is a seeded shuffle (seed 2) per stratum, written
in the parent list's order. The pilot runs them with run seed 0, exactly like the main study, so the main run must
reproduce these episodes token for token (a free reproducibility check) and its tau2 conversations come from the
Gemini cache. Everything is derived from the parent files, so no benchmark library is needed.

    .venv/bin/python -m samebits.bench.pilot_items            # writes pilot_{bfcl,tau2,statecarry2}.json + the smoke lists

StateCarry is version 2 (PREREGISTRATION Decision 19), whose lists have their own file names. Version 1's lists, which
the pilot ran (``pilot_statecarry.json``, ``pilot_smoke_statecarry.json``), are never rewritten:
``make_pilot("statecarry", parent=V1_STATECARRY)`` reproduces them.

The smoke lists (P2) are 3 BFCL single-turn items (one that needs a tool, one that needs several, one that needs none)
and the 3 StateCarry items of the 4k bucket, taken from the pilot lists: every other config runs these to prove it
loads and answers through the real launcher.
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
SEED = 2
FRACTION = 0.10
SCHEMA = "pilot-items/1"
PARENTS = {   # bench -> (parent item list, the item key that names the stratum, the name of the lists made from it)
    "bfcl": ("bfcl_subset.json", "category", "bfcl"),
    "tau2": ("tau2_subset_60.json", "domain", "tau2"),
    "statecarry": ("statecarry2_150.json", "bucket", "statecarry2"),
}
V1_STATECARRY = ("statecarry_150.json", "bucket", "statecarry")   # version 1: the pilot and the re-checks use its lists
SMOKE_BFCL_CATEGORIES = ("live_simple", "live_multiple", "irrelevance")   # single-turn: a call, several calls, no call
SMOKE_STATECARRY_BUCKET = "4k"
SMOKE_N = 3


def take(n: int, fraction: float = FRACTION) -> int:
    """ceil(fraction * n) from a stratum of n items, at least 1 (and never more than n). Integer arithmetic: no float rounding."""
    num = round(fraction * 100)
    return min(n, max(1, -(-n * num // 100)))


def sample_of(items: list[dict[str, Any]], stratum_key: str, seed: int = SEED, label: str = "") -> list[dict[str, Any]]:
    """``take(n)`` items of every stratum (a seeded shuffle of the stratum), in the original order."""
    by: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        by.setdefault(str(it[stratum_key]), []).append(i)
    keep: set[int] = set()
    for stratum, idx in by.items():
        order = list(idx)
        random.Random(f"pilot/{seed}/{label}/{stratum}").shuffle(order)
        keep.update(order[: take(len(order))])
    return [it for i, it in enumerate(items) if i in keep]


def _dump(doc: dict[str, Any]) -> bytes:
    return json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8") + b"\n"


def _parent_block(path: str, blob: bytes, n: int) -> dict[str, Any]:
    return {"path": f"src/samebits/bench/items/{path}", "sha256": hashlib.sha256(blob).hexdigest(), "n": n}


def make_pilot(bench: str, seed: int = SEED, items_dir: Path = ITEMS_DIR,
               parent: tuple[str, str, str] | None = None) -> tuple[dict[str, Any], bytes]:
    parent_name, key, _ = parent or PARENTS[bench]
    blob = (items_dir / parent_name).read_bytes()
    doc = json.loads(blob)
    items = doc["items"] if isinstance(doc, dict) else doc
    chosen = sample_of(items, key, seed, bench)
    out = {"schema": SCHEMA, "bench": bench, "seed": seed, "stratified_by": key,
           "rule": f"ceil({round(FRACTION * 100)}% of n) of every stratum, at least 1", "parent": _parent_block(parent_name, blob, len(items)),
           "per_stratum": {s: sum(1 for it in chosen if str(it[key]) == s) for s in sorted({str(it[key]) for it in items})},
           "n": len(chosen), "items": chosen}
    return out, _dump(out)


def make_smoke(bench: str, pilot: dict[str, Any], pilot_blob: bytes, stem: str | None = None) -> tuple[dict[str, Any], bytes]:
    """The P2 smoke list of ``bench`` (bfcl or statecarry), a subset of the pilot list."""
    items = pilot["items"]
    if bench == "bfcl":
        chosen = [next(it for it in items if it["category"] == c) for c in SMOKE_BFCL_CATEGORIES]
        rule = f"the first pilot item of each of: {', '.join(SMOKE_BFCL_CATEGORIES)}"
    elif bench == "statecarry":
        chosen = [it for it in items if it["bucket"] == SMOKE_STATECARRY_BUCKET]
        rule = f"every pilot item of the {SMOKE_STATECARRY_BUCKET} bucket"
    else:
        raise ValueError(f"no smoke list for {bench}")
    assert len(chosen) == SMOKE_N, (bench, len(chosen))
    parent_name = f"pilot_{stem or PARENTS[bench][2]}.json"
    out = {"schema": "pilot-smoke/1", "bench": bench, "rule": rule, "parent": _parent_block(parent_name, pilot_blob, len(items)),
           "n": len(chosen), "items": chosen}
    return out, _dump(out)


def write_all(seed: int = SEED, items_dir: Path = ITEMS_DIR) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    pilots: dict[str, tuple[dict[str, Any], bytes]] = {}
    for bench in PARENTS:
        doc, blob = make_pilot(bench, seed, items_dir)
        name = f"pilot_{PARENTS[bench][2]}"
        (items_dir / f"{name}.json").write_bytes(blob)
        pilots[bench] = (doc, blob)
        summary[name] = {"path": f"src/samebits/bench/items/{name}.json", "n": doc["n"],
                                     "parent_n": doc["parent"]["n"], "sha256": hashlib.sha256(blob).hexdigest()}
    for bench in ("bfcl", "statecarry"):
        doc, blob = make_smoke(bench, *pilots[bench])
        name = f"pilot_smoke_{PARENTS[bench][2]}"
        (items_dir / f"{name}.json").write_bytes(blob)
        summary[name] = {"path": f"src/samebits/bench/items/{name}.json", "n": doc["n"],
                                           "sha256": hashlib.sha256(blob).hexdigest()}
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    print(json.dumps(write_all(args.seed), sort_keys=True, indent=1))


if __name__ == "__main__":
    main()
