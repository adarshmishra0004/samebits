"""Write ``<root>/data/claims.json``: every number the paper may cite, with how it was obtained.

Byte-identical on rebuild: sorted keys, claims sorted by id, floats rounded to 6 decimals, no timestamps, one
random stream per claim, and the sha256 of every input file.

The Gemini spend ledger grows while a batch runs, so :func:`write_claims` saves a copy of it beside claims.json and
builds from that copy; :func:`build` (what ``samebits verify`` calls) reads the copy and never the live ledger.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from samebits.ledger import sha256_file

from .context import Analysis
from .cost import cost_records
from .curves import bitwidth_records
from .describe import (category_records, contrast_records, damage_retention_records, decision_records, flip_records,
                       floor_records, format_gap_records, passk_records, reference_score_records, score_records)
from .design import ALPHA, HOLM_FAMILY
from .h3 import POSITIONS_RELPATH, composition_records, h3
from .hypotheses import h0_runtime, h1_h2, h4, h5
from .load import (ITEMS_RELPATH, LEDGER_COPY_RELPATH, LEDGER_RELPATH, REPO, Items, LoadError, parse_ledger,
                   read_manifests)
from .mixed import mixed_model_records
from .records import KEYS, jsonable
from .runfiles import failure_type_records, read_results, step_limit_records
from .stats import N_BOOT, N_PERM

SCHEMA = "samebits-claims/1"
CLAIMS_RELPATH = "data/claims.json"
CONVENTIONS = {          # how to read some numbers; every statistical rule is in PREREGISTRATION.md
    "disk_gb": "sum of the manifest's file sizes, 1 GB = 10^9 bytes",
    "gemini_spend": "scored runs: every tau2 row of both run seeds, per episode = the mean over those rows; "
                    "ledger total: every line of the spend ledger that is not a cache hit",
    "n_dropped": "items some involved config has and another lacks (not counted against the frozen item lists); "
                 "in cost, step-limit and failure-type records, episodes that do not record the figure",
    "peak_memory": "lifetime maximum physical footprint, GB = 10^9 bytes, of the process that holds the model, the "
                   "same measure in both runtimes (Decision 18); llama.cpp reserves its cache for the whole context "
                   "window and MLX grows it as needed. Python overhead: the proxy's own peak in GGUF runs, which "
                   "the MLX number includes",
    "statecarry_failures": "superseded, other_record, near_miss and other count wrong arguments (up to three per "
                           "episode); looked_up_again and other_failure (every other failed episode without a "
                           "labelled argument) count episodes; no Decision 11 exclusion",
    "tau2_step_limit": "share of conversations whose termination reason is the step limit",
}


def build_records(an: Analysis, root: str | Path | None = None) -> list[dict[str, Any]]:
    """``root``: where ``data/mechanism/positions.parquet`` is looked for (H3's teacher-forcing test)."""
    core = h1_h2(an)
    scores = score_records(an)
    records = [*reference_score_records(an), *floor_records(an), *core, *bitwidth_records(an), *h4(an), *h5(an),
               *h0_runtime(an), *scores, *damage_retention_records(an), *format_gap_records(core),
               *contrast_records(an), *flip_records(an), *passk_records(an, scores), *decision_records(an),
               *category_records(an), *composition_records(an), *h3(an, root), *mixed_model_records(an),
               *step_limit_records(an), *failure_type_records(an), *cost_records(an)]
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise AssertionError(f"duplicate claim ids: {sorted({i for i in ids if ids.count(i) > 1})[:5]}")
    for r in records:
        assert tuple(r) == KEYS, r["id"]
    return sorted(records, key=lambda r: r["id"])


def document(an: Analysis, inputs: list[dict[str, str]], root: str | Path | None = None) -> dict[str, Any]:
    return {"schema": SCHEMA, "study_seed": an.study_seed, "n_bootstrap": an.n_boot, "n_permutation": an.n_perm,
            "alpha": ALPHA, "holm_family": HOLM_FAMILY, "conventions": CONVENTIONS,
            "inputs": sorted(inputs, key=lambda i: i["path"]),
            "items": {"n_rows": len(an.items.rows), **an.items.metadata}, "claims": build_records(an, root)}


def dumps(doc: dict[str, Any]) -> str:
    return json.dumps(jsonable(doc), sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def build(root: str | Path, *, repo: str | Path = REPO, ledger_blob: bytes | None = None, n_boot: int = N_BOOT,
          n_perm: int = N_PERM) -> str:
    """The text of claims.json for the inputs under ``root`` (``data/items.parquet``, the saved results of its tau2
    and StateCarry runs, ``data/mechanism/positions.parquet`` if it exists, and the copy of the spend ledger) and
    the artifact manifests under ``repo``. ``ledger_blob``: a ledger not yet saved as that copy. Writes nothing."""
    path = Path(root) / ITEMS_RELPATH
    items = Items.read(path)
    manifests, used = read_manifests(items.configs(), repo)
    results, result_inputs = read_results(root, items)
    inputs = [{"path": ITEMS_RELPATH, "sha256": sha256_file(path)}, *used, *result_inputs]
    copy = Path(root) / LEDGER_COPY_RELPATH
    if ledger_blob is None and copy.is_file():
        ledger_blob = copy.read_bytes()
    lines = None
    if ledger_blob is not None:
        lines = parse_ledger(ledger_blob, LEDGER_COPY_RELPATH)
        inputs.append({"path": LEDGER_COPY_RELPATH, "sha256": hashlib.sha256(ledger_blob).hexdigest()})
    positions = Path(root) / POSITIONS_RELPATH
    if positions.is_file():
        inputs.append({"path": POSITIONS_RELPATH, "sha256": sha256_file(positions)})
    an = Analysis(items, n_boot=n_boot, n_perm=n_perm, manifests=manifests, ledger=lines, results=results)
    return dumps(document(an, inputs, root))


def _replace(path: Path, blob: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)


def write_claims(root: str | Path, *, repo: str | Path = REPO, ledger: str | Path | None = None, n_boot: int = N_BOOT,
                 n_perm: int = N_PERM) -> tuple[Path, str]:
    """Take a copy of the spend ledger, build from it, and write both files under ``<root>/data/``.

    The ledger copied is ``ledger``, else ``<repo>/runs/api_ledger.jsonl``; where neither exists (a published data
    set), the copy already beside claims.json is used as it is. Nothing is written if the build fails."""
    copy = Path(root) / LEDGER_COPY_RELPATH
    if ledger is not None:
        source: Path | None = Path(ledger)
        if not source.is_file():
            raise LoadError(f"{source} does not exist")
    else:
        source = next((p for p in (Path(repo) / LEDGER_RELPATH, copy) if p.is_file()), None)
    blob = None if source is None else source.read_bytes()
    text = build(root, repo=repo, ledger_blob=blob, n_boot=n_boot, n_perm=n_perm)
    out = Path(root) / CLAIMS_RELPATH
    if blob is not None:
        _replace(copy, blob)
    _replace(out, text.encode("utf-8"))
    return out, text


def differences(published: bytes, rebuilt: str, examples: int = 3) -> list[str]:
    """Where a published claims.json differs from the rebuilt one, in words. Empty if the bytes are equal."""
    if published == rebuilt.encode("utf-8"):
        return []

    def some(names: list[str]) -> str:
        return ", ".join(names[:examples]) + (f" and {len(names) - examples} more" if len(names) > examples else "")

    try:
        old, new = json.loads(published), json.loads(rebuilt)
        out = [f"{k!r} differs" for k in sorted(set(old) | set(new))
               if k not in ("claims", "inputs") and old.get(k) != new.get(k)]
        for key, label, name in (("inputs", "input file(s)", "path"), ("claims", "claim(s)", "id")):
            a, b = ({entry[name]: entry for entry in doc.get(key, [])} for doc in (old, new))
            changed = sorted(i for i in set(a) | set(b) if a.get(i) != b.get(i))
            if changed:
                out.append(f"{len(changed)} {label} differ: {some(changed)}")
    except (ValueError, KeyError, TypeError, AttributeError):
        return ["the published file is not a claims document"]
    return out or ["the values agree but the bytes do not (reformatted, reordered or repeated entries)"]
