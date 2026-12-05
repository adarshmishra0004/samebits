"""``<root>/data/mechanism/positions.parquet``: one row per scored position per comparison.

A pure function of the raw replays under ``<root>/runs/_mechanism/`` (the measured top-M lists and their manifests):
rebuilding it gives the same bytes. It holds measurements only. Every statistic is computed from it by
``samebits.analysis`` with the functions of :mod:`.aggregate`. The columns are documented in ``docs/mechanism.md``.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from samebits.ledger import canonical

from . import scope as scopes
from . import scoring
from .cachecheck import FULL_PREFILL, mlx_route
from .design import CALIBRATED, ITEMS_SHA256, MATCHED, PLACEBO_SIZES, REFERENCES, SIZE_LABEL, TOP_K, TOP_M
from .trajectories import RUNTIMES

SCHEMA_NAME = "mechanism-positions/1"
POSITIONS_RELPATH = "data/mechanism/positions.parquet"
RAW_RELPATH = "runs/_mechanism"          # a folder starting with "_" is not a benchmark run
META_KEY = b"samebits_mechanism"
REPLAY_FILE = "replay.json"
ROUTE_FILE = "llamacpp_route.json"
COMPLETE = "complete"

ARROW = pa.schema([
    ("comparison", pa.string()), ("size", pa.string()), ("runtime", pa.string()), ("ref_config", pa.string()),
    ("q_config", pa.string()), ("bench", pa.string()), ("category", pa.string()), ("item_id", pa.string()),
    ("episode_id", pa.string()), ("source_config", pa.string()), ("seq", pa.int32()), ("position", pa.int32()),
    ("token_id", pa.int32()), ("token_class", pa.string()), ("flip", pa.bool_()), ("margin", pa.float64()),
    ("kl", pa.float64()), ("kl_renorm", pa.float64()), ("n_support", pa.int16()), ("n_floored", pa.int16()),
    ("ref_tie", pa.bool_()), ("q_tie", pa.bool_()), ("ref_argmax", pa.int32()), ("q_argmax", pa.int32()),
])


def raw_dir(root: Path) -> Path:
    return Path(root) / RAW_RELPATH


def config_dir(root: Path, config: str) -> Path:
    return raw_dir(root) / config.replace("/", "_")


def trajectories_file(root: Path, size: str) -> Path:
    return raw_dir(root) / f"trajectories-{size}.json"


def scope_file(root: Path, model: str) -> Path:
    return raw_dir(root) / f"scope-{model}.json"


def route_state(root: Path) -> dict[str, Any]:
    return read_json(raw_dir(root) / ROUTE_FILE) or {"route": None, "checks": []}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def comparisons() -> Iterator[tuple[str, str, str, str, str]]:
    """(comparison, model, runtime, ref config, quant config), in the row order of the table.

    ``matched``: the verdict pair. ``calibrated``: secondary, 2B and 4B. ``placebo``: reference vs reference, the
    "ref" being ``runtime``'s own (its floor), 2B and 4B only."""
    for comparison in ("calibrated", "matched", "placebo"):
        for model in sorted(REFERENCES):
            for runtime in RUNTIMES:
                ref = REFERENCES[model][runtime]
                if comparison == "matched":
                    yield comparison, model, runtime, ref, MATCHED[model][runtime]
                elif comparison == "calibrated" and model in CALIBRATED:
                    yield comparison, model, runtime, ref, CALIBRATED[model][runtime]
                elif comparison == "placebo" and model in PLACEBO_SIZES:
                    other = REFERENCES[model][RUNTIMES[1 - RUNTIMES.index(runtime)]]
                    yield comparison, model, runtime, ref, other


def _replay_digest(folder: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(folder.glob("*.npz")):
        h.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def _fallback_positions(root: Path, model: str, trajectories: dict[str, Any]) -> tuple[dict[str, set], str]:
    """(episode id -> {(seq, index)} of the fallback scope of ``model``, its digest)."""
    stored = read_json(scope_file(root, model))
    if stored is None or scopes.digest(stored["positions"]) != stored["sha256"]:
        raise ValueError(f"{scope_file(root, model)}: the fallback scope is missing or was changed")
    only: dict[str, set] = {}
    for c in trajectories["calls"]:
        indices = stored["positions"][f"{c['episode_id']}#{c['seq']}"]
        only.setdefault(c["episode_id"], set()).update((c["seq"], i) for i in indices)
    return {eid: keys for eid, keys in only.items() if keys}, stored["sha256"]


def build(root: Path) -> pa.Table:
    """Every comparison whose two replays are complete; the others are listed under ``missing`` in the metadata. If
    llama.cpp took the full-prefill route, every comparison (both runtimes) holds the fallback scope and no more."""
    root = Path(root)
    fallback = route_state(root)["route"] == FULL_PREFILL
    digests: dict[str, str] = {}
    columns: dict[str, list[Any]] = {name: [] for name in ARROW.names}
    included: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    replays: dict[str, dict[str, Any]] = {}
    for comparison, model, runtime, ref, q in comparisons():
        entry = {"comparison": comparison, "size": SIZE_LABEL[model], "runtime": runtime, "ref_config": ref, "q_config": q}
        trajectories = read_json(trajectories_file(root, model))
        manifests = {c: read_json(config_dir(root, c) / REPLAY_FILE) for c in (ref, q)}
        incomplete = [c for c, m in manifests.items() if not m or m.get("status") != COMPLETE]
        if trajectories is None or incomplete:
            missing.append({**entry, "incomplete": incomplete})
            continue
        only = None
        if fallback:
            only, digests[SIZE_LABEL[model]] = _fallback_positions(root, model, trajectories)
        got, _ = scoring.compare_columns(config_dir(root, ref), config_dir(root, q), only=only)
        expected = sorted({c["episode_id"] for c in trajectories["calls"]} if only is None else only)
        if sorted(set(got["episode_id"])) != expected:
            raise ValueError(f"{ref} vs {q}: complete replays must hold exactly the {len(expected)} episodes of {model}")
        n = len(got["episode_id"])
        for name in ARROW.names:
            columns[name] += [entry[name]] * n if name in entry else got[name]
        included.append({**entry, "n_episodes": len(expected), "dropped": trajectories["dropped"]})
        for c, m in manifests.items():
            replays[c] = {"route": m.get("route"), "sha256": _replay_digest(config_dir(root, c))}
    study = route_state(root)["route"]
    expected = {"gguf": study, "mlx": None if study is None else mlx_route(study)}
    for c, r in replays.items():
        if r["route"] != expected[c.split("/")[1]]:
            raise ValueError(f"{c} was replayed on route {r['route']!r}; the study's route needs {expected[c.split('/')[1]]!r}")
    scope = {"name": scopes.FALLBACK, **scopes.parameters(), "sha256": digests} if fallback else {"name": scopes.ALL}
    meta = {"schema": SCHEMA_NAME, "top_m": TOP_M, "top_k": TOP_K, "items_sha256": ITEMS_SHA256,
            "llamacpp_route": expected["gguf"], "mlx_route": expected["mlx"], "scope": scope, "comparisons": included,
            "missing": missing, "replays": replays}
    return pa.table(columns, schema=ARROW).replace_schema_metadata({META_KEY: canonical(meta).encode("utf-8")})


def write(root: Path) -> Path:
    path = Path(root) / POSITIONS_RELPATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(build(root), tmp, compression="zstd", compression_level=9, use_dictionary=True)
    os.replace(tmp, path)
    return path


def read(root: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """(columns as numpy arrays, the metadata) of ``<root>/data/mechanism/positions.parquet``."""
    table = pq.read_table(Path(root) / POSITIONS_RELPATH)
    meta = json.loads(table.schema.metadata[META_KEY])
    if meta.get("schema") != SCHEMA_NAME or table.schema.names != ARROW.names:
        raise ValueError("not a mechanism-positions/1 table")
    columns = {}
    for field in ARROW:
        values = table.column(field.name).to_pylist()
        columns[field.name] = np.array(values, dtype=str if field.type == pa.string() else field.type.to_pandas_dtype())
    return columns, meta
