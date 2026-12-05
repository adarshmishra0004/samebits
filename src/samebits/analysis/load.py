"""Read ``<root>/data/items.parquet`` (docs/CONTRACTS.md §7), check it, and select and pair rows.

The one rule of Decision 16 that lives here: **a comparison uses only the items present for every config it
involves**. :meth:`Items.pair` does that for every number in the analysis, counts what it drops, and imputes
nothing.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import samebits
from samebits.ledger import Layout
from samebits.manifest import load_artifact_manifest

from .design import BENCHES, BUCKET_TOKENS, MAIN_SEED, NF_SEED, RUNTIMES, SIZE_OF

ITEMS_RELPATH = "data/items.parquet"
REPO = Path(samebits.__file__).resolve().parents[2]          # artifacts/ lives here, whatever the data root is
LEDGER_RELPATH = "runs/api_ledger.jsonl"                      # configs/api_budget.yaml: one file for every phase
LEDGER_COPY_RELPATH = "data/claims_api_ledger.jsonl"          # the copy the claims are built from, beside claims.json
RESULTS_RELPATH = "runs/{run_id}/results.jsonl"               # a closed run's saved results (CONTRACTS §6)

# CONTRACTS §7, group by group (types as scoring writes them; a test compares this with samebits.score.SCHEMA)
COLUMNS: dict[str, pa.DataType] = {
    "run_id": pa.string(), "config_id": pa.string(), "model": pa.string(), "size_b": pa.float64(),
    "runtime": pa.string(), "quant": pa.string(), "tier": pa.string(), "bpw_all": pa.float64(),
    "bench": pa.string(), "category": pa.string(), "item_id": pa.string(), "seed": pa.int64(),
    "success": pa.bool_(), "strict_success": pa.bool_(),
    "needs_tool": pa.bool_(), "called_tool": pa.bool_(), "wrong_tool": pa.bool_(),
    "hallucinated_tool": pa.bool_(), "arg_exact": pa.bool_(),
    "malformed": pa.bool_(), "malformed_kinds": pa.list_(pa.string()),
    "n_turns": pa.int64(), "loop": pa.bool_(), "recovered": pa.bool_(),
    "ctx_tokens_max": pa.int64(),
    "prefill_tps": pa.float64(), "decode_tps": pa.float64(), "peak_mem_gb": pa.float64(),
    "proxy_peak_mem_gb": pa.float64(),
    "sim_calls": pa.int64(), "sim_cost_usd": pa.float64(),
    "trace_first_seq": pa.int64(), "trace_last_seq": pa.int64(),
}
NOT_NULL = ("run_id", "config_id", "model", "runtime", "quant", "bench", "category", "item_id", "seed",
            "success", "strict_success", "called_tool", "hallucinated_tool", "malformed", "n_turns", "loop")

Row = dict[str, Any]
Spec = tuple[str, int]                  # (config_id, run seed)
ItemKey = tuple[str, str, str]          # (bench, category, item_id)


class LoadError(Exception):
    """The items table does not match the contract; no number is computed from it."""


def check_schema(schema: pa.Schema) -> None:
    problems = []
    have = {f.name: f.type for f in schema}
    for name, typ in COLUMNS.items():
        if name not in have:
            problems.append(f"missing column {name!r}")
        elif have[name] != typ:
            problems.append(f"column {name!r} has type {have[name]}, the contract says {typ}")
    problems += [f"column {n!r} is not in CONTRACTS §7" for n in have if n not in COLUMNS]
    if len(schema.names) != len(set(schema.names)):
        problems.append("duplicate column names")
    if problems:
        raise LoadError("items table does not match CONTRACTS §7: " + "; ".join(problems))


def check_rows(rows: Sequence[Row]) -> None:
    for i, r in enumerate(rows):
        for k in NOT_NULL:
            if r[k] is None:
                raise LoadError(f"row {i}: column {k!r} is null")
        where = f"row {i} ({r['config_id']} {r['bench']} {r['item_id']} s{r['seed']})"
        if r["config_id"] != f"{r['model']}/{r['runtime']}/{r['quant']}":
            raise LoadError(f"{where}: config_id does not equal model/runtime/quant")
        if r["model"] not in SIZE_OF or r["runtime"] not in RUNTIMES:
            raise LoadError(f"{where}: unknown model or runtime")
        if r["bench"] not in BENCHES:
            raise LoadError(f"{where}: unknown benchmark {r['bench']!r}")
        if r["seed"] not in (MAIN_SEED, NF_SEED):
            raise LoadError(f"{where}: unexpected run seed")
        if r["bench"] == "statecarry" and r["category"] not in BUCKET_TOKENS:
            raise LoadError(f"{where}: unknown StateCarry bucket {r['category']!r}")


@dataclass(frozen=True)
class Paired:
    """Items present (and defined) for every spec, in a fixed order, with their strata."""

    specs: tuple[Spec, ...]
    keys: tuple[ItemKey, ...]
    values: np.ndarray          # (len(specs), n)
    strata: np.ndarray          # (n,) integer code of (bench, category), in sorted order
    n_dropped: int

    @property
    def n(self) -> int:
        return len(self.keys)

    def categories(self) -> list[tuple[str, str]]:
        return sorted({(b, c) for b, c, _ in self.keys})


def read_manifests(configs: Sequence[str], repo: str | Path = REPO) -> tuple[dict[str, dict], list[dict[str, str]]]:
    """({config id: artifact manifest}, the input entries of the files read). A config without one is left out."""
    layout = Layout(Path(repo))
    manifests: dict[str, dict] = {}
    inputs = []
    for config in sorted(configs):
        manifest, sha = load_artifact_manifest(layout, config)
        if manifest is None or sha is None:
            continue
        manifests[config] = manifest
        path = layout.artifact_manifest_path(config).relative_to(Path(repo))
        inputs.append({"path": path.as_posix(), "sha256": sha})
    return manifests, inputs


def parse_ledger(blob: bytes, where: str) -> list[dict[str, Any]]:
    """The lines of the Gemini spend ledger."""
    lines = []
    for number, line in enumerate(blob.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            float(entry["cost_usd"]), bool(entry["cache_hit"])
        except (ValueError, KeyError, TypeError) as e:
            raise LoadError(f"{where}:{number}: not a ledger line ({type(e).__name__})") from e
        lines.append(entry)
    return lines


def read_ledger(path: str | Path, repo: str | Path = REPO) -> tuple[list[dict[str, Any]] | None, dict[str, str] | None]:
    """(lines of a spend ledger, its input entry, named relative to ``repo``) or (None, None) if there is no file.
    The lines and the sha256 come from one read."""
    path = Path(path)
    if not path.is_file():
        return None, None
    blob = path.read_bytes()
    inside = path.resolve().is_relative_to(Path(repo).resolve())
    name = path.resolve().relative_to(Path(repo).resolve()).as_posix() if inside else path.name
    return parse_ledger(blob, str(path)), {"path": name, "sha256": hashlib.sha256(blob).hexdigest()}


def success_value(row: Row) -> float:
    return float(row["success"])


class Items:
    """The scored episodes, indexed by (config, benchmark, seed) and item."""

    def __init__(self, rows: Sequence[Row], metadata: dict[str, str] | None = None):
        self.rows = list(rows)
        self.metadata = dict(metadata or {})
        self._cells: dict[tuple[str, str, int], dict[str, Row]] = {}
        category: dict[tuple[str, str], str] = {}
        for r in self.rows:
            cell = self._cells.setdefault((r["config_id"], r["bench"], int(r["seed"])), {})
            if r["item_id"] in cell:
                raise LoadError(f"duplicate row: {r['config_id']} {r['bench']} {r['item_id']} seed {r['seed']} "
                                "(two closed runs of one cell would be averaged silently)")
            cell[r["item_id"]] = r
            seen = category.setdefault((r["bench"], r["item_id"]), r["category"])
            if seen != r["category"]:
                raise LoadError(f"{r['bench']} {r['item_id']} appears in categories {seen!r} and {r['category']!r}")

    # ------------------------------------------------------------ construction
    @classmethod
    def from_table(cls, table: pa.Table) -> "Items":
        check_schema(table.schema)
        rows = table.to_pylist()
        check_rows(rows)
        meta = {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items() if k.startswith(b"samebits")}
        return cls(rows, meta)

    @classmethod
    def read(cls, path: str | Path) -> "Items":
        p = Path(path)
        if not p.is_file():
            raise LoadError(f"{p} does not exist (run: samebits score)")
        return cls.from_table(pq.read_table(p))

    # ------------------------------------------------------------ selection
    def select(self, *, tier: str | None = None, config: str | None = None, seed: int | None = None,
               bench: str | None = None) -> list[Row]:
        """Rows by artifact tier, config id, run seed and benchmark (each optional)."""
        want = {"tier": tier, "config_id": config, "seed": seed, "bench": bench}
        return [r for r in self.rows if all(v is None or r[k] == v for k, v in want.items())]

    def cell(self, config: str, bench: str, seed: int) -> dict[str, Row]:
        return self._cells.get((config, bench, seed), {})

    def configs(self) -> list[str]:
        return sorted({c for c, _, _ in self._cells})

    def benches(self, config: str, seed: int = MAIN_SEED) -> list[str]:
        return [b for b in BENCHES if (config, b, seed) in self._cells]

    def categories(self, config: str, bench: str, seed: int = MAIN_SEED) -> list[str]:
        return sorted({r["category"] for r in self.cell(config, bench, seed).values()})

    # ------------------------------------------------------------ pairing
    def pair(self, specs: Sequence[Spec], benches: Iterable[str], *,
             value: Callable[[Row], float | None] = success_value,
             where: Callable[[Row], bool] | None = None,
             keep: Callable[[str, str], bool] | None = None,
             universe: Sequence[Spec] | None = None) -> Paired:
        """Items of ``benches`` that every spec has a row for.

        * ``keep(bench, category)`` removes categories (Decision 11, per-category claims). Removed items are not
          "dropped": they are not part of the comparison.
        * ``value(row)`` / ``where(row)`` define the metric. An item the metric is not defined on in any spec is
          not part of the comparison either. An item defined in some spec but missing or undefined in another is
          dropped and counted.
        * ``universe`` is the set of specs whose items are candidates (default: ``specs``). The noise floor uses
          the seed-1 rows, so that the half that was never meant to be rerun does not count as dropped.
        """
        specs = tuple(specs)
        uni = tuple(universe) if universe is not None else specs
        found: list[tuple[ItemKey, list[float]]] = []
        n_dropped = 0

        def ok(r: Row) -> bool:
            return (where is None or where(r)) and value(r) is not None

        for bench in benches:
            candidates: set[str] = set()
            for cfg, seed in uni:
                candidates.update(self.cell(cfg, bench, seed))
            for item_id in sorted(candidates):
                rows = [self.cell(cfg, bench, seed).get(item_id) for cfg, seed in specs]
                present = [r for r in rows if r is not None]
                present += [r for cfg, seed in uni if (r := self.cell(cfg, bench, seed).get(item_id)) is not None]
                category = present[0]["category"]
                if keep is not None and not keep(bench, category):
                    continue
                if not any(ok(r) for r in present):
                    continue
                if any(r is None or not ok(r) for r in rows):
                    n_dropped += 1
                    continue
                found.append(((bench, category, item_id), [float(value(r)) for r in rows]))  # type: ignore[arg-type]
        found.sort(key=lambda x: x[0])
        keys = tuple(k for k, _ in found)
        values = (np.array([v for _, v in found], dtype=np.float64).T if found
                  else np.zeros((len(specs), 0), dtype=np.float64))
        code = {s: i for i, s in enumerate(sorted({(b, c) for b, c, _ in keys}))}
        strata = np.array([code[(b, c)] for b, c, _ in keys], dtype=np.int64)
        return Paired(specs, keys, values, strata, n_dropped)
