"""Hash-chain primitives, strict trace reading, and the public LEDGER.md.

A trace is one JSON object per line. Every line is *canonical* JSON (sorted keys, no
spaces, UTF-8), so any byte change to any line is detectable, not only a semantic one.

    event line  : {..., "schema": "trace/2", "seq": i, "prev_hash": h(i-1), "hash": h(i)}
    close line  : {"schema": "trace-close/1", "n_events": N, "last_hash": h(N-1)}

``trace/2`` adds, to ``trace/1`` (the pilot's, still read): ``request.messages_json`` / ``tools_json`` (the request
exactly as sent, so every prompt can be rebuilt) and llama.cpp's ``prompt_n`` / ``cache_n``. One trace has one schema.

``hash`` = sha256 of the canonical JSON of the event without ``hash``. The first event's
``prev_hash`` is 64 zeros. ``last_hash`` of the close record is the value copied into
LEDGER.md and run.json (``trace_last_hash``), so a rewritten trace cannot match them
even if the attacker recomputes every hash inside the file.

The checks in :func:`check_trace` are the ones ``samebits verify`` relies on:
edit a line, delete a line, insert a line, reorder lines, drop the close record,
append after it, or reformat a line: each one is reported.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Iterator

TRACE_SCHEMA = "trace/2"                    # what is written now
TRACE_SCHEMAS = ("trace/1", TRACE_SCHEMA)   # what is read
CLOSE_SCHEMA = "trace-close/1"
ZERO_HASH = "0" * 64


class TraceError(Exception):
    """A trace cannot be read, resumed or written because its chain is broken."""


# --------------------------------------------------------------------- hashing
def _non_finite_to_str(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")
    if isinstance(obj, dict):
        return {k: _non_finite_to_str(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_non_finite_to_str(v) for v in obj]
    return obj


def sanitize(obj: Any) -> Any:
    """Strict JSON has no NaN / Infinity (the dashboard parses traces with JSON.parse).
    Non-finite floats become the strings "nan" / "inf" / "-inf"."""
    try:
        json.dumps(obj, allow_nan=False)
        return obj
    except ValueError:
        return _non_finite_to_str(obj)


def canonical(obj: Any) -> str:
    """Canonical JSON text: sorted keys, no spaces, UTF-8 (not ASCII-escaped)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def event_hash(event: dict[str, Any]) -> str:
    return sha256_hex(canonical({k: v for k, v in event.items() if k != "hash"}))


def seal_event(event: dict[str, Any], seq: int, prev_hash: str) -> dict[str, Any]:
    """Return the event with ``schema``, ``seq``, ``prev_hash`` and ``hash`` filled in."""
    sealed = dict(sanitize(event))
    sealed["schema"] = TRACE_SCHEMA
    sealed["seq"] = seq
    sealed["prev_hash"] = prev_hash
    sealed["hash"] = event_hash(sealed)
    return sealed


def close_record(n_events: int, last_hash: str) -> dict[str, Any]:
    return {"schema": CLOSE_SCHEMA, "n_events": n_events, "last_hash": last_hash}


# --------------------------------------------------------------------- files
def zst_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.suffix == ".zst" else p.with_name(p.name + ".zst")


def plain_path(path: str | Path) -> Path:
    p = Path(path)
    return p.with_suffix("") if p.suffix == ".zst" else p


def _open_lines(path: Path) -> Iterator[str]:
    """Yield raw lines (with their trailing newline) from a .jsonl or .jsonl.zst file."""
    if path.suffix == ".zst":
        import zstandard

        with open(path, "rb") as raw:
            reader = zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True)
            text = io.TextIOWrapper(reader, encoding="utf-8", newline="\n")
            yield from text
    else:
        with open(path, "r", encoding="utf-8", newline="\n") as f:
            yield from f


def compress_trace(path: str | Path, level: int = 10) -> Path:
    """Compress ``trace.jsonl`` to ``trace.jsonl.zst`` atomically, check it decodes to the
    same bytes, then remove the plain file. Returns the .zst path."""
    import zstandard

    src = plain_path(path)
    dst = zst_path(src)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as fin, open(tmp, "wb") as fout:
        zstandard.ZstdCompressor(level=level).copy_stream(fin, fout)
        fout.flush()
        os.fsync(fout.fileno())
    # read back and compare before the original is removed
    h_src, h_dst = hashlib.sha256(), hashlib.sha256()
    with open(src, "rb") as f:
        while b := f.read(1 << 20):
            h_src.update(b)
    with open(tmp, "rb") as f:
        r = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True)
        while b := r.read(1 << 20):
            h_dst.update(b)
    if h_src.digest() != h_dst.digest():
        tmp.unlink(missing_ok=True)
        raise TraceError(f"zstd round trip of {src} changed the bytes; plain trace kept")
    os.replace(tmp, dst)
    src.unlink()
    return dst


def find_trace(run_dir: str | Path) -> Path | None:
    """The trace file of a run directory: the closed .zst if present, else the open .jsonl."""
    d = Path(run_dir)
    for name in ("trace.jsonl.zst", "trace.jsonl"):
        if (d / name).exists():
            return d / name
    return None


# --------------------------------------------------------------------- checking
@dataclass
class ChainReport:
    path: str
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    n_events: int = 0
    last_hash: str = ZERO_HASH
    closed: bool = False
    close_last_hash: str | None = None
    schema: str | None = None          # of the events (None: no event)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)


def iter_checked(path: str | Path, report: ChainReport | None = None) -> Iterator[dict[str, Any]]:
    """Walk a trace, yield each event after checking it, fill ``report`` (created if None).

    Checking never raises on a damaged trace: problems go to ``report.errors`` and the walk
    continues (so verify can list every problem). Only events whose own line is intact are
    yielded; an event line that fails any check is still yielded after it is recorded as
    an error, so callers that want to be safe must look at ``report.ok`` at the end.
    """
    path = Path(path)
    rep = report if report is not None else ChainReport(str(path))
    prev = ZERO_HASH
    n = 0
    seq_offset = 0
    close_seen = False
    try:
        lines = _open_lines(path)
        for lineno, raw in enumerate(lines, start=1):
            if close_seen:
                rep.fail(f"line {lineno}: data after the close record")
                continue
            if not raw.endswith("\n"):
                rep.fail(f"line {lineno}: truncated (no trailing newline)")
            text = raw[:-1] if raw.endswith("\n") else raw
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as e:
                rep.fail(f"line {lineno}: not valid JSON ({e.msg})")
                continue
            if not isinstance(obj, dict):
                rep.fail(f"line {lineno}: not a JSON object")
                continue
            try:
                if canonical(obj) != text:
                    rep.fail(f"line {lineno}: not canonical JSON (the line was edited or reformatted)")
            except ValueError:
                rep.fail(f"line {lineno}: contains a non-finite number")
            schema = obj.get("schema")
            if schema == CLOSE_SCHEMA:
                close_seen = True
                rep.closed = True
                rep.close_last_hash = obj.get("last_hash")
                if obj.get("n_events") != n:
                    rep.fail(f"line {lineno}: close record says n_events={obj.get('n_events')}, found {n}")
                if obj.get("last_hash") != prev:
                    rep.fail(f"line {lineno}: close record last_hash does not match the last event")
                if set(obj) != {"schema", "n_events", "last_hash"}:
                    rep.fail(f"line {lineno}: close record has unexpected fields")
                continue
            if schema not in TRACE_SCHEMAS:
                rep.fail(f"line {lineno}: unknown schema {schema!r}")
                continue
            if rep.schema is None:
                rep.schema = schema
            elif schema != rep.schema:
                rep.fail(f"line {lineno}: schema {schema!r} in a {rep.schema!r} trace")
            seq = obj.get("seq")
            if seq != n + seq_offset:
                rep.fail(f"line {lineno}: seq is {seq!r}, expected {n + seq_offset} (line missing, inserted or reordered)")
                if isinstance(seq, int):
                    seq_offset = seq - n    # report each break once, not once per later line
            if obj.get("prev_hash") != prev:
                rep.fail(f"line {lineno}: prev_hash does not match the previous event (chain broken)")
            if obj.get("hash") != event_hash(obj):
                rep.fail(f"line {lineno}: hash does not match the event content (line edited)")
            stated = obj.get("hash")
            prev = stated if isinstance(stated, str) else prev
            n += 1
            yield obj
    except FileNotFoundError:
        rep.fail(f"{path}: file not found")
    except (OSError, ValueError, UnicodeDecodeError) as e:  # truncated / corrupt zstd, bad utf-8
        rep.fail(f"{path}: cannot read ({type(e).__name__}: {e})")
    except Exception as e:  # zstandard.ZstdError and friends
        rep.fail(f"{path}: cannot read ({type(e).__name__}: {e})")
    rep.n_events = n
    rep.last_hash = prev
    if not rep.closed:
        rep.fail("no close record (trace was never closed, or its last line was deleted)")


def check_trace(path: str | Path) -> ChainReport:
    """Full strict check of a closed trace. Never raises on a damaged file."""
    rep = ChainReport(str(path))
    for _ in iter_checked(path, rep):
        pass
    return rep


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    """Events of a closed trace, in order. Raises :class:`TraceError` if the chain is invalid."""
    rep = ChainReport(str(path))
    events = list(iter_checked(path, rep))
    if not rep.ok:
        raise TraceError(f"{path}: " + "; ".join(rep.errors[:5]))
    return events


def repeated_turns(events: Iterable[dict[str, Any]]) -> list[tuple[str, int]]:
    """(episode_id, turn) pairs that occur more than once: a turn answered twice (for example a client retry after
    the proxy had already answered), which would make the evidence ambiguous."""
    seen: Counter[tuple[str, int]] = Counter((e["episode_id"], e["turn"]) for e in events
                                              if e.get("episode_id") and e.get("turn") is not None)
    return sorted(k for k, n in seen.items() if n > 1)


def resume_state(path: str | Path) -> tuple[int, str]:
    """(n_events, last_hash) of an *open* trace, so a restarted writer can continue the chain.
    Raises if the trace is damaged or already closed."""
    rep = ChainReport(str(path))
    for _ in iter_checked(path, rep):
        pass
    if rep.closed:
        raise TraceError(f"{path} is already closed")
    errs = [e for e in rep.errors if not e.startswith("no close record")]
    if errs:
        raise TraceError(f"{path}: cannot resume a damaged trace: {errs[0]}")
    return rep.n_events, rep.last_hash


# --------------------------------------------------------------------- layout
def default_root() -> Path:
    """Repository root: the folder that holds ``configs/`` next to ``src/``."""
    here = Path(__file__).resolve().parents[2]
    return here if (here / "configs").is_dir() else Path.cwd()


@dataclass(frozen=True)
class Layout:
    """Where everything lives (docs/CONTRACTS.md §8). Tests pass a temporary root.

    ``root`` is the repository: ``artifacts/``, ``configs/``, the item lists, ``scripts/`` and the Gemini ledger and cache
    (``runs/api_ledger.jsonl``, ``cache/gemini``: spend caps are cumulative over every phase). ``out`` is where one
    batch's own output goes: ``runs/``, ``data/`` and ``LEDGER.md``. It defaults to ``root``; the pilot uses
    ``<root>/pilot`` so that it never mixes with the main study (``output_root`` in the run spec)."""

    root: Path
    out: Path | None = None

    @classmethod
    def at(cls, root: str | Path | None = None, output_root: str | Path | None = None) -> "Layout":
        r = Path(root).resolve() if root else default_root()
        if output_root in (None, "", "."):
            return cls(r)
        o = Path(output_root)
        o = (o if o.is_absolute() else r / o).resolve()
        return cls(r) if o == r else cls(r, o)

    @property
    def out_root(self) -> Path: return self.out or self.root
    @property
    def runs(self) -> Path: return self.out_root / "runs"
    @property
    def data(self) -> Path: return self.out_root / "data"
    @property
    def artifacts(self) -> Path: return self.root / "artifacts"
    @property
    def configs(self) -> Path: return self.root / "configs"
    @property
    def ledger(self) -> Path: return self.out_root / "LEDGER.md"
    @property
    def items_parquet(self) -> Path: return self.data / "items.parquet"
    @property
    def claims_json(self) -> Path: return self.data / "claims.json"
    @property
    def canary_expected(self) -> Path: return self.runs / "canary_expected.json"

    def rel(self, path: Path) -> Path:
        """``path`` relative to the repository root when it is inside it (messages), else unchanged."""
        try:
            return Path(path).relative_to(self.root)
        except ValueError:
            return Path(path)

    def run_dir(self, run_id: str) -> Path:
        return self.runs / run_id

    def run_dirs(self) -> list[Path]:
        """Run folders, sorted by name. Folders starting with ``_`` or ``.`` are not runs."""
        if not self.runs.is_dir():
            return []
        return sorted(p for p in self.runs.iterdir()
                      if p.is_dir() and not p.name.startswith(("_", ".")) and (p / "run.json").exists())

    def artifact_manifest_path(self, config_id: str) -> Path:
        model, runtime, quant = split_config_id(config_id)
        return self.artifacts / model / f"{runtime}-{quant}.manifest.json"


def split_config_id(config_id: str) -> tuple[str, str, str]:
    """``qwen35-4b/gguf/Q4_K_M`` -> (model, runtime, quant)."""
    parts = config_id.split("/")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"config_id must be <model>/<runtime>/<quant>, got {config_id!r}")
    return parts[0], parts[1], parts[2]


# --------------------------------------------------------------------- LEDGER.md
LEDGER_COLUMNS = ("run_id", "trace_last_hash", "date", "n_events", "run_json_sha256", "results_sha256", "prev_line_sha256")
_LEDGER_HEADER = """# LEDGER

One line per closed run. Append only. Commit this file the day a run closes (PLAN.md §2).

- `trace_last_hash`: the chain head in the trace's close record. Rewriting a trace cannot reproduce it.
- `run_json_sha256`, `results_sha256`: hashes of `run.json` and `results.jsonl` as they were when the run closed.
- `prev_line_sha256`: sha256 of the entry line before this one (64 zeros for the first), so a line cannot be edited,
  removed or reordered without breaking every line after it.
- The first three columns are the contract (docs/CONTRACTS.md §8); the rest extend it.

| run_id | trace_last_hash | date | n_events | run_json_sha256 | results_sha256 | prev_line_sha256 |
|---|---|---|---|---|---|---|
"""


@dataclass(frozen=True)
class LedgerEntry:
    run_id: str
    trace_last_hash: str
    date: str
    n_events: int | None = None
    run_json_sha256: str | None = None
    results_sha256: str | None = None
    prev_line_sha256: str | None = field(default=None, compare=False)    # filled by append_ledger
    line: str | None = field(default=None, compare=False, repr=False)    # the line as read (parse_ledger)

    def to_line(self) -> str:
        cells = [self.run_id, self.trace_last_hash, self.date,
                 "" if self.n_events is None else str(self.n_events),
                 self.run_json_sha256 or "", self.results_sha256 or "", self.prev_line_sha256 or ""]
        return "| " + " | ".join(cells) + " |\n"


def append_ledger(path: str | Path, entry: LedgerEntry) -> None:
    """Append one line, chained to the one before it. Refuses a run_id that is already in the ledger."""
    path = Path(path)
    entries = parse_ledger(path)
    if any(e.run_id == entry.run_id for e in entries):
        raise ValueError(f"run {entry.run_id} is already in {path.name}")
    entry = replace(entry, prev_line_sha256=line_sha256(entries[-1]) if entries else ZERO_HASH)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(_LEDGER_HEADER)
        f.write(entry.to_line())
        f.flush()
        os.fsync(f.fileno())


def line_sha256(entry: LedgerEntry) -> str:
    return sha256_hex((entry.line if entry.line is not None else entry.to_line()).rstrip("\n"))


def check_ledger_chain(entries: list[LedgerEntry]) -> tuple[list[str], int]:
    """(problems, number of unchained lines). Lines written before the chain existed carry no ``prev_line_sha256``;
    they may only come first: once a line is chained, every later one must be."""
    errors: list[str] = []
    unchained, started = 0, False
    for i, e in enumerate(entries):
        if e.prev_line_sha256 is None:
            unchained += 1
            if started:
                errors.append(f"{e.run_id}: LEDGER.md line has no prev_line_sha256 after the chain began")
            continue
        started = True
        want = line_sha256(entries[i - 1]) if i else ZERO_HASH
        if e.prev_line_sha256 != want:
            errors.append(f"{e.run_id}: LEDGER.md chain is broken here (a line before it was edited, removed, "
                          "inserted or reordered)")
    return errors, unchained


def parse_ledger(path: str | Path) -> list[LedgerEntry]:
    """Entries in file order. Raises ValueError on a malformed row."""
    path = Path(path)
    if not path.exists():
        return []
    out: list[LedgerEntry] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and (cells[0] == "run_id" or set(cells[0]) <= {"-", ":"}):
            continue
        if len(cells) < 3:
            raise ValueError(f"{path.name}:{lineno}: expected at least run_id, trace_last_hash, date")
        cells += [""] * (len(LEDGER_COLUMNS) - len(cells))
        n = cells[3]
        if n and not n.isdigit():
            raise ValueError(f"{path.name}:{lineno}: n_events is not a number")
        out.append(LedgerEntry(cells[0], cells[1], cells[2], int(n) if n else None,
                               cells[4] or None, cells[5] or None, cells[6] or None, line))
    return out
