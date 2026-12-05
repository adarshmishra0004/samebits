"""Scoring: ``runs/`` -> ``data/items.parquet`` (docs/CONTRACTS.md §7).

Scoring is a pure function of the closed runs it finds (their ``run.json``, ``results.jsonl``
and hash-chained trace) and of the artifact manifests those runs name by hash. It never calls a
model and never reads the clock, so deleting ``data/`` and rescoring reproduces the file byte
for byte; ``samebits verify`` relies on that.

One row per episode. The outcome (``success``) is the benchmark's official verdict from
``results.jsonl``. Everything else is computed here from the trace plus ``expected``.

``expected`` (written by the benchmark adapter, CONTRACTS §6, docs/METRICS.md) is read as follows::

    expected = {
        "calls":         [{"name": str, "arguments": {...}, "compare_args": [str, ...]?}, ...],
                                      # ground-truth tool calls; [] = none needed; null/absent = no ground truth
        "needs_tool":    bool,        # optional; default: calls is non-empty
        "allowed_tools": [str, ...],  # optional extra tool names that are not "wrong" (e.g. read-only lookups)
        "arg_calls":     [call, ...], # optional; the calls arg_exact is computed over (default: all of ``calls``).
                                      # tau2: only the state-changing actions; [] = no such call, arg_exact is null
        "arg_exact":     bool|null,   # optional; the benchmark's own verdict on the arguments. A key that is PRESENT
                                      # (even null) replaces the generic comparison; null = not defined for this item
        "wrong_tool":    null,        # optional; null = not defined for this item (present = replaces the computation)
        "injected_error": bool,       # optional; a tool error was injected into the episode (recovery metric)
        "raw":           ...,         # the benchmark's original ground truth; not read here
    }

``compare_args`` on a call restricts the argument comparison to those names (the official scorer's own rule,
used by tau2). Without ``expected.calls`` and ``expected.needs_tool`` the decision columns are null.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .ledger import ChainReport, Layout, canonical, iter_checked, find_trace, sha256_file, sha256_hex, split_config_id
from .manifest import load_artifact_manifest, read_json

SCORE_VERSION = 3   # 2: expected.arg_exact / wrong_tool overrides, compare_args. 3: peak memory from run.json (decision 18)
LOOP_REPEATS = 3                       # the same (tool, arguments) call this many times = a loop
NOT_MODEL_BEHAVIOUR = {"tool_choice_unenforced"}   # harness diagnostics: not counted as malformed output
BENCH_IGNORED = {"canary"}

SCHEMA = pa.schema([
    ("run_id", pa.string()), ("config_id", pa.string()), ("model", pa.string()), ("size_b", pa.float64()),
    ("runtime", pa.string()), ("quant", pa.string()), ("tier", pa.string()), ("bpw_all", pa.float64()),
    ("bench", pa.string()), ("category", pa.string()), ("item_id", pa.string()), ("seed", pa.int64()),
    ("success", pa.bool_()), ("strict_success", pa.bool_()),
    ("needs_tool", pa.bool_()), ("called_tool", pa.bool_()), ("wrong_tool", pa.bool_()),
    ("hallucinated_tool", pa.bool_()), ("arg_exact", pa.bool_()),
    ("malformed", pa.bool_()), ("malformed_kinds", pa.list_(pa.string())),
    ("n_turns", pa.int64()), ("loop", pa.bool_()), ("recovered", pa.bool_()),
    ("ctx_tokens_max", pa.int64()),
    ("prefill_tps", pa.float64()), ("decode_tps", pa.float64()), ("peak_mem_gb", pa.float64()),
    ("proxy_peak_mem_gb", pa.float64()),
    ("sim_calls", pa.int64()), ("sim_cost_usd", pa.float64()),
    ("trace_first_seq", pa.int64()), ("trace_last_seq", pa.int64()),
])

# Grouping of parser diagnostic codes into the families PLAN.md §3 (Tier 3) reports.
FORMAT_FAMILIES = {
    "unclosed_tag": {"unclosed_function", "unclosed_parameter", "unclosed_tool_call", "unclosed_think"},
    "bad_json": {"bad_json", "empty_tool_call"},
    "type_error": {"type_error", "enum_violation", "missing_required", "unknown_parameter", "duplicate_parameter"},
    "drift": {"json_format", "missing_tool_call_wrapper", "text_after_tool_call", "text_between_tool_calls",
              "unexpected_think", "tool_call_without_tools"},
    "hallucinated_tool": {"unknown_tool"},
}


class ScoreError(Exception):
    """Inputs are inconsistent or damaged; scoring refuses to produce a table."""


# ------------------------------------------------------------------ small pure helpers
def typed_equal(a: Any, b: Any) -> bool:
    """Exact JSON equality, but bool is not a number and 1 == 1.0."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if a is None or b is None:
        return a is b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b))
    return False


def _args(call: dict[str, Any]) -> Any:
    return call.get("arguments", call.get("args", {}))


def call_matches(exp: dict[str, Any], got: dict[str, Any]) -> bool:
    """Same name and exactly equal typed arguments. If the expected call lists ``compare_args``, only those
    argument names are compared (a missing one counts as null, like tau2's own comparison)."""
    if got.get("name") != exp.get("name"):
        return False
    ea, ga = _args(exp), _args(got)
    keys = exp.get("compare_args")
    if keys is None:
        return typed_equal(ga, ea)
    ea, ga = ea or {}, ga or {}
    return all(typed_equal(ga.get(k), ea.get(k)) for k in keys)


def all_expected_calls_made(expected: list[dict[str, Any]], made: list[dict[str, Any]]) -> bool:
    """Every expected call has a distinct made call with the same name and exactly equal arguments."""
    pool = list(made)
    for exp in expected:
        for i, got in enumerate(pool):
            if call_matches(exp, got):
                del pool[i]
                break
        else:
            return False
    return True


def error_kind(code: str) -> str:
    """``type_error:city`` -> ``type_error``."""
    return code.split(":", 1)[0]


def size_from_model(model: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)b$", model)
    return float(m.group(1)) if m else None


# ------------------------------------------------------------------ per-episode accumulation
@dataclass
class EpisodeTrace:
    seqs: list[int] = field(default_factory=list)
    prompt_tokens: list[int] = field(default_factory=list)
    out_tokens: list[int] = field(default_factory=list)
    prompt_ms: float = 0.0
    decode_ms: float = 0.0
    decode_steps: int = 0        # forward steps that decode_ms covers (backends/base.py GenResult)
    peak_mem: float | None = None
    strict_ok: bool = True
    kinds: set[str] = field(default_factory=set)
    calls: list[dict[str, Any]] = field(default_factory=list)       # {name, arguments, errors}
    hallucinated: bool = False

    def add(self, e: dict[str, Any]) -> None:
        self.seqs.append(e["seq"])
        n_out = len(e.get("output_ids") or [])
        self.prompt_tokens.append(int(e.get("prompt_tokens") or 0))
        self.out_tokens.append(n_out)
        self.prompt_ms += float(e.get("prompt_ms") or 0.0)
        self.decode_ms += float(e.get("decode_ms") or 0.0)
        steps = (e.get("extra") or {}).get("decode_steps")
        self.decode_steps += int(steps) if steps is not None else n_out     # older traces: the token count
        mem = e.get("peak_memory_gb")
        if mem is not None:
            self.peak_mem = float(mem) if self.peak_mem is None else max(self.peak_mem, float(mem))
        diag = e.get("diagnostics") or {}
        if not diag.get("strict_ok", True):
            self.strict_ok = False
        codes = list(diag.get("errors") or [])
        for c in diag.get("calls") or []:
            codes += c.get("errors") or []
        self.kinds |= {error_kind(c) for c in codes} - NOT_MODEL_BEHAVIOUR
        if "tool_call_without_tools" in codes:
            self.hallucinated = True
        parsed_calls = (e.get("parsed") or {}).get("calls") or []
        for c in parsed_calls:
            if c.get("name"):  # the proxy only hands calls with a name to the benchmark
                self.calls.append({"name": c["name"], "arguments": c.get("arguments") or {},
                                   "errors": list(c.get("errors") or [])})
                if "unknown_tool" in (c.get("errors") or []):
                    self.hallucinated = True


def _tps(tokens: int, ms: float) -> float | None:
    return round(1000.0 * tokens / ms, 6) if ms > 0 and tokens > 0 else None


def episode_row(res: dict[str, Any], tr: EpisodeTrace | None) -> dict[str, Any]:
    """The metric columns of one episode (everything except the run/config/item identity)."""
    tr = tr or EpisodeTrace()
    success = bool(res.get("success"))
    expected: dict[str, Any] = res.get("expected") if isinstance(res.get("expected"), dict) else {}
    exp_calls = expected.get("calls")
    has_calls = isinstance(exp_calls, list)

    needs_tool: bool | None = None
    wrong: bool | None = None
    arg_exact: bool | None = None
    if expected.get("needs_tool") is not None:
        needs_tool = bool(expected["needs_tool"])
    elif has_calls:
        needs_tool = bool(exp_calls)
    if has_calls:
        names = {c.get("name") for c in exp_calls} | set(expected.get("allowed_tools") or [])
        wrong = any(c["name"] not in names and "unknown_tool" not in c["errors"] for c in tr.calls)
        arg_calls = expected["arg_calls"] if isinstance(expected.get("arg_calls"), list) else exp_calls
        arg_exact = all_expected_calls_made(arg_calls, tr.calls) if arg_calls else None
    # the benchmark's own verdict, or an explicit "not defined for this item" (null), wins over the generic rule
    if "wrong_tool" in expected:
        wrong = None if expected["wrong_tool"] is None else bool(expected["wrong_tool"])
    if "arg_exact" in expected:
        arg_exact = None if expected["arg_exact"] is None else bool(expected["arg_exact"])

    repeats = Counter(canonical([c["name"], c["arguments"]]) for c in tr.calls)
    injected = expected.get("injected_error")
    return {
        "success": success,
        "strict_success": success and tr.strict_ok,
        "needs_tool": needs_tool,
        "called_tool": bool(tr.calls),
        "wrong_tool": wrong,
        "hallucinated_tool": tr.hallucinated,
        "arg_exact": arg_exact,
        "malformed": bool(tr.kinds),
        "malformed_kinds": sorted(tr.kinds),
        "n_turns": len(tr.seqs),
        "loop": bool(repeats) and max(repeats.values()) >= LOOP_REPEATS,
        "recovered": success if injected else None,
        "ctx_tokens_max": max((p + o for p, o in zip(tr.prompt_tokens, tr.out_tokens)), default=None),
        "prefill_tps": _tps(sum(tr.prompt_tokens), tr.prompt_ms),
        "decode_tps": _tps(tr.decode_steps, tr.decode_ms),
        "peak_mem_gb": tr.peak_mem,        # score_run replaces both from run.json ``memory`` (run_memory)
        "proxy_peak_mem_gb": None,
        "sim_calls": res.get("sim_calls"),
        "sim_cost_usd": res.get("sim_cost_usd"),
        "trace_first_seq": min(tr.seqs) if tr.seqs else None,
        "trace_last_seq": max(tr.seqs) if tr.seqs else None,
    }


def run_memory(meta: dict[str, Any], runtime: str) -> dict[str, float | None]:
    """The two memory columns of a run, in GB (1e9 bytes), from ``run.json`` ``memory`` (decision 18; procinfo.py).
    ``peak_mem_gb`` is the process that holds the model, ``proxy_peak_mem_gb`` the proxy of a GGUF run. Both are per
    run, so every episode of the run carries them. A value that was recorded as unmeasured stays null; runs from
    before the record existed return nothing, and keep the per-event peak (MLX only) with a null proxy column."""
    mem = meta.get("memory")
    if not isinstance(mem, dict):
        return {}

    def gb(part: Any) -> float | None:
        n = part.get("peak_bytes") if isinstance(part, dict) else None
        return round(n / 1e9, 6) if n else None

    return {"peak_mem_gb": gb(mem.get("model_process")),
            "proxy_peak_mem_gb": gb(mem.get("proxy")) if runtime == "gguf" else None}


# ------------------------------------------------------------------ reading a run
def read_results(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            raise ScoreError(f"{path}:{lineno}: not valid JSON ({e.msg})") from e
        for k in ("episode_id", "item_id", "success"):
            if k not in r:
                raise ScoreError(f"{path}:{lineno}: results line lacks '{k}'")
        if r["episode_id"] in seen:
            raise ScoreError(f"{path}:{lineno}: duplicate episode_id {r['episode_id']}")
        seen.add(r["episode_id"])
        rows.append(r)
    return rows


def collect_episodes(trace_path: Path) -> tuple[dict[str, EpisodeTrace], ChainReport, int]:
    """Stream a trace once. Returns ({episode_id: EpisodeTrace}, chain report, n events without an episode)."""
    rep = ChainReport(str(trace_path))
    eps: dict[str, EpisodeTrace] = {}
    orphans = 0
    for e in iter_checked(trace_path, rep):
        if e.get("bench") in BENCH_IGNORED:
            continue
        ep = e.get("episode_id")
        if not ep:
            orphans += 1
            continue
        eps.setdefault(ep, EpisodeTrace()).add(e)
    return eps, rep, orphans


@dataclass
class RunScore:
    run_id: str
    rows: list[dict[str, Any]]
    orphan_events: int
    episodes_without_results: list[str]
    results_sha256: str
    trace_last_hash: str


def score_run(layout: Layout, run_dir: Path) -> RunScore:
    meta = read_json(run_dir / "run.json")
    run_id = meta["run_id"]
    trace = find_trace(run_dir)
    if trace is None or trace.suffix != ".zst":
        raise ScoreError(f"{run_id}: no closed trace (trace.jsonl.zst)")
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        raise ScoreError(f"{run_id}: results.jsonl is missing")

    manifest, manifest_sha = load_artifact_manifest(layout, meta["config_id"])
    if meta.get("artifact_manifest_sha256") != manifest_sha:
        raise ScoreError(f"{run_id}: artifact manifest hash differs from run.json "
                         f"({meta.get('artifact_manifest_sha256')} vs {manifest_sha})")
    model, runtime, quant = split_config_id(meta["config_id"])

    eps, rep, orphans = collect_episodes(trace)
    if not rep.ok:
        raise ScoreError(f"{run_id}: trace chain is invalid: {rep.errors[0]}")
    results = read_results(results_path)
    known = {r["episode_id"] for r in results}

    rows = []
    for r in results:
        m = {**episode_row(r, eps.get(r["episode_id"])), **run_memory(meta, runtime)}
        rows.append({
            "run_id": run_id, "config_id": meta["config_id"], "model": model, "size_b": size_from_model(model),
            "runtime": runtime, "quant": quant,
            "tier": (manifest or {}).get("tier"), "bpw_all": (manifest or {}).get("bpw_all"),
            "bench": meta["bench"], "category": r.get("category"), "item_id": str(r["item_id"]),
            "seed": int(r.get("seed", meta["seed"])),
            **m,
        })
    return RunScore(run_id, rows, orphans, sorted(set(eps) - known), sha256_file(results_path),
                    rep.close_last_hash or "")


def closed_run_dirs(layout: Layout) -> list[Path]:
    out = []
    for d in layout.run_dirs():
        try:
            if read_json(d / "run.json").get("status") == "closed":
                out.append(d)
        except (OSError, json.JSONDecodeError):
            continue  # verify reports damaged run.json files; scoring only needs the readable ones
    return out


def score_runs(layout: Layout) -> tuple[pa.Table, list[RunScore]]:
    """Score every closed run under ``layout.runs``."""
    scores = [score_run(layout, d) for d in closed_run_dirs(layout)]
    rows = sorted((r for s in scores for r in s.rows), key=lambda r: (r["run_id"], r["item_id"], r["seed"]))
    inputs = [[s.run_id, s.trace_last_hash, s.results_sha256] for s in sorted(scores, key=lambda s: s.run_id)]
    meta = {b"samebits_score_version": str(SCORE_VERSION).encode(),
            b"samebits_inputs_sha256": sha256_hex(canonical(inputs)).encode()}
    table = pa.Table.from_pylist(rows, schema=SCHEMA) if rows else SCHEMA.empty_table()
    return table.replace_schema_metadata(meta), scores


def write_items(layout: Layout, out: str | Path | None = None) -> tuple[Path, pa.Table]:
    """Rescore and write the Parquet file. Deterministic: same inputs, same bytes."""
    table, _ = score_runs(layout)
    out = Path(out) if out else layout.items_parquet
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=9, use_dictionary=True,
                   write_statistics=True, data_page_version="2.0", row_group_size=1 << 20)
    tmp.replace(out)
    return out, table
