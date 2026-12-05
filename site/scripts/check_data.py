#!/usr/bin/env python3
"""Check a data root against docs/CONTRACTS.md §1 and §3-§7. Works on the fixture and on the real repo root.

    python scripts/check_data.py                 # checks site/fixture
    python scripts/check_data.py --root ..       # checks the real repo (what the exporter will read)

Exit code 1 if anything is violated. This is a dashboard-side guard, not `samebits verify`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
import zstandard

ITEMS_COLS = ["run_id", "config_id", "model", "size_b", "runtime", "quant", "tier", "bpw_all", "bench", "category", "item_id", "seed",
              "success", "strict_success", "needs_tool", "called_tool", "wrong_tool", "hallucinated_tool", "arg_exact", "malformed",
              "malformed_kinds", "n_turns", "loop", "recovered", "ctx_tokens_max", "prefill_tps", "decode_tps", "peak_mem_gb", "proxy_peak_mem_gb",
              "sim_calls", "sim_cost_usd", "trace_first_seq", "trace_last_seq"]
TRACE_SCHEMAS = ("trace/1", "trace/2")      # trace/1: the pilot's, still read; one file never mixes them
TRACE2_KEYS = ["prompt_n", "cache_n"]
REQUEST2_KEYS = ["messages_json", "tools_json"]
RUN_KEYS = ["schema", "run_id", "config_id", "bench", "seed", "artifact_manifest_sha256", "item_list", "sampling", "code", "env", "machine",
            "simulator", "canary_start", "canary_end", "started_utc", "ended_utc", "trace_last_hash", "retries"]
TRACE_KEYS = ["schema", "run_id", "bench", "item_id", "episode_id", "turn", "seq", "prev_hash", "hash"]
MANIFEST_KEYS = ["schema", "config_id", "tier", "source", "command", "tools", "files", "calibration", "n_params_total", "bpw_all",
                 "bpw_linear", "canary", "created_utc"]
RESULT_KEYS = ["episode_id", "item_id", "category", "seed", "official", "success", "n_model_calls", "expected"]
RUN_ID_RE = re.compile(r"^\d{8}T\d{6}-.+_(gguf|mlx)_.+-s\d+-(bfcl|tau2|statecarry|canary)$")
CONFIG_ID_RE = re.compile(r"^[a-z0-9.\-]+/(gguf|mlx)/[A-Za-z0-9_.\-]+$")
ZERO = "0" * 64


def canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent / "fixture"))
    ap.add_argument("--output-root", help="where runs/ and data/ are, relative to --root (the pilot: pilot); artifacts stay at --root")
    a = ap.parse_args()
    root = Path(a.root)
    data_root = (root / a.output_root) if a.output_root else root
    errs: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            errs.append(msg)

    # §7 items.parquet
    ip = data_root / "data" / "items.parquet"
    items = None
    if ip.exists():
        items = pq.read_table(ip)
        need(items.column_names == ITEMS_COLS, f"items.parquet columns differ from §7: {sorted(set(items.column_names) ^ set(ITEMS_COLS))}")
    else:
        errs.append("data/items.parquet missing")

    # §4 manifests
    configs = set()
    for p in (root / "artifacts").glob("*/*.manifest.json"):
        m = json.loads(p.read_text())
        need(all(k in m for k in MANIFEST_KEYS), f"{p.name}: missing keys {[k for k in MANIFEST_KEYS if k not in m]}")
        need(bool(CONFIG_ID_RE.match(m.get("config_id", ""))), f"{p.name}: bad config_id")
        configs.add(m.get("config_id"))

    # §3, §5, §6 per run
    run_rows = {}
    n_runs = 0
    for rdir in sorted(d for d in (data_root / "runs").iterdir() if d.is_dir() and not d.name.startswith("_")):
        n_runs += 1
        rid = rdir.name
        need(bool(RUN_ID_RE.match(rid)), f"{rid}: run_id pattern")
        run = json.loads((rdir / "run.json").read_text())
        need(all(k in run for k in RUN_KEYS), f"{rid}: run.json missing {[k for k in RUN_KEYS if k not in run]}")
        need(run["run_id"] == rid, f"{rid}: run.json run_id mismatch")
        need(run["config_id"] in configs, f"{rid}: no artifact manifest for {run['config_id']}")
        closed = run.get("ended_utc") is not None
        tp = rdir / ("trace.jsonl.zst" if (rdir / "trace.jsonl.zst").exists() else "trace.jsonl")
        need(tp.exists(), f"{rid}: no trace")
        if closed:
            need(tp.name.endswith(".zst"), f"{rid}: closed run should have trace.jsonl.zst")
        if tp.suffix == ".zst":
            lines = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(tp.open("rb")), encoding="utf-8").read().splitlines()
        else:
            lines = tp.read_text().splitlines()
        prev, n = ZERO, 0
        schema = None
        last_seq_by_ep: dict[str, int] = {}
        first_seq_by_ep: dict[str, int] = {}
        for i, ln in enumerate(lines):
            ev = json.loads(ln)
            if ev.get("schema") == "trace-close/1":
                need(i == len(lines) - 1, f"{rid}: close record not last")
                need(ev["n_events"] == n, f"{rid}: close n_events {ev['n_events']} != {n}")
                need(ev["last_hash"] == prev, f"{rid}: close last_hash != last event hash")
                need(run.get("trace_last_hash") == prev, f"{rid}: run.json trace_last_hash != chain end")
                continue
            need(all(k in ev for k in TRACE_KEYS), f"{rid}: event {i} missing {[k for k in TRACE_KEYS if k not in ev]}")
            schema = schema or ev["schema"]
            need(ev["schema"] in TRACE_SCHEMAS and ev["schema"] == schema and ev["seq"] == n, f"{rid}: seq/schema at {i}")
            if ev["schema"] == "trace/2":
                miss = [k for k in TRACE2_KEYS if k not in ev] + [k for k in REQUEST2_KEYS if k not in (ev.get("request") or {})]
                need(not miss, f"{rid}: trace/2 event {i} missing {miss}")
            need(ev["prev_hash"] == prev, f"{rid}: prev_hash broken at seq {n}")
            body = {k: v for k, v in ev.items() if k != "hash"}
            need(hashlib.sha256(canon(body).encode()).hexdigest() == ev["hash"], f"{rid}: hash mismatch at seq {n}")
            need(ev["episode_id"] == f"{ev['bench']}:{ev['item_id']}:s{run['seed']}", f"{rid}: episode_id format at seq {n}")
            first_seq_by_ep.setdefault(ev["episode_id"], n)
            last_seq_by_ep[ev["episode_id"]] = n
            prev, n = ev["hash"], n + 1
        if closed:
            need(lines and json.loads(lines[-1]).get("schema") == "trace-close/1", f"{rid}: closed run lacks close record")
        results = [json.loads(x) for x in (rdir / "results.jsonl").read_text().splitlines() if x.strip()]
        for r in results:
            need(all(k in r for k in RESULT_KEYS), f"{rid}: results line missing {[k for k in RESULT_KEYS if k not in r]}")
            if run["bench"] == "tau2":
                need(all(k in r for k in ("sim_calls", "sim_cache_hits", "sim_cost_usd")), f"{rid}: tau2 result lacks sim_* fields")
        run_rows[rid] = (run, {r["episode_id"] for r in results}, first_seq_by_ep, last_seq_by_ep)

    # cross-checks items <-> runs
    if items is not None:
        cols = {c: items.column(c).to_pylist() for c in ("run_id", "config_id", "bench", "item_id", "seed", "trace_first_seq", "trace_last_seq")}
        for i in range(items.num_rows):
            rid = cols["run_id"][i]
            if rid not in run_rows:
                errs.append(f"items row {i}: unknown run_id {rid}")
                continue
            run, eps, first, last = run_rows[rid]
            eid = f"{cols['bench'][i]}:{cols['item_id'][i]}:s{cols['seed'][i]}"
            need(eid in eps, f"{rid}: items row {eid} has no results line")
            need(first.get(eid) == cols["trace_first_seq"][i] and last.get(eid) == cols["trace_last_seq"][i], f"{rid}: {eid} trace seq range mismatch")
            need(cols["config_id"][i] == run["config_id"], f"{rid}: config_id mismatch for {eid}")

    if errs:
        print(f"FAILED: {len(errs)} violations (showing 25)")
        for e in errs[:25]:
            print("  -", e)
        return 1
    print(f"OK: {n_runs} runs, {items.num_rows if items is not None else 0} item rows, {len(configs)} manifests follow CONTRACTS §3-§7")
    return 0


if __name__ == "__main__":
    sys.exit(main())
