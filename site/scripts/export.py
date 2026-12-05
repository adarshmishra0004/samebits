#!/usr/bin/env python3
"""Export the study's files into the static bundle the dashboard reads (site/public/data/).

Reads (docs/CONTRACTS.md): <root>/data/items.parquet, <root>/runs/*/{run.json,trace.jsonl[.zst],results.jsonl},
<root>/artifacts/*/*.manifest.json, <root>/runs/api_ledger.jsonl, <root>/configs/api_budget.yaml.

Writes to <out>:
    meta.json          source ("fixture" | "real"), generated_utc, counts. The dashboard shows a banner unless source == "real".
    items.parquet      verbatim copy of <root>/data/items.parquet (queried in the browser by DuckDB-WASM)
    runs.json          every run.json plus a `derived` block (progress, status, tok/s, memory, canary...)
    artifacts.json     every artifact manifest
    configs.json       one row per config_id (model, runtime, quant, tier, bpw_all, calibrated)
    ledger.json        Gemini spend: caps from api_budget.yaml, totals per phase, entries
    episodes/<run_id>/<slug>.json   one slim slice per episode (turns, parsed calls, diagnostics) for the Item diff view

Traces are streamed and sliced per episode, so memory stays small even for big runs. Unchanged
runs are skipped on re-export (cache in <out>/.export-cache.json), so --watch is cheap.

The source is "fixture" when <root>/FIXTURE exists. Absolute paths are never written into the bundle.

Usage: export.py --root .. --out public/data [--watch SECONDS] [--force]
"""
from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import yaml
import zstandard

SCHEMA = "dashboard-data/1"
MAX_TEXT = 6000      # per message / raw call, characters
RUN_ID_RE = re.compile(r"^(\d{8}T\d{6})-(.+?)_(gguf|mlx)_(.+)-s(\d+)-(bfcl|tau2|statecarry|canary)$")


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json_atomic(path: Path, obj: Any, compact: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":") if compact else None, indent=None if compact else 1))
    tmp.replace(path)


def read_lines(path: Path) -> Iterator[str]:
    """Stream the lines of a .jsonl or .jsonl.zst file."""
    if path.suffix == ".zst":
        with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as r:
            yield from io.TextIOWrapper(r, encoding="utf-8")
    else:
        with path.open(encoding="utf-8") as f:
            yield from f


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for ln in read_lines(path):
        ln = ln.strip()
        if ln:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass   # a partially written last line of a live file
    return out


def trunc(s: Any) -> Any:
    if isinstance(s, str) and len(s) > MAX_TEXT:
        return s[:MAX_TEXT] + f"… [{len(s) - MAX_TEXT} more characters not shown]"
    return s


def slug(episode_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", episode_id)


def size_b_from_model(model: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)b$", model)
    return float(m.group(1)) if m else None


# --------------------------------------------------------------------------- per-run processing

def incoming_messages(messages: list[dict], turn: int) -> list[dict]:
    """The messages the model had not seen on the previous turn: everything after the last assistant message
    (turn > 0), or the whole prompt (turn 0)."""
    if turn > 0:
        last_a = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
        msgs = messages[last_a + 1:]
    else:
        msgs = messages
    out = []
    for m in msgs:
        mm = {"role": m.get("role"), "content": trunc(m.get("content"))}
        if m.get("tool_calls"):
            mm["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            mm["tool_call_id"] = m["tool_call_id"]
        out.append(mm)
    return out


def slim_tools(tools: list[dict] | None) -> list[dict]:
    out = []
    for t in tools or []:
        f = t.get("function", t)
        out.append({"name": f.get("name"), "description": trunc(f.get("description")), "parameters": f.get("parameters")})
    return out


def slim_turn(ev: dict) -> dict:
    parsed = ev.get("parsed") or {}
    diag = ev.get("diagnostics") or {}
    calls = [{"name": c.get("name"), "arguments": c.get("arguments"), "format": c.get("format"),
              "errors": c.get("errors") or [], "raw": trunc(c.get("raw"))} for c in parsed.get("calls") or []]
    out_ids = ev.get("output_ids") or []
    return {
        "turn": ev.get("turn"), "seq": ev.get("seq"),
        "incoming": incoming_messages((ev.get("request") or {}).get("messages") or [], ev.get("turn") or 0),
        "text": trunc(ev.get("text")), "content": trunc(parsed.get("content")), "reasoning": trunc(parsed.get("reasoning")),
        "calls": calls, "errors": diag.get("errors") or parsed.get("errors") or [], "strict_ok": diag.get("strict_ok"),
        "finish_reason": ev.get("finish_reason"), "prompt_tokens": ev.get("prompt_tokens"), "completion_tokens": len(out_ids),
        "prompt_ms": ev.get("prompt_ms"), "decode_ms": ev.get("decode_ms"), "wall_ms": ev.get("wall_ms"),
        "peak_memory_gb": ev.get("peak_memory_gb"), "hash": ev.get("hash"),
    }


def trace_path(rdir: Path) -> Path | None:
    for name in ("trace.jsonl.zst", "trace.jsonl"):
        if (rdir / name).exists():
            return rdir / name
    return None


def run_peak_gb(run: dict | None, from_events: float | None) -> float | None:
    """The peak memory of the process that holds the model: ``run.json`` ``memory`` (decision 18), the same measure in
    both runtimes. Runs from before that record (and runs still going) only have the MLX per-event peak."""
    mem = (run or {}).get("memory")
    if not isinstance(mem, dict):
        return from_events
    n = (mem.get("model_process") or {}).get("peak_bytes")
    return round(n / 1e9, 3) if n else None


def process_run(rdir: Path, out_dir: Path, write_episodes: bool) -> dict:
    """Stream one run's trace; return the derived stats and (optionally) write per-episode slices."""
    run_id = rdir.name
    run_path = rdir / "run.json"
    try:
        run = json.loads(run_path.read_text()) if run_path.exists() else None
    except json.JSONDecodeError:
        run = None   # being written right now: treat as "no run.json yet" for this pass
    results = read_jsonl(rdir / "results.jsonl")
    res_by_ep = {r.get("episode_id"): r for r in results}
    tpath = trace_path(rdir)

    ep_events: dict[str, list[dict]] = {}
    ep_first: dict[str, dict] = {}
    n_events = 0
    closed = False
    first_ts = last_ts = None
    tok = dec_s = ptok = pre_s = wall_s = 0.0
    peak = None
    malformed_events = 0
    if tpath:
        for ln in read_lines(tpath):
            ln = ln.strip()
            if not ln:
                continue
            try:
                ev = json.loads(ln)
            except json.JSONDecodeError:
                continue   # partially written last line of a live file
            if ev.get("schema") == "trace-close/1":
                closed = True
                continue
            n_events += 1
            ts = ev.get("ts")
            if isinstance(ts, (int, float)):
                first_ts = ts if first_ts is None else min(first_ts, ts)
                last_ts = ts if last_ts is None else max(last_ts, ts)
            tok += len(ev.get("output_ids") or [])
            dec_s += (ev.get("decode_ms") or 0) / 1000
            ptok += ev.get("prompt_tokens") or 0
            pre_s += (ev.get("prompt_ms") or 0) / 1000
            wall_s += (ev.get("wall_ms") or 0) / 1000
            pm = ev.get("peak_memory_gb")
            if isinstance(pm, (int, float)):
                peak = pm if peak is None else max(peak, pm)
            d = ev.get("diagnostics") or {}
            if d.get("errors") or any(c.get("errors") for c in d.get("calls") or []):
                malformed_events += 1
            if write_episodes and ev.get("episode_id"):
                eid = ev["episode_id"]
                ep_events.setdefault(eid, []).append(slim_turn(ev))
                ep_first.setdefault(eid, ev)

    if write_episodes:
        edir = out_dir / "episodes" / run_id
        if edir.exists():
            shutil.rmtree(edir)
        seen: dict[str, str] = {}
        for eid, turns in ep_events.items():
            s = slug(eid)
            if s in seen and seen[s] != eid:
                raise SystemExit(f"episode slug collision in {run_id}: {eid!r} vs {seen[s]!r}")
            seen[s] = eid
            first = ep_first[eid]
            res = res_by_ep.get(eid)
            write_json_atomic(edir / f"{s}.json", {
                "schema": "episode-slice/1", "episode_id": eid, "run_id": run_id,
                "config_id": (run or {}).get("config_id") or first.get("config"), "bench": first.get("bench"),
                "item_id": first.get("item_id"), "category": (res or {}).get("category"), "seed": (res or {}).get("seed"),
                "result": res, "tools": slim_tools((first.get("request") or {}).get("tools")),
                "turns": sorted(turns, key=lambda t: t.get("seq") or 0),
            })

    ident = {}
    m = RUN_ID_RE.match(run_id)
    if m and not run:
        ident = {"config_id": f"{m.group(2)}/{m.group(3)}/{m.group(4)}", "seed": int(m.group(5)), "bench": m.group(6)}
    n_total = ((run or {}).get("item_list") or {}).get("n")
    n_done = len(results)
    ended = (run or {}).get("ended_utc")
    if run is None or not ended or (tpath is not None and not closed):
        status = "running"
    elif n_total is not None and n_done < n_total:
        status = "aborted"
    else:
        status = "done"
    derived = {
        "status": status, "has_run_json": run is not None, "trace_closed": closed, "trace_file": tpath.name if tpath else None,
        "n_total": n_total, "n_done": n_done, "n_success": sum(1 for r in results if r.get("success")),
        "n_events": n_events, "first_event_ts": first_ts, "last_event_ts": last_ts,
        "decode_tps": round(tok / dec_s, 2) if dec_s > 0 else None,
        "prefill_tps": round(ptok / pre_s, 1) if pre_s > 0 else None,
        "peak_mem_gb": run_peak_gb(run, peak), "wall_s": round(wall_s, 1), "malformed_events": malformed_events,
        "retries_n": len((run or {}).get("retries") or []),
        "sim_cost_usd": round(sum(r.get("sim_cost_usd") or 0 for r in results), 5) if any("sim_cost_usd" in r for r in results) else None,
        **ident,
    }
    return {"run": run or {"schema": "run/1", "run_id": run_id, **ident}, "derived": derived}


def signature(rdir: Path) -> list:
    sig = []
    for name in ("run.json", "results.jsonl", "trace.jsonl", "trace.jsonl.zst"):
        p = rdir / name
        if p.exists():
            st = p.stat()
            sig.append([name, st.st_size, st.st_mtime_ns])
    return sig


# --------------------------------------------------------------------------- other inputs

def load_ledger(root: Path) -> dict:
    budget_path = root / "configs" / "api_budget.yaml"
    budget = yaml.safe_load(budget_path.read_text()) if budget_path.exists() else {}
    rel = (budget or {}).get("ledger") or "runs/api_ledger.jsonl"
    lpath = root / rel
    entries = []
    for r in read_jsonl(lpath):
        def pick(*keys: str, default: Any = None) -> Any:
            for k in keys:
                if k in r and r[k] is not None:
                    return r[k]
            return default
        entries.append({
            "ts": pick("ts", "time", "timestamp"), "phase": pick("phase", default="unknown"), "model": pick("model"),
            "input_tokens": pick("input_tokens", "tokens_in", "prompt_tokens", default=0),
            "output_tokens": pick("output_tokens", "tokens_out", "completion_tokens", default=0),
            "cost_usd": float(pick("cost_usd", "est_cost_usd", "cost", default=0) or 0),
            "cache_hit": bool(pick("cache_hit", "cached", "cache", default=False)),
        })
    totals: dict[str, dict] = {}
    for e in entries:
        t = totals.setdefault(e["phase"], {"spent_usd": 0.0, "calls": 0, "cache_hits": 0})
        t["calls"] += 1
        t["cache_hits"] += int(e["cache_hit"])
        t["spent_usd"] = round(t["spent_usd"] + e["cost_usd"], 6)
    return {"found": lpath.exists(), "provider": (budget or {}).get("provider"), "model": (budget or {}).get("model"),
            "caps_usd": (budget or {}).get("caps_usd") or {}, "totals": totals, "entries": entries}


def load_artifacts(root: Path) -> list[dict]:
    out = []
    for p in sorted((root / "artifacts").glob("*/*.manifest.json")):
        try:
            out.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            print(f"warning: unreadable manifest {p.name}", file=sys.stderr)
    return out


def build_configs(artifacts: list[dict], runs: list[dict], plan: dict | None = None) -> list[dict]:
    cfgs: dict[str, dict] = {}
    for a in artifacts:
        cid = a.get("config_id")
        if not cid:
            continue
        model, runtime, quant = cid.split("/", 2)
        cfgs[cid] = {"config_id": cid, "model": model, "runtime": runtime, "quant": quant, "tier": a.get("tier"),
                     "bpw_all": a.get("bpw_all"), "calibrated": a.get("calibration") is not None,
                     "size_b": size_b_from_model(model), "has_manifest": True, "status": a.get("status")}
    for r in runs:
        cid = r["run"].get("config_id")
        if cid and cid not in cfgs:
            model, runtime, quant = cid.split("/", 2)
            cfgs[cid] = {"config_id": cid, "model": model, "runtime": runtime, "quant": quant, "tier": None, "bpw_all": None,
                         "calibrated": bool(re.search(r"imat|dwq", quant)), "size_b": size_b_from_model(model), "has_manifest": False, "status": None}
    for cell in (plan or {}).get("cells", []):          # planned but not built yet (DWQ): still a row, flagged "not_built"
        cid = cell["config_id"]
        if cid not in cfgs:
            model, runtime, quant = cid.split("/", 2)
            cfgs[cid] = {"config_id": cid, "model": model, "runtime": runtime, "quant": quant, "tier": None, "bpw_all": None,
                         "calibrated": bool(re.search(r"imat|dwq", quant)), "size_b": size_b_from_model(model),
                         "has_manifest": False, "status": "not_built"}
    return sorted(cfgs.values(), key=lambda c: (c["size_b"] or 0, c["runtime"], c["bpw_all"] or 0, c["quant"]))


# --------------------------------------------------------------------------- main

def build_plan(root: Path, spec: str = "configs/study.yaml") -> dict | None:
    """What the study intends to run, from ``configs/study.yaml`` (tiers, benches, seeds, items per model): the
    dashboard's "planned cells". Uses the runner's own planner, so it can never disagree with ``samebits run``.
    ``spec`` names another run spec of the repository (the pilot: ``configs/pilot.yaml``).
    None when the repository has no such spec (the fixture) or the ``samebits`` package is not importable."""
    spec_path = root / spec
    if not spec_path.exists():
        return None
    try:
        from samebits.ledger import Layout
        from samebits.runner import RunSpec, load_items, plan_runs, unbuilt_reason
    except ImportError:
        return None
    layout, spec_obj = Layout.at(root), RunSpec.from_yaml(spec_path)
    reasons: dict[str, str | None] = {}
    cells = []
    for c in plan_runs(spec_obj, layout):
        if c.config_id not in reasons:
            reasons[c.config_id] = unbuilt_reason(layout, c.config_id)
        n = load_items(root / c.items, c.config_id.split("/")[0])[1]["n"]
        cells.append({"tier": c.tier, "config_id": c.config_id, "bench": c.bench, "seed": c.seed, "priority": c.priority,
                      "n_items": n, "built": reasons[c.config_id] is None, "reason": reasons[c.config_id]})
    tiers = [{"name": t.name, "priority": t.priority, "note": t.note} for t in spec_obj.all_tiers()]
    return {"schema": "plan/1", "source": spec, "name": spec_obj.name, "tiers": tiers, "cells": cells}


def export_once(root: Path, out: Path, force: bool, output_root: Path | None = None, spec: str = "configs/study.yaml") -> dict:
    """``output_root``: where runs/ and data/ are (the pilot: <root>/pilot); artifacts, configs and the Gemini ledger stay at ``root``."""
    data_root = output_root or root
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / ".export-cache.json"
    cache = {} if force or not cache_path.exists() else json.loads(cache_path.read_text())
    new_cache: dict[str, Any] = {}

    runs_dir = data_root / "runs"
    # folders starting with "_" are not runs (scratch and evidence folders such as runs/_p1-bench-evidence)
    run_dirs = sorted(d for d in runs_dir.iterdir() if d.is_dir() and not d.name.startswith("_")) if runs_dir.exists() else []
    runs: list[dict] = []
    for rdir in run_dirs:
        sig = signature(rdir)
        c = cache.get(rdir.name)
        if c and c["sig"] == sig and (out / "episodes" / rdir.name).exists():
            res = c["res"]
        else:
            res = process_run(rdir, out, write_episodes=True)
        new_cache[rdir.name] = {"sig": sig, "res": res}
        runs.append(res)
    # drop slices of runs that no longer exist
    ep_root = out / "episodes"
    if ep_root.exists():
        keep = {d.name for d in run_dirs}
        for d in ep_root.iterdir():
            if d.is_dir() and d.name not in keep:
                shutil.rmtree(d)

    artifacts = load_artifacts(root)
    plan = build_plan(root, spec)
    configs = build_configs(artifacts, runs, plan)
    ledger = load_ledger(root)
    items_src = data_root / "data" / "items.parquet"
    if items_src.exists():
        tmp = out / "items.parquet.tmp"
        shutil.copyfile(items_src, tmp)
        tmp.replace(out / "items.parquet")
    elif (out / "items.parquet").exists():
        (out / "items.parquet").unlink()

    is_fixture = (root / "FIXTURE").exists() or any("FIXTURE" in str(r["run"].get("machine", {}).get("chip", "")) for r in runs)
    n_eps = sum(r["derived"]["n_done"] for r in runs)
    meta = {"schema": SCHEMA, "source": "fixture" if is_fixture else "real", "generated_utc": now_iso(),
            "has_items": items_src.exists(), "has_plan": plan is not None, "counts": {"runs": len(runs), "episodes": n_eps, "configs": len(configs)}}
    write_json_atomic(out / "runs.json", runs)
    write_json_atomic(out / "artifacts.json", artifacts)
    write_json_atomic(out / "configs.json", configs)
    write_json_atomic(out / "ledger.json", ledger)
    if plan is not None:
        write_json_atomic(out / "plan.json", plan)
    elif (out / "plan.json").exists():
        (out / "plan.json").unlink()
    write_json_atomic(out / "meta.json", meta, compact=False)   # meta last: it is the "bundle is complete" marker
    cache_path.write_text(json.dumps(new_cache, separators=(",", ":")))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="repo root (or the fixture folder)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--watch", type=float, default=0, help="re-export every N seconds (live data collection)")
    ap.add_argument("--force", action="store_true", help="ignore the cache")
    ap.add_argument("--output-root", help="where runs/ and data/ are, relative to --root (the pilot: pilot); default: --root itself")
    ap.add_argument("--spec", default="configs/study.yaml", help="the run spec the planned cells come from (the pilot: configs/pilot.yaml)")
    a = ap.parse_args()
    root, out = Path(a.root).resolve(), Path(a.out)
    output_root = (root / a.output_root).resolve() if a.output_root else None
    while True:
        meta = export_once(root, out, a.force, output_root, a.spec)
        c = meta["counts"]
        print(f"export: source={meta['source']} runs={c['runs']} episodes={c['episodes']} configs={c['configs']} -> {out}", flush=True)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
