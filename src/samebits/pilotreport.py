"""The numbers of the pilot report: time per config x benchmark, a projection for every tier of the study, Gemini dollars,
the longest prompts, and the reference scores per category. A pure function of the pilot's closed runs, its Gemini ledger
and ``configs/study.yaml``: nothing is typed by hand.

    .venv/bin/python -m samebits.pilotreport --output-root pilot     # writes pilot/report_data.json and pilot/REPORT_TABLES.md

How the projection works (PLAN.md §6 asks for hours per tier before the grid is frozen):

* For every pilot episode, **episode seconds** = from the start of its first model call to the end of its last one (so it
  includes tool execution, the Gemini user simulator's latency and every prefill; not the server start).
* **Run overhead** = run wall time (``run.json`` started to ended) minus the sum of its episode seconds: loading the model,
  the canaries at the start and the end, closing the trace. It is paid once per cell in the main study too.
* A main-study cell is projected as overhead + sum over strata (BFCL category, tau2 domain, StateCarry bucket) of
  (the main item count of the stratum) x (this config's mean pilot episode seconds in that stratum). The pilot is a 10% sample
  stratified the same way, so every stratum has at least one pilot episode.
* A config that only had the P2 smoke run (T2, T3, T4: 3 BFCL and 3 StateCarry 4k items) takes the per-stratum rates of the
  T1 configs of the same model and runtime and is scaled by the ratio of its own time on those 6 items to theirs
  (reported with the figure; the unscaled value is kept for comparison).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import yaml

from .ledger import TRACE_SCHEMAS, ChainReport, Layout, find_trace, iter_checked, split_config_id
from .manifest import read_json
from .runner import RunSpec, load_items, plan_runs
from .score import closed_run_dirs

STRATUM_KEY = {"bfcl": "category", "tau2": "domain", "statecarry": "bucket"}
CTX = 65536                                   # Decision 15: the window for BFCL and tau2 until the pilot measures it
REFERENCES = {"qwen35-2b": ("qwen35-2b/gguf/BF16", "qwen35-2b/mlx/bf16"), "qwen35-4b": ("qwen35-4b/gguf/BF16", "qwen35-4b/mlx/bf16"),
              "qwen35-9b": ("qwen35-9b/gguf/Q8_0", "qwen35-9b/mlx/8bit")}
FLOOR, CEILING = 0.10, 0.95                   # Decision 11


def iso(s: str) -> float:
    from datetime import datetime, timezone

    return datetime.strptime(s.replace("Z", "+0000"), "%Y-%m-%dT%H:%M:%S%z").astimezone(timezone.utc).timestamp()


# ------------------------------------------------------------------ one run
PAUSE_S = 300.0         # a gap this long between two model calls is not work: the machine was suspended (lid closed, sleep) or stopped
PRE_PAUSE_S = 900.0     # the same before the first call of a run: loading a 9B model and the first canary may take minutes


def run_stats(d: Path) -> dict[str, Any]:
    """Time, speed and context numbers of one closed run. Pauses (see PAUSE_S) are taken out of the episode seconds and out of the
    run's wall time, and counted, so a closed laptop lid does not become a slow episode; ``pauses`` > 0 marks the run in the report."""
    meta = read_json(d / "run.json")
    results = [json.loads(x) for x in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    stratum = {r["episode_id"]: r["category"] for r in results}
    success = {r["episode_id"]: bool(r["success"]) for r in results}
    eps: dict[str, dict[str, float]] = {}
    tot = defaultdict(float)
    max_prompt, max_prompt_at, peak_mem = 0, None, None
    pauses: list[float] = []
    prev_end = iso(meta["started_utc"])
    first = True
    trace = find_trace(d)
    assert trace is not None
    for e in iter_checked(trace, ChainReport(str(trace))):
        if e.get("schema") not in TRACE_SCHEMAS:
            continue
        start = e["ts"] - (e.get("wall_ms") or 0) / 1000.0
        gap = start - prev_end
        prev_end, was_first, first = e["ts"], first, False
        paused = gap if gap > (PRE_PAUSE_S if was_first else PAUSE_S) else 0.0
        if paused:
            pauses.append(paused)
        if e.get("bench") == "canary":
            continue
        ep = eps.setdefault(e["episode_id"], {"start": start, "end": e["ts"], "calls": 0, "model_s": 0.0, "paused": 0.0})
        ep["end"], ep["calls"], ep["model_s"] = e["ts"], ep["calls"] + 1, ep["model_s"] + (e.get("wall_ms") or 0) / 1000.0
        if paused and ep["calls"] > 1:
            ep["paused"] += paused
        steps = (e.get("extra") or {}).get("decode_steps")
        tot["calls"] += 1
        tot["prompt_tokens"] += e.get("prompt_tokens") or 0
        tot["prompt_ms"] += e.get("prompt_ms") or 0.0
        tot["decode_steps"] += steps if isinstance(steps, (int, float)) else max(len(e.get("output_ids") or []) - 1, 0)
        tot["decode_ms"] += e.get("decode_ms") or 0.0
        tot["model_s"] += (e.get("wall_ms") or 0) / 1000.0
        if (e.get("prompt_tokens") or 0) > max_prompt:
            max_prompt, max_prompt_at = e["prompt_tokens"], {"episode_id": e["episode_id"], "turn": e.get("turn")}
        if isinstance(e.get("peak_memory_gb"), (int, float)):
            peak_mem = max(peak_mem or 0.0, float(e["peak_memory_gb"]))
    ep_s = {k: v["end"] - v["start"] - v["paused"] for k, v in eps.items()}
    wall = iso(meta["ended_utc"]) - iso(meta["started_utc"]) - sum(pauses)
    return {
        "run_id": meta["run_id"], "config_id": meta["config_id"], "bench": meta["bench"], "seed": meta["seed"],
        "model": split_config_id(meta["config_id"])[0], "runtime": split_config_id(meta["config_id"])[1],
        "items_path": meta["item_list"]["path"], "n_items": meta["item_list"]["n"], "ctx": (meta.get("server") or {}).get("ctx"),
        "retries": len(meta.get("retries") or []), "started_utc": meta["started_utc"], "ended_utc": meta["ended_utc"],
        "on_ac_power": (meta.get("machine") or {}).get("on_ac_power"), "pauses": len(pauses), "paused_s": sum(pauses),
        "wall_s": wall, "episodes": len(results), "successes": sum(success.values()),
        "episode_s": {k: ep_s[k] for k in ep_s}, "stratum": {k: stratum.get(k) for k in ep_s}, "calls": int(tot["calls"]),
        "bench_s": sum(ep_s.values()),
        "overhead_s": max(wall - sum(ep_s.values()), 0.0),     # run.json times have a 1 s resolution: a very short run can come out a hair negative
        "model_s": tot["model_s"],
        "prefill_tps": tot["prompt_tokens"] / (tot["prompt_ms"] / 1000.0) if tot["prompt_ms"] else None,
        "decode_tps": tot["decode_steps"] / (tot["decode_ms"] / 1000.0) if tot["decode_ms"] else None,
        "max_prompt_tokens": max_prompt, "max_prompt_at": max_prompt_at, "mlx_peak_gb": peak_mem,
        "sim_calls": sum(r.get("sim_calls") or 0 for r in results), "sim_cache_hits": sum(r.get("sim_cache_hits") or 0 for r in results),
        "sim_cost_usd": sum(r.get("sim_cost_usd") or 0.0 for r in results),
        "sim_by_domain": _by_domain(results),
    }


def _by_domain(results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in results:
        if "sim_calls" not in r:
            continue
        o = out.setdefault(r["category"], {"episodes": 0, "calls": 0, "hits": 0, "usd": 0.0})
        o["episodes"] += 1
        o["calls"] += r.get("sim_calls") or 0
        o["hits"] += r.get("sim_cache_hits") or 0
        o["usd"] += r.get("sim_cost_usd") or 0.0
    return out


def memory_by_run(layout: Layout, runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Peak resident size of the model server during each run, from ``<output root>/health/mem.jsonl`` (``scripts/mem_sampler.py``):
    llama-server (GGUF) or the proxy process (MLX loads the model there). Empty if the sampler did not run."""
    path = layout.out_root / "health" / "mem.jsonl"
    if not path.exists():
        return {}
    samples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            samples.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    out: dict[str, dict[str, float]] = {}
    for r in runs:
        lo, hi = iso(r["started_utc"]), iso(r["ended_utc"])
        inside = [s for s in samples if lo <= s["ts"] <= hi]
        if inside:
            out[r["run_id"]] = {"rss_gb": max((s.get("llama_gb") or 0) + (s.get("proxy_gb") or 0) for s in inside),
                                "swap_gb": max(s.get("swap_gb") or 0 for s in inside), "n_samples": len(inside)}
    return out


# ------------------------------------------------------------------ rates and projection
def is_smoke(stat: dict[str, Any]) -> bool:
    """Ran the P2 smoke list (``pilot_smoke_*.json``) rather than the 10% list."""
    return "smoke" in Path(stat["items_path"]).name


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def stratum_rates(stats: list[dict[str, Any]]) -> dict[str, float]:
    """Mean episode seconds per stratum over the given runs (all of one config and benchmark)."""
    by: dict[str, list[float]] = defaultdict(list)
    for s in stats:
        for k, sec in s["episode_s"].items():
            by[s["stratum"][k]].append(sec)
    return {k: mean(v) for k, v in by.items()}


def project_cell(rates: dict[str, float], overhead_s: float, counts: dict[str, int]) -> tuple[float, list[str]]:
    """Hours of one main cell: overhead + sum(count x rate). A stratum without a pilot rate is projected at the mean rate (and listed)."""
    fallback = mean(list(rates.values()))
    missing = [k for k in counts if k not in rates]
    sec = overhead_s + sum(n * rates.get(k, fallback) for k, n in counts.items())
    return sec / 3600.0, missing


def main_counts(study: RunSpec, layout: Layout) -> list[dict[str, Any]]:
    """Every cell of the study: config, bench, seed, tier and the number of items per stratum (cut for the config's model)."""
    cells = []
    for c in plan_runs(study, layout):
        model = split_config_id(c.config_id)[0]
        items, _ = load_items(layout.root / c.items, model)
        key = STRATUM_KEY[c.bench]
        counts: dict[str, int] = defaultdict(int)
        for it in items:
            counts[str(it[key])] += 1
        cells.append({"config_id": c.config_id, "bench": c.bench, "seed": c.seed, "tier": c.tier, "counts": dict(counts), "n": len(items)})
    return cells


def project(study_cells: list[dict[str, Any]], stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Hours per tier and per cell from the pilot rates."""
    pilot: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for s in stats:
        pilot[(s["config_id"], s["bench"])].append(s)
    smoke = {k for k, v in pilot.items() if v and is_smoke(v[0])}                            # P2: 3 items per benchmark
    full = {k for k in pilot if k not in smoke}                                              # P1: the whole 10% list
    overhead = {k: mean([s["overhead_s"] for s in v]) for k, v in pilot.items()}

    def base_for(config_id: str, bench: str) -> tuple[dict[str, float], float, list[str]]:
        """Rates of the T1 configs of the same model and runtime (P2 smoke configs only)."""
        model, runtime, _ = split_config_id(config_id)
        peers = [k for k in full if k[1] == bench and split_config_id(k[0])[0] == model and split_config_id(k[0])[1] == runtime]
        rates: dict[str, list[float]] = defaultdict(list)
        for k in peers:
            for stratum, r in stratum_rates(pilot[k]).items():
                rates[stratum].append(r)
        return {s: mean(v) for s, v in rates.items()}, mean([overhead[k] for k in peers]), [k[0] for k in peers]

    def smoke_ratio(config_id: str, bench: str) -> tuple[float, str]:
        """This config's time on the smoke items / the T1 peers' time on the very same items."""
        mine = pilot.get((config_id, bench))
        if not mine or (config_id, bench) not in smoke:
            return 1.0, "no smoke run: unscaled"
        ids = {k for k in mine[0]["episode_s"]}
        model, runtime, _ = split_config_id(config_id)
        peers = [k for k in full if k[1] == bench and split_config_id(k[0])[0] == model and split_config_id(k[0])[1] == runtime]
        theirs = [sum(v for e, v in s["episode_s"].items() if e in ids) for k in peers for s in pilot[k]]
        mine_s = sum(mine[0]["episode_s"].values())
        if not theirs or not mean(theirs):
            return 1.0, "no T1 peer ran the smoke items: unscaled"
        return mine_s / mean(theirs), f"{mine_s:.0f} s on the {len(ids)} smoke items vs {mean(theirs):.0f} s for {len(theirs)} T1 peer(s)"

    cells_out = []
    for c in study_cells:
        key = (c["config_id"], c["bench"])
        if key in full:
            rates, oh = stratum_rates(pilot[key]), overhead[key]
            hours, missing = project_cell(rates, oh, c["counts"])
            how, scale_note, unscaled = "own pilot rates", "", hours
        else:
            rates, oh, peers = base_for(*key)
            if not rates:
                cells_out.append({**c, "hours": None, "how": "no pilot data for this config or its peers", "missing": []})
                continue
            unscaled, missing = project_cell(rates, oh, c["counts"])
            ratio, scale_note = smoke_ratio(*key)
            hours = unscaled * ratio if key in smoke else unscaled
            how = f"rates of {len(peers)} T1 peer(s) of the same model and runtime" + (f" x {ratio:.2f} (smoke ratio)" if key in smoke else "")
        cells_out.append({**c, "hours": hours, "unscaled_hours": unscaled, "how": how, "scale_note": scale_note, "missing": missing})
    tiers: dict[str, dict[str, Any]] = {}
    for c in cells_out:
        t = tiers.setdefault(c["tier"], {"cells": 0, "episodes": 0, "hours": 0.0, "cells_without_data": 0})
        t["cells"] += 1
        t["episodes"] += c["n"]
        if c["hours"] is None:
            t["cells_without_data"] += 1
        else:
            t["hours"] += c["hours"]
    total = sum(t["hours"] for t in tiers.values())
    return {"tiers": tiers, "total_hours": total, "total_days": total / 24.0, "cells": cells_out}


# ------------------------------------------------------------------ gemini, context, references
def read_ledger(layout: Layout, budget_path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(budget_path.read_text(encoding="utf-8"))
    path = layout.root / cfg.get("ledger", "runs/api_ledger.jsonl")
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
    price_in, price_out = cfg["pricing_usd_per_million_tokens"]["input"], cfg["pricing_usd_per_million_tokens"]["output"]
    by_phase: dict[str, dict[str, float]] = {}
    for r in lines:
        p = by_phase.setdefault(r.get("phase", "?"), {"lines": 0, "real_calls": 0, "cache_hits": 0, "usd": 0.0, "gross_usd": 0.0,
                                                      "tokens_in": 0, "tokens_out": 0})
        p["lines"] += 1
        p["cache_hits"] += bool(r.get("cache_hit"))
        p["real_calls"] += not r.get("cache_hit")
        p["usd"] += float(r.get("cost_usd") or 0.0)
        p["tokens_in"] += r.get("tokens_in") or 0
        p["tokens_out"] += r.get("tokens_out") or 0
        p["gross_usd"] += ((r.get("tokens_in") or 0) * price_in + (r.get("tokens_out") or 0) * price_out) / 1e6
    return {"model": cfg["model"], "caps_usd": cfg["caps_usd"], "ledger": str(path.relative_to(layout.root)), "by_phase": by_phase,
            "cumulative_usd": sum(p["usd"] for p in by_phase.values())}


def gemini_section(stats: list[dict[str, Any]], ledger: dict[str, Any], study_cells: list[dict[str, Any]]) -> dict[str, Any]:
    tau = [s for s in stats if s["bench"] == "tau2"]
    dom: dict[str, dict[str, float]] = {}
    for s in tau:
        for d, v in s["sim_by_domain"].items():
            o = dom.setdefault(d, {"episodes": 0, "calls": 0, "hits": 0, "usd": 0.0})
            for k in o:
                o[k] += v[k]
    episodes = sum(v["episodes"] for v in dom.values())
    calls = sum(v["calls"] for v in dom.values())
    hits = sum(v["hits"] for v in dom.values())
    usd = sum(v["usd"] for v in dom.values())
    pilot = ledger["by_phase"].get("pilot", {})
    main_eps: dict[str, int] = defaultdict(int)
    for c in study_cells:
        if c["bench"] == "tau2":
            for d, n in c["counts"].items():
                main_eps[d] += n
    per_ep = {d: v["usd"] / v["episodes"] for d, v in dom.items() if v["episodes"]}
    projected = sum(n * per_ep.get(d, mean(list(per_ep.values()))) for d, n in main_eps.items())
    gross_per_call = pilot.get("gross_usd", 0.0) / pilot["lines"] if pilot.get("lines") else 0.0
    return {"episodes": episodes, "sim_calls": calls, "cache_hits": hits, "real_calls": calls - hits, "usd": usd,
            "usd_per_episode": usd / episodes if episodes else None, "usd_per_episode_by_domain": per_ep,
            "cache_hit_rate": hits / calls if calls else None, "pilot_ledger": pilot, "caps_usd": ledger["caps_usd"],
            "cumulative_usd": ledger["cumulative_usd"], "main_episodes_by_domain": dict(main_eps),
            "projected_main_usd": projected, "projected_main_usd_no_cache": sum(main_eps.values()) * (
                pilot.get("gross_usd", 0.0) / episodes if episodes else 0.0),
            "gross_usd_per_call": gross_per_call}


def context_section(stats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for s in stats:
        k = (s["bench"], s["model"])
        if s["max_prompt_tokens"] > best.get(k, {"max_prompt_tokens": -1})["max_prompt_tokens"]:
            best[k] = {"bench": s["bench"], "model": s["model"], "max_prompt_tokens": s["max_prompt_tokens"], "config_id": s["config_id"],
                       "at": s["max_prompt_at"], "ctx": s["ctx"]}
    return [{**v, "headroom_vs_65536": CTX - v["max_prompt_tokens"] - 2048} for _, v in sorted(best.items())]


def reference_section(layout: Layout) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    if not layout.items_parquet.exists():
        return []
    rows = pq.read_table(layout.items_parquet, columns=["config_id", "model", "bench", "category", "success"]).to_pylist()
    pooled: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    for r in rows:
        if r["config_id"] in REFERENCES.get(r["model"], ()):
            pooled[(r["bench"], r["category"], r["model"])].append(bool(r["success"]))
    out = []
    for (bench, cat, model), v in sorted(pooled.items()):
        rate = sum(v) / len(v)
        out.append({"bench": bench, "category": cat, "model": model, "n": len(v), "success": rate,
                    "warning": "below 10%" if rate < FLOOR else ("above 95%" if rate > CEILING else None)})
    return out


# ------------------------------------------------------------------ the report
def build(layout: Layout, study_path: Path | None = None) -> dict[str, Any]:
    study = RunSpec.from_yaml(study_path or layout.root / "configs" / "study.yaml")
    stats = [run_stats(d) for d in closed_run_dirs(layout)]
    mem = memory_by_run(layout, stats)
    for s in stats:
        s["mem"] = mem.get(s["run_id"])
    cells = main_counts(study, layout)
    ledger = read_ledger(layout, layout.root / "configs" / "api_budget.yaml")
    rep = {"schema": "pilot-report/1", "runs": [{k: v for k, v in s.items() if k not in ("episode_s", "stratum")} for s in stats],
           "projection": project(cells, stats), "gemini": gemini_section(stats, ledger, cells), "context": context_section(stats),
           "references": reference_section(layout), "retries": [{"run_id": s["run_id"], "n": s["retries"]} for s in stats if s["retries"]]}
    add_rates(rep)
    return rep


def fmt(x: float | None, nd: int = 1, unit: str = "") -> str:
    return "–" if x is None else f"{x:,.{nd}f}{unit}"


def render(rep: dict[str, Any]) -> str:
    L: list[str] = ["# Pilot tables (generated by `python -m samebits.pilotreport`)", ""]
    runs = sorted(rep["runs"], key=lambda r: (r["model"], r["config_id"], r["bench"]))
    L += ["## Time and speed per config x benchmark", "",
          "Wall = `run.json` started to ended (model load, canaries and the benchmark), minus any pause of 5+ minutes between two model calls "
          "(a suspended machine; the column `pauses` counts them). `on AC` is blank when on mains power, NO when it was not. Episodes per hour counts the benchmark time only "
          "(first call to last call of each episode). Prefill tok/s = prompt tokens / `prompt_ms` (first token included); decode tok/s = decode steps / `decode_ms`. "
          "Memory = peak resident size of the model server (sampler) / MLX's own peak.", "",
          "| config | bench | items | episodes | wall h | episodes/h | prefill tok/s | decode tok/s | peak mem GB | retries | pauses | on AC |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in runs:
        mem = r.get("mem") or {}
        mem_s = fmt(mem.get("rss_gb"), 1) if mem else (fmt(r["mlx_peak_gb"], 1) + " (mlx)" if r["mlx_peak_gb"] else "–")
        eph = r.get("episodes_per_hour")
        L.append(f"| {r['config_id']} | {r['bench']} | {r['n_items']} | {r['episodes']} | {r['wall_s'] / 3600:.3f} | {fmt(eph, 1)} | "
                 f"{fmt(r['prefill_tps'], 0)} | {fmt(r['decode_tps'], 1)} | {mem_s} | {r['retries']} | "
                 f"{r['pauses'] or ''} | {'' if r['on_ac_power'] else ('NO' if r['on_ac_power'] is False else '?')} |")
    L += ["", "## Projection for the main study (hours of machine time, from the pilot rates x the main item counts)", "",
          "| tier | cells | episodes | projected hours | days |", "|---|---:|---:|---:|---:|"]
    pr = rep["projection"]
    for name, t in pr["tiers"].items():
        L.append(f"| {name} | {t['cells']} | {t['episodes']:,} | {t['hours']:.1f}" + (f" ({t['cells_without_data']} cells without data)" if t["cells_without_data"] else "")
                 + f" | {t['hours'] / 24:.2f} |")
    L += [f"| **total** | | | **{pr['total_hours']:.1f}** | **{pr['total_days']:.2f}** |", ""]
    L += ["### Projected hours per cell", "", "| tier | config | bench | items | hours | how |", "|---|---|---|---:|---:|---|"]
    for c in pr["cells"]:
        L.append(f"| {c['tier']} | {c['config_id']} | {c['bench']} | {c['n']} | {fmt(c['hours'], 2)} | {c['how']} |")
    g = rep["gemini"]
    L += ["", "## Gemini (the tau2 user simulator)", "",
          f"- episodes: {g['episodes']}; simulator calls: {g['sim_calls']} ({g['real_calls']} real, {g['cache_hits']} from the cache; hit rate {fmt(None if g['cache_hit_rate'] is None else 100 * g['cache_hit_rate'], 1, '%')})",
          f"- spent in the pilot: ${g['usd']:.4f} (${fmt(g['usd_per_episode'], 5)} per episode); cumulative over every phase: ${g['cumulative_usd']:.4f}; caps {g['caps_usd']}",
          f"- $ per episode by domain: " + ", ".join(f"{d} ${v:.5f}" for d, v in sorted(g["usd_per_episode_by_domain"].items())),
          f"- main study: {sum(g['main_episodes_by_domain'].values())} tau2 episodes ({g['main_episodes_by_domain']}); projected spend **${g['projected_main_usd']:.2f}** "
          f"(pilot rates per domain, net of this pilot's cache hits); if nothing came from the cache: ${g['projected_main_usd_no_cache']:.2f}", ""]
    L += ["## Largest prompt against the 65,536-token window (Decision 15)", "", "| bench | model | largest prompt | where | server ctx | room left in a 65,536 window after max_tokens 2048 |", "|---|---|---:|---|---:|---:|"]
    for c in rep["context"]:
        at = c["at"] or {}
        L.append(f"| {c['bench']} | {c['model']} | {c['max_prompt_tokens']:,} | {c['config_id']} {at.get('episode_id', '')} turn {at.get('turn', '')} | {c['ctx']} | {c['headroom_vs_65536']:,} |")
    if rep["references"]:
        L += ["", "## Reference score per benchmark category (early warning only: Decision 11)", "",
              "Both references of a size pooled; 2-3 items per category, so these are not estimates.", "",
              "| bench | category | model | n | success | warning |", "|---|---|---|---:|---:|---|"]
        for r in rep["references"]:
            L.append(f"| {r['bench']} | {r['category']} | {r['model']} | {r['n']} | {100 * r['success']:.0f}% | {r['warning'] or ''} |")
    return "\n".join(L) + "\n"


def add_rates(rep: dict[str, Any]) -> None:
    for r in rep["runs"]:
        r["episodes_per_hour"] = r["episodes"] / (r["bench_s"] / 3600.0) if r["bench_s"] > 0 else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--output-root", default="pilot")
    ap.add_argument("--study", type=Path, default=None, help="the study spec (default: configs/study.yaml)")
    args = ap.parse_args(argv)
    layout = Layout.at(args.root, args.output_root)
    rep = build(layout, args.study)
    out = layout.out_root
    (out / "report_data.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    (out / "REPORT_TABLES.md").write_text(render(rep), encoding="utf-8")
    print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
