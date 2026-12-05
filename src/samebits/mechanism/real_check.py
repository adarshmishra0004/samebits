"""The one real GPU check of the scoring route (Decision 17 and its amendment of 2026-12-04): the 4B, both runtimes.

    caffeinate -i .venv/bin/python -B -m samebits.mechanism.real_check --out mechanism-check/<date>

Two groups of reference trajectories, each checked on its own by the registered rule (cachecheck.py: forced scoring
against an uninterrupted greedy generation, up to 24 positions per config and group):

* ``failed-first``: the three pilot episodes of the check of 2026-12-03 (BFCL multi-turn ``multi_turn_base_76`` from
  llama.cpp, one BFCL single-turn from MLX, one StateCarry from llama.cpp). Their ``trace/1`` runs did not log the
  tools as sent: ``<out>/bfcl_tool_order.json`` (``--tool-order``) holds the BFCL tools in their original key order
  (rebuilt once with BFCL's own loader, by a script removed after the check);
* ``recheck``: calls of the ``trace/2`` reference runs in ``pilot-recheck/`` (:data:`RECHECK`).

Per config (BF16 and Q4_K_M on llama.cpp, bf16 and 4bit-gs32 on MLX), each in its own process: start canary, both
route checks, both groups replayed on the primary route (so all four configs score identical token ids), end canary.
The replays are timed: llama.cpp per request (with the server's own timings), MLX per call plus one extra call of
each call's first position, so that a step's time is a difference.

``<out>/real_check.json`` holds the verdicts, the speeds and the projected hours, and states that all four replays
hold identical targets and token classes. **No quant is compared with its reference beyond that**: the check is about
the route, and nothing in Decision 17 may depend on a quant's values. The one divergence reported is between the two
references (numerics only). ``--minutes`` is a hard stop; every stage's JSON is rewritten after each step.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .design import REFERENCES
from .trajectories import REPO

SIZE = "qwen35-4b"
CONFIGS = {"gguf": (f"{SIZE}/gguf/BF16", f"{SIZE}/gguf/Q4_K_M"), "mlx": (f"{SIZE}/mlx/bf16", f"{SIZE}/mlx/4bit-gs32")}
TOKENIZER = "~/llm-models/samebits/hf/Qwen3.5-4B"
FIRST, NEWER = "failed-first", "recheck"
GROUPS = (FIRST, NEWER)
CANARY_ROOT = REPO / "pilot-recheck"           # the expectations of the current code
# (source runtime, benchmark, item id prefix, first N calls of each episode)
RECHECK = (("gguf", "bfcl", "", None), ("gguf", "tau2", "retail/", 5), ("mlx", "tau2", "telecom/", 5))


def tag(config: str) -> str:
    return config.replace("/", "_")


def pick_first(renderer: Any, tool_order: dict[str, Any]) -> list[Any]:
    """The episodes of the check of 2026-12-03, chosen by the same rule: per kind, the shortest pilot episode that
    calls a tool and whose prompts can be rebuilt."""
    from . import trajectories as tr

    wanted = [("gguf", "bfcl", lambda item: item.startswith("multi_turn_base")),
              ("mlx", "bfcl", lambda item: item.startswith(("live_multiple", "live_simple"))),
              ("gguf", "statecarry", lambda item: True)]
    calls: list[Any] = []
    for runtime, bench, keep in wanted:
        run = tr.closed_runs(REPO / "pilot", CONFIGS[runtime][0], bench)[-1]
        by_episode: dict[str, list[dict]] = {}
        for e in tr.run_events(run, bench):
            if keep(e["item_id"]):
                by_episode.setdefault(e["episode_id"], []).append(e)
        for episode_id, events in sorted(by_episode.items(), key=lambda kv: (len(kv[1]), kv[1][0]["prompt_tokens"], kv[0])):
            if not any("<tool_call>" in e["text"] for e in events):
                continue
            try:
                calls += [tr.make_call(renderer, e, bench, tool_order) for e in events]
                break
            except tr.PromptMismatch as error:
                print(f"skipped {episode_id}: {error}")
        else:
            raise RuntimeError(f"no replayable {bench} episode from {runtime}")
    return calls


def pick_newer(renderer: Any) -> list[Any]:
    """The calls of :data:`RECHECK`, from the closed ``trace/2`` reference runs of ``pilot-recheck/``."""
    from . import trajectories as tr

    calls: list[Any] = []
    for runtime, bench, prefix, first in RECHECK:
        runs = tr.closed_runs(REPO / "pilot-recheck", CONFIGS[runtime][0], bench)
        if len(runs) != 1:
            raise RuntimeError(f"{CONFIGS[runtime][0]} {bench}: {len(runs)} closed runs under pilot-recheck, expected one")
        by_episode: dict[str, list[dict]] = {}
        for e in tr.run_events(runs[0], bench):
            if e["item_id"].startswith(prefix):
                by_episode.setdefault(e["episode_id"], []).append(e)
        if not by_episode:
            raise RuntimeError(f"no {bench} episode {prefix}* from {runtime}")
        for _, events in sorted(by_episode.items()):
            for e in sorted(events, key=lambda e: e["seq"])[:first]:
                if e["schema"] != "trace/2":
                    raise RuntimeError(f"{runs[0].name}: {e['schema']}, expected trace/2")
                calls.append(tr.make_call(renderer, e, bench))
    return calls


def read_calls(path: Path) -> dict[str, list[Any]]:
    from .trajectories import Call

    return {group: [Call(**{k: tuple(v) if isinstance(v, list) else v for k, v in c.items()}) for c in calls]
            for group, calls in json.loads(path.read_text()).items()}


class Timed:
    """A scorer that records what each replayed call costs. llama.cpp: every request, with the server's timings. MLX:
    the call, and first one extra call of its first position alone (prefill + one step)."""

    def __init__(self, scorer: Any, backend: Any, runtime: str):
        self.scorer, self.runtime = scorer, runtime
        self.calls: list[dict[str, Any]] = []
        self.requests: list[tuple[int, Any, Any, Any, float, Any, Any]] = []  # prefix, prompt_n, prompt_ms,
        #                                             predicted_ms, seconds, cache_prompt as sent, cache_n as reported
        self.client = getattr(backend, "client", None) if runtime == "gguf" else None

    def info(self) -> dict[str, Any]:
        return self.scorer.info()

    def score(self, prompt_ids: Any, targets: Any, top_m: int) -> Any:
        one = None
        if self.runtime == "mlx":
            started = time.perf_counter()
            self.scorer.score(prompt_ids, targets[:1], top_m)
            one = time.perf_counter() - started
        post = self.client.post if self.client is not None else None

        def timed(url: str, *args: Any, **kw: Any) -> Any:
            started = time.perf_counter()
            response = post(url, *args, **kw)
            seconds = time.perf_counter() - started
            if url.endswith("/completion"):
                body = response.json()
                t = body.get("timings") or {}
                self.requests.append((len(kw["json"]["prompt"]), t.get("prompt_n"), t.get("prompt_ms"),
                                      t.get("predicted_ms"), seconds, kw["json"].get("cache_prompt"), t.get("cache_n")))
                response.json = lambda **_: body                          # parsed once
            return response

        if post is not None:
            self.client.post = timed
        try:
            started = time.perf_counter()
            out = self.scorer.score(prompt_ids, targets, top_m)
            self.calls.append({"n_prompt": len(prompt_ids), "n_targets": len(targets),
                               "seconds": time.perf_counter() - started, "seconds_first_position_alone": one})
        finally:
            if post is not None:
                self.client.post = post
        return out


def measured_speeds(runtime: str, calls: list[dict[str, Any]], requests: list[Any]) -> dict[str, Any]:
    """Prefill tok/s and seconds per forced position on the primary route, from :class:`Timed`. A step's seconds are
    what is left of the calls' wall time after the prompt reads, so the client's own work is in them."""
    if runtime == "gguf":
        reads = [r for r in requests if (r[1] or 0) > 64]              # a prompt (or the new part of one) read
        steps = len(requests) - len(reads)
        if steps <= 0 or not reads:
            return {}
        single = [r for r in requests if r[1] == 1]
        return {"step_s": (sum(c["seconds"] for c in calls) - sum(r[4] for r in reads)) / steps,
                "step_server_ms": sum((r[2] or 0) + (r[3] or 0) for r in single) / max(len(single), 1),
                "prefill_tps": sum(r[1] for r in reads) / sum(r[2] for r in reads) * 1000,
                "steps": steps, "prompt_tokens_sent": sum(c["n_prompt"] for c in calls),
                "prompt_tokens_read": sum(r[1] for r in reads)}
    more = sum(c["n_targets"] - 1 for c in calls)
    ones = sum(c["seconds_first_position_alone"] or 0 for c in calls)
    if more <= 0 or not ones:
        return {}
    return {"step_s": (sum(c["seconds"] for c in calls) - ones) / more,
            "prefill_tps": sum(c["n_prompt"] for c in calls) / ones, "steps": more}


def stage(config: str, out: Path) -> None:
    """One config in its own process: canary, the route check of both groups, both replays, canary."""
    from samebits.chat import ChatRenderer

    from . import cachecheck, scoring
    from .design import MLX_STEP_CHUNK
    from .measure import canary
    from .servers import context_for, open_backend, renderer_for

    runtime = config.split("/")[1]
    groups = read_calls(out / "calls.json")
    stop_ids = ChatRenderer.from_pretrained(os.path.expanduser(TOKENIZER)).stop_ids
    report: dict[str, Any] = {"config": config, "seconds": {}, "route_check": {}, "replay": {}}
    path = out / f"stage-{tag(config)}.json"
    mark = [time.perf_counter()]

    def done(step: str) -> None:
        now = time.perf_counter()
        report["seconds"][step] = round(now - mark[0], 1)
        mark[0] = now
        path.write_text(json.dumps(report, indent=1, default=str))
        print(f"{time.strftime('%H:%M:%S')} {config}: {step} took {report['seconds'][step]} s", flush=True)

    ctx = context_for([c for calls in groups.values() for c in calls])
    with open_backend(config, ctx, out / "llama-server.log") as backend:
        report["info"] = backend.info()
        done("load")
        renderer = renderer_for(config)
        report["canary_start"] = canary(CANARY_ROOT, config, backend, renderer)
        done("canary_start")
        for group, calls in groups.items():
            report["route_check"][group] = cachecheck.check(backend, calls, runtime, stop_ids=stop_ids)
            done(f"route_check {group}")
        options = {"cache": True} if runtime == "gguf" else {"chunk": MLX_STEP_CHUNK}      # the primary route
        timed = Timed(scoring.BackendScorer(backend, **options), backend, runtime)
        for group, calls in groups.items():
            report["replay"][group] = scoring.replay(timed, calls, out / group / tag(config), config_id=config,
                                                     log=lambda line: print(line, flush=True))
            report["timing"] = {"calls": timed.calls, **measured_speeds(runtime, timed.calls, timed.requests)}
            if runtime == "gguf":
                report["timing"]["requests"] = request_summary(timed.requests)
            done(f"replay {group}")
        report["canary_end"] = canary(CANARY_ROOT, config, backend, renderer)
        done("canary_end")
    done("close")


def request_summary(requests: list[Any]) -> dict[str, int]:
    """What the replay's llama.cpp requests asked of the cache and got: the amendment in numbers."""
    off = [r for r in requests if r[5] is False]
    on = [r for r in requests if r[5] is True]
    return {"cache_off": len(off), "cache_off_that_reused_nothing": sum(r[6] == 0 for r in off),
            "cache_on": len(on), "cache_on_that_evaluated_one_token": sum(r[1] == 1 and r[6] == r[0] - 1 for r in on)}


def cost_report(stages: list[dict[str, Any]]) -> dict[str, Any]:
    """The 4B speeds just measured, put into the estimate's own formula for every config of the primary route: prompts
    counted in full, one step per position. A step costs the pilot's decode time of that config plus the overhead
    measured here (same runtime, reference or quant); prefill is the pilot's speed scaled the same way."""
    from .inventory import HTTP_OVERHEAD_S, MLX_STEP_OVERHEAD_S, cost, speeds_of

    root = REPO / "pilot"
    factors: dict[tuple[str, bool], tuple[float, float]] = {}
    per_config = {}
    for s in stages:
        config, timing = s["config"], s.get("timing") or {}
        runtime = config.split("/")[1]
        if "step_s" not in timing:
            continue
        (prefill, decode), _ = speeds_of(root, SIZE, runtime, config)
        assumed = 1 / decode + (HTTP_OVERHEAD_S if runtime == "gguf" else MLX_STEP_OVERHEAD_S)
        overhead, scale = timing["step_s"] - 1 / decode, timing["prefill_tps"] / prefill
        factors[(runtime, config == CONFIGS[runtime][0])] = (overhead, scale)
        predicted = sum(c["n_prompt"] / prefill + c["n_targets"] * assumed for c in timing["calls"])
        measured = sum(c["seconds"] for c in timing["calls"])
        per_config[config] = {"step_ms": round(timing["step_s"] * 1000, 2), "step_ms_assumed": round(assumed * 1000, 2),
                              "overhead_ms": round(overhead * 1000, 2), "prefill_tps": round(timing["prefill_tps"]),
                              "prefill_tps_pilot": round(prefill), "replay_seconds": round(measured, 1),
                              "replay_seconds_predicted": round(predicted, 1),
                              "measured_over_predicted": round(measured / predicted, 3)}
    totals: dict[str, dict[str, float]] = {}
    for row in cost(root):
        reference = row["config"] == REFERENCES[row["size"]][row["runtime"]]
        key = (row["runtime"], reference)
        if key not in factors:
            continue
        overhead, scale = factors[key]
        hours = (row["prompt_tokens"] / (row["prefill_tps"] * scale)
                 + row["positions"] * (1 / row["decode_tps"] + overhead)) / 3600
        tier = totals.setdefault(row["tier"], {"gguf": 0.0, "mlx": 0.0, "estimated_gguf": 0.0, "estimated_mlx": 0.0})
        tier[row["runtime"]] += hours
        tier["estimated_" + row["runtime"]] += row["hours"]
    return {"per_config": per_config, "projected_hours": {t: {k: round(v, 2) for k, v in x.items()}
                                                          for t, x in totals.items()}}


def label_report(groups: dict[str, list[Any]]) -> dict[str, Any]:
    """The labels of the replayed calls against the shared parser's own reading, per runtime that wrote them."""
    from . import spans

    out: dict[str, Any] = {}
    for c in (c for calls in groups.values() for c in calls):
        runtime = out.setdefault(c.source.split("/")[1], {"calls": 0, "positions": 0, "parser_disagreements": 0,
                                                          "classes": {}})
        runtime["calls"] += 1
        runtime["positions"] += len(c.targets)
        runtime["parser_disagreements"] += len(spans.check_against_parser(c.text))
        for cls in c.classes:
            runtime["classes"][cls] = runtime["classes"].get(cls, 0) + 1
    return out


def summarise(out: Path) -> dict[str, Any]:
    from . import cachecheck, scoring

    stages = {s["config"]: s for s in (json.loads(p.read_text()) for p in sorted(out.glob("stage-*.json")))}
    every = [c for runtime in CONFIGS for c in CONFIGS[runtime]]
    missing = [c for c in every if "canary_end" not in stages.get(c, {})]
    if missing:
        raise SystemExit(f"the check is incomplete: {missing}")
    table = []
    for config in every:
        s = stages[config]
        for group in GROUPS:
            r = s["route_check"][group]
            table.append({"config": config, "group": group, "passed": r["passed"], "positions": r["positions"],
                          "within_tolerance": r["passed_positions"], "max_abs_delta": r["max_abs_delta"],
                          "argmax_differs": r["argmax_differs"], "same_ids": r["same_ids_positions"],
                          "diagnostic": r["diagnostic"]})
    llama = [stages[c]["route_check"][g] for c in CONFIGS["gguf"] for g in GROUPS]
    mlx = [stages[c]["route_check"][g] for c in CONFIGS["mlx"] for g in GROUPS]
    reference = CONFIGS["gguf"][0]
    same: dict[str, Any] = {}
    placebo: dict[str, Any] = {}
    for group in GROUPS:
        for config in every[1:]:            # raises unless every replay holds the same sequences, targets and classes
            got = scoring.compare_replays(out / group / tag(reference), out / group / tag(config))
            if got["dropped"]:
                raise SystemExit(f"{group} {config}: episodes only one replay has: {got['dropped']}")
            same[f"{group} {config}"] = got["fractions"]["positions"]
            if config == CONFIGS["mlx"][0]:                                       # the references only: numerics
                flips = np.concatenate([e.values for e in got["flip"]])
                placebo[group] = {"positions": int(flips.size), "top1_flips": int(flips.sum())}
    full = {c: {"uncached_tokens_per_s": round(sum(stages[c]["route_check"][g]["uncached_prefix_tokens"] for g in GROUPS)
                                               / sum(stages[c]["route_check"][g]["uncached_seconds"] for g in GROUPS))}
            for c in CONFIGS["gguf"]}
    return {"route_by_the_llamacpp_check": cachecheck.route_of(llama),
            "mlx_check_passed": all(c["passed"] for c in mlx),                    # False stops the study step
            "table": table,
            "canaries": {c: [stages[c][k]["status"] for k in ("canary_start", "canary_end")] for c in every},
            "llamacpp_requests": {c: stages[c]["timing"]["requests"] for c in CONFIGS["gguf"]},
            "labels": label_report(read_calls(out / "calls.json")),
            "positions_with_identical_targets_and_classes": same,
            "reference_vs_reference": placebo,
            "full_prefill_measured": full,
            "cost": cost_report([stages[c] for c in every]),
            "stage_seconds": {c: stages[c]["seconds"] for c in every}}


def run_stage(config: str, out: Path, seconds: float) -> None:
    """One config in a child process, stopped (SIGINT, so that llama-server is shut down) if the check's time is up."""
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
    child = subprocess.Popen([sys.executable, "-B", "-m", "samebits.mechanism.real_check", "--stage", config,
                              "--out", str(out)], cwd=REPO, env=env)
    try:
        code = child.wait(timeout=max(seconds, 1.0))
    except subprocess.TimeoutExpired:
        child.send_signal(signal.SIGINT)
        try:
            child.wait(timeout=180)
        except subprocess.TimeoutExpired:
            child.kill()
        raise SystemExit(f"time is up during {config}; the stage JSON files hold the seconds of every finished step")
    if code != 0:
        raise SystemExit(f"stage {config} exited {code}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="a fresh output folder")
    ap.add_argument("--tool-order", type=Path, help="BFCL tools in original key order (default: <out>/bfcl_tool_order.json)")
    ap.add_argument("--stage", help="(internal) one config id")
    ap.add_argument("--minutes", type=float, default=90.0, help="hard stop for the whole check")
    ap.add_argument("--prepare-only", action="store_true", help="build the trajectories (tokenizer only) and stop")
    ap.add_argument("--summarise-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="run although another model process is alive")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    if args.stage:
        stage(args.stage, out)
        return
    started = time.monotonic()
    if not args.summarise_only:
        from samebits.chat import ChatRenderer
        from samebits.replay import load_tool_order

        from .servers import gpu_is_busy

        if (busy := gpu_is_busy()) and not (args.force or args.prepare_only):
            raise SystemExit(f"a model process is alive, the GPU is not free:\n{busy}")
        if any(out.glob("stage-*.json")):
            raise SystemExit(f"{out} already holds stages: take a fresh folder (finished replays would carry no timings)")
        out.mkdir(parents=True, exist_ok=True)
        (out / ".gitignore").write_text("*\n")
        renderer = ChatRenderer.from_pretrained(os.path.expanduser(TOKENIZER))
        groups = {FIRST: pick_first(renderer, load_tool_order(args.tool_order or out / "bfcl_tool_order.json")),
                  NEWER: pick_newer(renderer)}
        (out / "calls.json").write_text(json.dumps({g: [c.__dict__ for c in calls] for g, calls in groups.items()}))
        for group, calls in groups.items():
            print(f"{group}: {len(calls)} calls, {sum(len(c.targets) for c in calls)} positions, "
                  f"episodes: {sorted({c.episode_id[:60] for c in calls})}", flush=True)
        if args.prepare_only:
            return
        for config in (*CONFIGS["gguf"], *CONFIGS["mlx"]):
            print(f"{time.strftime('%H:%M:%S')} start {config} ({(time.monotonic() - started) / 60:.1f} min used)", flush=True)
            run_stage(config, out, args.minutes * 60 - (time.monotonic() - started))
    report = summarise(out)
    if not args.summarise_only:
        report["minutes"] = round((time.monotonic() - started) / 60, 1)
    (out / "real_check.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "stage_seconds"}, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
