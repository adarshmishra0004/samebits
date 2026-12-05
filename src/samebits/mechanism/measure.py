"""The mechanism replay (Decision 17). It measures and writes records; it computes no statistic.

    python -m samebits.mechanism.measure --root <root>                              # matched pair at every size
    python -m samebits.mechanism.measure --root <root> --tiers matched calibrated   # then the calibrated pair
    python -m samebits.mechanism.measure --root <root> --dry-run                    # what would be replayed; loads no model
    python -m samebits.mechanism.measure --root <root> --records-only               # rebuild positions.parquet

**Standing route check.** Every start first runs the check (cachecheck.py: forced scoring against an uninterrupted
greedy generation) on each config that still has to be replayed. An MLX failure stops the start: nothing is replayed.
The llama.cpp checks decide the study's route: cached (MLX forced one token at a time) only if every one passed;
otherwise full prefill. That decision is permanent. It selects the fallback scope (scope.py: llama.cpp re-reads the
prefix at each chosen position, MLX scores in batched passes) automatically, and stops until ``--accept-full-prefill``
is given. Replays of the two routes are never mixed.

**Canaries** run in each replay stage before and after, in process, and must equal the config's greedy expectation in
``<root>/runs/canary_expected.json``.

Each stage runs in its own process (one model in memory at a time). A finished config is skipped; an interrupted one
resumes episode by episode. Nothing is retried automatically.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from samebits.backends.base import SamplingParams
from samebits.canary import CanaryMismatch, ExpectedStore, load_canaries
from samebits.ledger import Layout, canonical, sha256_hex
from samebits.manifest import code_identity, load_artifact_manifest, utc_now
from samebits.proxy import derive_seed

from . import cachecheck, records, scoring
from . import scope as scopes
from .design import (BENCHES, BUDGET_HOURS, CALIBRATED, MATCHED, MLX_BATCH_CHUNK, MLX_STEP_CHUNK, REFERENCES,
                     SIZE_LABEL, TOP_M)
from .records import COMPLETE, REPLAY_FILE, ROUTE_FILE, read_json
from .trajectories import REPO, RUNTIMES, Call, closed_runs, load_trajectories

CHECK, REPLAY = "check", "replay"
TIERS = ("matched", "calibrated")
CHECK_FILE = "cache_check.json"


class RouteConflict(RuntimeError):
    """Replays of two routes would end up in one study."""


class MLXCheckFailed(RuntimeError):
    """MLX forced one token at a time does not reproduce its own generation. Decision 17: stop until explained."""


class FullPrefillNeeded(RuntimeError):
    """The cache check failed and the full-prefill route was not accepted for this start."""


class InputsChanged(RuntimeError):
    """The reference trajectories are not the ones an earlier start replayed."""


def runtime_of(config: str) -> str:
    return config.split("/")[1]


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def plan(sizes: Sequence[str] = ("2B", "4B", "9B"), tiers: Sequence[str] = ("matched",)) -> list[tuple[str, str]]:
    """(model, config) in replay order: the matched pair at every size first, then the calibrated pair."""
    models = [m for m in sorted(REFERENCES) if SIZE_LABEL[m] in sizes]
    jobs: list[tuple[str, str]] = []
    for tier in TIERS:
        if tier not in tiers:
            continue
        pairs = MATCHED if tier == "matched" else CALIBRATED
        for model in (m for m in models if m in pairs):
            for runtime in RUNTIMES:
                for config in (REFERENCES[model][runtime], pairs[model][runtime]):
                    if (model, config) not in jobs:
                        jobs.append((model, config))
    return jobs


def trajectories(root: Path, model: str, renderer: Any) -> list[Call]:
    """The shared set of ``model``, pinned in ``trajectories-<model>.json`` the first time and checked ever after."""
    calls, dropped = load_trajectories(Path(root), model, renderer)
    if not calls:
        raise ValueError(f"no reference trajectory of {model} under {root}/runs")
    sources = [{"run_id": run.name, "config_id": config, "bench": bench,
                "trace_last_hash": (read_json(run / "run.json") or {}).get("trace_last_hash")}
               for bench in BENCHES[model] for config in REFERENCES[model].values()
               for run in closed_runs(Path(root), config, bench)]
    manifest = {"schema": "mechanism-trajectories/1", "size": model, "sources": sources, "dropped": dropped,
                "calls": [{"episode_id": c.episode_id, "item_id": c.item_id, "seq": c.seq, "bench": c.bench,
                           "category": c.stratum, "source_config": c.source, "n_prompt": len(c.prompt_ids),
                           "prompt_sha256": c.prompt_sha256, "n_targets": len(c.targets),
                           "targets_sha256": sha256_hex(canonical(list(c.targets)))} for c in calls]}
    path = records.trajectories_file(root, model)
    old = read_json(path)
    if old is not None and canonical(old) != canonical(manifest):
        raise InputsChanged(f"{path} does not match the reference runs now under {root}/runs: move runs/_mechanism aside")
    _write(path, manifest)
    return calls


def is_complete(root: Path, config: str) -> bool:
    manifest = read_json(records.config_dir(root, config) / REPLAY_FILE)
    return bool(manifest) and manifest.get("status") == COMPLETE


def canary(root: Path, config: str, backend: Any, renderer: Any) -> dict[str, Any]:
    """The greedy canary prompts through ``backend``, against the expectation the benchmark runs stored."""
    canaries = load_canaries(REPO / "configs" / "canaries.yaml")
    entry = next((e for e in ExpectedStore(Path(root) / "runs" / "canary_expected.json").entries()
                  if e["config_id"] == config and e["canaries_sha256"] == canaries.sha256 and e["greedy"]), None)
    got = {}
    for prompt in canaries.prompts:
        ids = renderer.render(prompt.messages, prompt.tools).ids
        params = SamplingParams(0.0, 1.0, 0, 0.0, canaries.max_tokens, derive_seed(0, ids), 0)
        got[prompt.id] = sha256_hex(canonical(backend.generate(ids, params, renderer.stop_ids).token_ids))
    if entry is None:
        return {"status": "no expectation", "per_prompt": got}
    differs = sorted(k for k, v in got.items() if entry["per_prompt"].get(k) != v)
    return {"status": "mismatch" if differs else "match", "differs": differs, "per_prompt": got}


def run_check(root: Path, config: str, backend: Any, renderer: Any, calls: Sequence[Call]) -> dict[str, Any]:
    report = {"config_id": config, "utc": utc_now(),
              **cachecheck.check(backend, calls, runtime_of(config), stop_ids=renderer.stop_ids, top_m=TOP_M)}
    _write(records.config_dir(root, config) / CHECK_FILE, report)
    return report


def fallback_scope(root: Path, model: str, calls: Sequence[Call]) -> dict[str, Any]:
    """The fallback scope of ``model``'s shared set, written to ``scope-<model>.json`` the first time and checked after."""
    selection = scopes.select(calls, model)
    stored = {"schema": "mechanism-scope/1", "size": model, **scopes.parameters(), "sha256": scopes.digest(selection),
              "counts": scopes.class_counts(calls, selection), "positions": selection}
    path = records.scope_file(root, model)
    old = read_json(path)
    if old is not None and canonical(old) != canonical(stored):
        raise InputsChanged(f"{path} is not the fallback scope of the present trajectories and constants")
    _write(path, stored)
    return stored


def run_replay(root: Path, config: str, backend: Any, renderer: Any, calls: Sequence[Call], route: str | None,
               log: Callable[[str], None] = print) -> dict[str, Any]:
    folder = records.config_dir(root, config)
    path = folder / REPLAY_FILE
    old = read_json(path) or {}
    _, artifact = load_artifact_manifest(Layout.at(REPO), config)
    # ``route`` is the study's. On full prefill, llama.cpp scores the fallback scope only; MLX scores everything in
    # batched passes (records.build then keeps the scope for both runtimes)
    gguf = runtime_of(config) == "gguf"
    used = route if gguf else cachecheck.mlx_route(route)
    selected = fallback_scope(root, config.split("/")[0], calls) if gguf and route == cachecheck.FULL_PREFILL else None
    identity = {"route": used, "scope": selected["sha256"] if selected else scopes.ALL, "code": code_identity(REPO),
                "artifact_manifest_sha256": artifact, "top_m": TOP_M}
    if any(folder.glob("*.npz")) and any(old.get(k) != v for k, v in identity.items()):
        changed = sorted(k for k, v in identity.items() if old.get(k) != v)
        kind = RouteConflict if "route" in changed else InputsChanged
        raise kind(f"{config}: {', '.join(changed)} changed since this replay began: move {folder} aside")
    manifest = {"schema": "mechanism-replay/1", "config_id": config, **identity, "status": "running",
                "sessions": [*old.get("sessions", []), {"started_utc": utc_now()}], "backend": backend.info()}
    _write(path, manifest)

    def must_match(phase: str) -> None:
        result = canary(root, config, backend, renderer)
        manifest["sessions"][-1][f"canary_{phase}"] = result
        if result["status"] == "mismatch":
            manifest["status"] = "canary_mismatch"
            _write(path, manifest)
            raise CanaryMismatch(f"{config}: the {phase} canary differs on {result['differs']}", result)

    must_match("start")
    options = ({"cache": route == cachecheck.CACHED} if gguf
               else {"chunk": MLX_STEP_CHUNK if used == cachecheck.MLX_STEPS else MLX_BATCH_CHUNK})
    stats = scoring.replay(scoring.BackendScorer(backend, **options), calls, folder, config_id=config,
                           positions=selected["positions"] if selected else None, log=log)
    must_match("end")
    manifest["sessions"][-1].update(ended_utc=utc_now(), **stats)
    manifest["status"] = COMPLETE
    _write(path, manifest)
    return manifest


def _primary_replays(root: Path) -> list[str]:
    """Configs that already hold distributions of the primary route (llama.cpp cached, MLX one token at a time)."""
    out = []
    for path in records.raw_dir(root).glob(f"*/{REPLAY_FILE}"):
        manifest = read_json(path)
        if manifest.get("route") in (cachecheck.CACHED, cachecheck.MLX_STEPS) and any(path.parent.glob("*.npz")):
            out.append(manifest["config_id"])
    return sorted(out)


def measure(root: Path, jobs: Sequence[tuple[str, str]], stage: Callable[[str, str, str | None], dict[str, Any]],
            renderer_for: Callable[[str], Any], *, accept_full_prefill: bool = False,
            log: Callable[[str], None] = print) -> Path:
    """Check, replay what is left, rebuild ``positions.parquet``. ``stage(CHECK|REPLAY, config, route)`` runs one stage."""
    calls = {model: trajectories(root, model, renderer_for(REFERENCES[model]["gguf"]))
             for model in dict.fromkeys(m for m, _ in jobs)}
    pending = [(m, c) for m, c in jobs if not is_complete(root, c)]
    llama = [(m, c) for m, c in pending if runtime_of(c) == "gguf"]
    route_path = records.raw_dir(root) / ROUTE_FILE
    state = records.route_state(root)
    route = state["route"]
    if pending:
        reports = {config: stage(CHECK, config, None) for _, config in pending}
        mlx_failed = [c for _, c in pending if runtime_of(c) == "mlx" and not reports[c]["passed"]]
        if llama:
            found = cachecheck.route_of(reports[c] for _, c in llama)
            if route == cachecheck.CACHED and found == cachecheck.FULL_PREFILL and _primary_replays(root):
                raise RouteConflict(f"the llama.cpp check now fails, but {_primary_replays(root)} were replayed on the "
                                    "primary route: move them aside so that the whole study takes the fallback")
            if route != cachecheck.FULL_PREFILL:              # once full prefill, always full prefill
                route = found
        state["route"] = route
        state["checks"].append({"utc": utc_now(), "route": route,
                                "configs": {c: {k: r.get(k) for k in (
                                    "runtime", "passed", "positions", "passed_positions", "max_abs_delta",
                                    "strict_passed", "strict_passed_positions", "diagnostic")} for c, r in reports.items()}})
        _write(route_path, state)
        if mlx_failed:
            raise MLXCheckFailed(f"MLX forced one token at a time does not reproduce an uninterrupted generation for "
                                 f"{mlx_failed}. Nothing was replayed. Explain it before going on (reports: "
                                 f"runs/_mechanism/<config>/{CHECK_FILE}).")
        if route is None:
            raise ValueError("no llama.cpp check has decided the route yet: start with the llama.cpp configs")
        log(f"route = {route}")
        if llama and route == cachecheck.FULL_PREFILL:
            hours = every = 0.0
            for model, config in llama:
                selected = fallback_scope(root, model, calls[model])["positions"]
                hours += cachecheck.full_prefill_hours(calls[model], [reports[config]], selected) or 0.0
                every += cachecheck.full_prefill_hours(calls[model], [reports[config]]) or 0.0
            message = (f"llama.cpp re-reads the whole prompt at every position. Under the registered fallback scope the "
                       f"llama.cpp replays left take about {hours:.1f} GPU-hours at the speed just measured "
                       f"({every:.0f} for every position; budget for the matched pair, both runtimes: {BUDGET_HOURS:.0f}).")
            log(message)
            if not accept_full_prefill:
                raise FullPrefillNeeded(message + " Rerun with --accept-full-prefill to do that.")
    if route == cachecheck.FULL_PREFILL:                      # records need every size's scope, MLX-only starts too
        for model in calls:
            fallback_scope(root, model, calls[model])
    for _, config in pending:
        stage(REPLAY, config, route)
    return records.write(root)


# ---------------------------------------------------------------------------- command line
def _in_subprocess(root: Path) -> Callable[[str, str, str | None], dict[str, Any]]:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

    def run(stage: str, config: str, route: str | None) -> dict[str, Any]:
        cmd = [sys.executable, "-B", "-m", "samebits.mechanism.measure", "--root", str(root), "--stage", stage,
               "--config", config]
        subprocess.run(cmd + (["--route", route] if route else []), check=True, env=env, cwd=REPO)
        return read_json(records.config_dir(root, config) / (CHECK_FILE if stage == CHECK else REPLAY_FILE))
    return run


def _one_stage(root: Path, stage: str, config: str, route: str | None) -> None:
    from .servers import context_for, open_backend, renderer_for

    model = config.split("/")[0]
    renderer = renderer_for(config)
    calls = trajectories(root, model, renderer)
    log = records.raw_dir(root) / f"llama-server-{stage}.log"
    with open_backend(config, context_for(calls), log) as backend:
        if stage == CHECK:
            report = run_check(root, config, backend, renderer, calls)
            print(json.dumps({k: v for k, v in report.items() if k != "failures"}))
        else:
            run_replay(root, config, backend, renderer, calls, route)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="output root whose runs/ holds the reference runs")
    ap.add_argument("--sizes", nargs="+", default=["2B", "4B", "9B"], choices=["2B", "4B", "9B"])
    ap.add_argument("--tiers", nargs="+", default=["matched"], choices=list(TIERS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--records-only", action="store_true")
    ap.add_argument("--accept-full-prefill", action="store_true")
    ap.add_argument("--force", action="store_true", help="start although another model process is alive")
    ap.add_argument("--stage", choices=[CHECK, REPLAY], help="(internal)")
    ap.add_argument("--config", help="(internal)")
    ap.add_argument("--route", help="(internal)")
    args = ap.parse_args(argv)
    root = (REPO / args.root).resolve()
    if args.stage:
        _one_stage(root, args.stage, args.config, args.route)
        return
    if args.records_only:
        print(records.write(root))
        return
    from .servers import gpu_is_busy, renderer_for

    jobs = plan(args.sizes, args.tiers)
    if args.dry_run:
        for model in dict.fromkeys(m for m, _ in jobs):
            calls, dropped = load_trajectories(root, model, renderer_for(REFERENCES[model]["gguf"]))
            print(f"{model}: {len({c.episode_id for c in calls})} episodes, {len(calls)} calls, "
                  f"{sum(len(c.targets) for c in calls)} positions, {len(dropped)} items dropped")
        for model, config in jobs:
            print(f"  {config}{'  (done)' if is_complete(root, config) else ''}")
        return
    if (busy := gpu_is_busy()) and not args.force:
        raise SystemExit(f"a model process is alive, the GPU is not free:\n{busy}")
    print(measure(root, jobs, _in_subprocess(root), renderer_for, accept_full_prefill=args.accept_full_prefill))


if __name__ == "__main__":
    main()
