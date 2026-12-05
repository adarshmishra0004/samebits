#!/usr/bin/env python
"""Run the canary prompts (configs/canaries.yaml) for one or more configs through the PRODUCTION launcher
(the same proxy command line the runner builds), twice each (start and end), without touching runs/canary_expected.json.

    .venv/bin/python scripts/canary_arm.py qwen35-4b/mlx/4bit-gs64 qwen35-4b/mlx/4bit-gs64-fp32head

Per config it prints whether the five greedy outputs are bit-identical between the two phases (the canary
contract), their hash, and the speed. With several configs it also compares the first generated tokens, so the
float32-head arm can be checked against the 4bit-gs64 files it shares. Needs the GPU: run it when no build is running.
The scratch trace lives in runs/_canary/<config>/ (folders starting with _ are not runs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from samebits import canary as C  # noqa: E402
from samebits.ledger import TRACE_SCHEMAS, Layout, read_trace  # noqa: E402
from samebits.runner import LocalLauncher, RunSpec  # noqa: E402


def check(layout: Layout, spec: RunSpec, canaries: C.CanarySet, config_id: str, out: Path) -> dict:
    run_dir = out / config_id.replace("/", "_")
    run_dir.mkdir(parents=True, exist_ok=True)
    trace = run_dir / "trace.jsonl"
    for p in (trace, run_dir / "trace.jsonl.zst"):
        p.unlink(missing_ok=True)
    launcher = LocalLauncher(layout, spec.server)
    launcher.prepare(config_id, 32768)
    server = launcher.start(config_id, spec.sampling_for(0), trace, run_dir)
    try:
        run_id = f"canary-{config_id.replace('/', '_')}"
        start = C.run_canaries(server.origin, canaries, run_id, trace, "start")
        end = C.run_canaries(server.origin, canaries, run_id, trace, "end")
        server.close_trace()
    finally:
        server.stop()
        launcher.shutdown()
    events = [e for e in read_trace(run_dir / "trace.jsonl.zst") if e.get("schema") in TRACE_SCHEMAS and e.get("bench") == "canary"]
    first = {e["item_id"]: e for e in events if e["turn"] == 0}
    steps = sum(e["extra"].get("decode_steps", 0) for e in first.values())
    ms = sum(e["decode_ms"] for e in first.values())
    return {"config_id": config_id, "stable_start_vs_end": start.hash == end.hash, "hash": start.hash,
            "fp32_head": sorted({str(e["extra"].get("fp32_head")) for e in events}),
            "decode_tok_per_s": round(1000 * steps / ms, 1) if ms else None,
            "outputs": {k: e["output_ids"] for k, e in first.items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "_canary")
    ap.add_argument("--compare-tokens", type=int, default=24, help="how many leading tokens to compare between configs")
    args = ap.parse_args()
    layout = Layout.at(ROOT)
    spec = RunSpec.from_yaml(ROOT / "configs" / "study.yaml")
    canaries = C.load_canaries(ROOT / "configs" / "canaries.yaml")
    results = [check(layout, spec, canaries, c, args.out) for c in args.configs]
    report = {"results": [{k: v for k, v in r.items() if k != "outputs"} for r in results]}
    if len(results) > 1:
        base = results[0]["outputs"]
        n = args.compare_tokens
        report["leading_tokens_identical_to_first_config"] = {
            r["config_id"]: f"{sum(r['outputs'][k][:n] == base[k][:n] for k in base)}/{len(base)} prompts" for r in results[1:]}
    print(json.dumps(report, indent=1))
    return 0 if all(r["stable_start_vs_end"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
