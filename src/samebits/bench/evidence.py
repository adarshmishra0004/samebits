"""The "each adapter runs 5 items end to end" check, reproducible with one command.

For one backend (``mock`` = samebits.bench.mock_proxy, or ``llamacpp`` = a real llama-server + samebits.proxy)
it runs, in this order, StateCarry (5 items), BFCL (5 items) and tau2 (5 items, MOCK user simulator, no Gemini),
each against its own proxy process so that each run has its own hash-chained trace:

    runs/_p1-bench-evidence/<run_id>/results.jsonl     adapter output (CONTRACTS §6)
    runs/_p1-bench-evidence/<run_id>/trace.jsonl.zst   the proxy's sealed trace (CONTRACTS §3)
    runs/_p1-bench-evidence/<run_id>/proxy.log, bfcl/  proxy log; BFCL's own result/score trees

then seals each trace and checks it: the hash chain, the X-Samebits-* headers on every event, and that the
trace holds exactly the model calls the adapter counted. Prints one JSON summary.

    .venv/bin/python -m samebits.bench.evidence --backend mock
    .venv/bin/python -m samebits.bench.evidence --backend llamacpp --gguf ~/llm-models/samebits/gguf/qwen35-4b-BF16.gguf

It never touches the Gemini API: tau2 runs with SAMEBITS_SIM=mock and every key variable is removed from the
adapters' environment.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from .. import ledger
from ..gemini import _KEY_NAME, repo_root
from .common import make_run_id

ROOT = repo_root()
OUT = ROOT / "runs" / "_p1-bench-evidence"
ITEMS = ROOT / "src" / "samebits" / "bench" / "items"
PY = ROOT / ".venv" / "bin" / "python"
PY_BENCH = ROOT / ".venv-bench" / "bin" / "python"
TOKENIZER = Path(os.environ.get("MODELS_DIR", Path.home() / "llm-models" / "samebits")) / "hf" / "Qwen3.5-4B"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float = 120.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            if httpx.get(url, timeout=2.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{url} did not come up")


def clean_env() -> dict[str, str]:
    """The adapters' environment: no API key of any kind, and the simulator forced to the mock."""
    env = {k: v for k, v in os.environ.items() if not _KEY_NAME.search(k)}
    env["SAMEBITS_SIM"] = "mock"
    env.pop("SAMEBITS_API_PHASE", None)
    return env


def stop(p: subprocess.Popen[bytes] | None) -> None:
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(20)
    except subprocess.TimeoutExpired:
        p.kill()


def run_bench(bench: str, backend: str, config_id: str, llama_url: str | None, env: dict[str, str]) -> dict[str, Any]:
    run_id = make_run_id(config_id, 0, bench)
    run_dir = OUT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    trace, results = run_dir / "trace.jsonl", run_dir / "results.jsonl"
    port = free_port()
    if backend == "mock":
        cmd = [str(PY), "-m", "samebits.bench.mock_proxy", "--tokenizer", str(TOKENIZER), "--config-id", config_id,
               "--trace", str(trace), "--port", str(port)]
    else:
        cmd = [str(PY), "-m", "samebits.proxy", "--backend", "llamacpp", "--llama-url", llama_url or "", "--tokenizer",
               str(TOKENIZER), "--config-id", config_id, "--temperature", "0.7", "--top-p", "0.8", "--top-k", "20",
               "--run-seed", "0", "--trace", str(trace), "--port", str(port)]
    log = open(run_dir / "proxy.log", "ab")
    proxy = subprocess.Popen(cmd, stdout=log, stderr=log, env=env, cwd=ROOT)
    url = f"http://127.0.0.1:{port}"
    try:
        wait_http(f"{url}/health")
        common = ["--proxy-url", url, "--run-id", run_id, "--config-id", config_id, "--seed", "0", "--out", str(results)]
        if bench == "statecarry":
            for buckets, n in (("4k", "3"), ("8k", "2")):      # 3 + 2 = 5 items, one run, one trace
                subprocess.run([str(PY), "-m", "samebits.bench.statecarry2", "run", *common, "--items",
                                str(ITEMS / "statecarry2_150.json"), "--buckets", buckets, "--limit-per-bucket", n],
                               check=True, env=env, cwd=ROOT)
        elif bench == "bfcl":
            subprocess.run([str(PY_BENCH), "-m", "samebits.bench.bfcl_adapter", *common, "--items",
                            str(ITEMS / "evidence_bfcl_5.json")], check=True, env=env, cwd=ROOT)
        else:
            assert env.get("SAMEBITS_SIM") == "mock"
            subprocess.run([str(PY_BENCH), "-m", "samebits.bench.tau2_adapter", *common, "--items",
                            str(ITEMS / "evidence_tau2_5.json")], check=True, env=env, cwd=ROOT)
        sealed = httpx.post(f"{url}/samebits/trace/close", timeout=120.0).json()
    finally:
        stop(proxy)
        log.close()
    return {"bench": bench, "run_id": run_id, "run_dir": run_dir, "sealed": sealed}


def check(r: dict[str, Any]) -> dict[str, Any]:
    run_dir: Path = r["run_dir"]
    recs = [json.loads(x) for x in (run_dir / "results.jsonl").read_text().splitlines() if x.strip()]
    zst = run_dir / "trace.jsonl.zst"
    report = ledger.check_trace(zst)
    events = [e for e in ledger.read_trace(zst) if e.get("schema") in ledger.TRACE_SCHEMAS]
    bad_headers = [e["seq"] for e in events if (e.get("run_id"), e.get("bench")) != (r["run_id"], r["bench"])
                   or e.get("item_id") is None or e.get("episode_id") is None or e.get("turn") is None]
    by_ep: dict[str, list[int]] = {}
    for e in events:
        by_ep.setdefault(e["episode_id"], []).append(e["turn"])
    calls = {x["episode_id"]: x["n_model_calls"] for x in recs}
    consistent = (set(by_ep) == set(calls)
                  and all(sorted(by_ep[k]) == list(range(calls[k])) for k in calls))     # turns 0..n-1, counted == traced
    return {
        "bench": r["bench"], "run_id": r["run_id"], "episodes": len(recs), "successes": sum(x["success"] for x in recs),
        "results": str(run_dir / "results.jsonl"), "trace": str(zst), "trace_events": len(events),
        "trace_chain_ok": getattr(report, "ok", None), "trace_last_hash": r["sealed"].get("last_hash"),
        "events_with_missing_or_wrong_headers": bad_headers, "trace_matches_results": bool(consistent),
        "sim": sorted({x["meta"].get("simulator") for x in recs}) if r["bench"] == "tau2" else None,
        "sim_calls": sum(x.get("sim_calls", 0) for x in recs) if r["bench"] == "tau2" else None,
        "sim_cost_usd": sum(x.get("sim_cost_usd", 0) for x in recs) if r["bench"] == "tau2" else None,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mock", "llamacpp"], required=True)
    ap.add_argument("--gguf", help="GGUF file (llamacpp only)")
    ap.add_argument("--ctx", type=int, default=16384, help="llama-server context (llamacpp only)")
    ap.add_argument("--benches", nargs="*", default=["statecarry", "bfcl", "tau2"])
    args = ap.parse_args(argv)
    config_id = "qwen35-4b/mock/scripted" if args.backend == "mock" else "qwen35-4b/gguf/BF16"
    env = clean_env()
    llama: subprocess.Popen[bytes] | None = None
    llama_url = None
    if args.backend == "llamacpp":
        if not args.gguf:
            ap.error("--gguf is required for --backend llamacpp")
        port = free_port()
        OUT.mkdir(parents=True, exist_ok=True)
        llama = subprocess.Popen([str(ROOT / "scripts" / "serve_llamacpp.sh"), os.path.expanduser(args.gguf), str(port),
                                  str(args.ctx)], stdout=open(OUT / f"llama-server-{port}.log", "ab"),
                                 stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        llama_url = f"http://127.0.0.1:{port}"
        wait_http(f"{llama_url}/health", timeout=300.0)
    ledger_file = ROOT / "runs" / "api_ledger.jsonl"
    n_ledger = lambda: len(ledger_file.read_text().splitlines()) if ledger_file.exists() else 0  # noqa: E731
    ledger_before = n_ledger()
    summary = []
    try:
        for bench in args.benches:
            summary.append(check(run_bench(bench, args.backend, config_id, llama_url, env)))
            print(json.dumps(summary[-1]), flush=True)
    finally:
        stop(llama)
    gemini_calls_added = n_ledger() - ledger_before          # the Gemini ledger must not have grown
    print(json.dumps({"backend": args.backend, "config_id": config_id, "gemini_ledger_lines_added": gemini_calls_added,
                      "runs": summary}, indent=1))
    if gemini_calls_added:
        sys.exit("the Gemini ledger grew during an evidence run: that must never happen")
    if not all(s["trace_chain_ok"] and s["trace_matches_results"] and not s["events_with_missing_or_wrong_headers"] for s in summary):
        sys.exit("evidence check FAILED (see the summary above)")


if __name__ == "__main__":
    main()
