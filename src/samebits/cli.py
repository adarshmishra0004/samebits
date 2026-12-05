"""``samebits`` command line (``python -m samebits.cli ...``).

    samebits run spec.yaml [--dry-run] [--max-runs N] [--mock]   run the cells that have no closed run yet
    samebits score                                       runs/ -> data/items.parquet
    samebits ctx-report                                  longest prompt per benchmark vs the server context
    samebits analyze [--root DIR] [--ledger FILE]        data/items.parquet -> data/claims.json
    samebits verify [--deep] [--release] [--ledger PUBLISHED.md]  check chains, ledger, manifests, rescoring, claims
    samebits replay --sample N [--seed S] [--cover]      replay audit: re-send N traced calls, tokens must be identical

Every command takes --output-root DIR (where runs/, data/ and LEDGER.md live; the run spec's output_root by default; the pilot: pilot).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .ledger import Layout

EXIT_ABORTED = 3


def _layout(args: argparse.Namespace, spec_output_root: str | None = None) -> Layout:
    """``--output-root`` (else the run spec's ``output_root``, else the repository root) is where runs/, data/ and
    LEDGER.md live. The pilot uses ``pilot`` so that it never mixes with the main study."""
    return Layout.at(args.root, getattr(args, "output_root", None) or spec_output_root)


def cmd_run(args: argparse.Namespace) -> int:
    from .runner import BatchAborted, LocalLauncher, MockLauncher, RunSpec, run_batch

    spec = RunSpec.from_yaml(args.spec)
    layout = _layout(args, spec.output_root)
    if args.mock:
        os.environ["SAMEBITS_SIM"] = "mock"      # a mock run can never reach the paid simulator, whatever the shell says
        print("MOCK RUN: scripted backend, mock simulator. No model, no Gemini call. Not evidence of anything.")
        launcher = MockLauncher(layout)
    else:
        launcher = LocalLauncher(layout, spec.server)
    try:
        res = run_batch(spec, layout, launcher, max_runs=args.max_runs, dry_run=args.dry_run, mock=args.mock)
    except BatchAborted as e:
        print(f"BATCH ABORTED: {e}", file=sys.stderr)
        return EXIT_ABORTED
    print(f"done: {len(res.ran)} runs closed, {len(res.skipped)} skipped, {res.retries} infrastructure retries")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    from .score import ScoreError, write_items

    layout = _layout(args)
    try:
        out, table = write_items(layout, args.out)
    except ScoreError as e:
        print(f"scoring failed: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out} ({table.num_rows} rows)")
    return 0


def cmd_ctx_report(args: argparse.Namespace) -> int:
    from .ctxreport import collect, render

    print(render(collect(_layout(args))))
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from .analysis.__main__ import analyze

    layout = _layout(args)
    return analyze(args.data_root.resolve() if args.data_root else layout.out_root, repo=layout.root, ledger=args.ledger)


def cmd_verify(args: argparse.Namespace) -> int:
    from .verify import verify

    report = verify(_layout(args), deep=args.deep, ledger_path=args.ledger, release=args.release)
    print(report.render())
    return 0 if report.ok else 1


def cmd_replay(args: argparse.Namespace) -> int:
    from .replay import ReplayError, audit, hf_renderers, load_tool_order, render_markdown, write_report
    from .runner import LocalLauncher, MockLauncher

    layout = _layout(args)
    if args.mock:
        os.environ["SAMEBITS_SIM"] = "mock"
        launcher = MockLauncher(layout)
    else:
        launcher = LocalLauncher(layout, {"health_timeout_s": args.health_timeout_s})
    # a model's exact prompt needs the checkpoint's own tokenizer; the mock backend has none
    check = not (args.mock or args.no_prompt_check)
    try:
        rep = audit(layout, launcher, args.sample, args.seed, cover=args.cover, include_canary=args.include_canary,
                    configs=args.config or None, renderer_for=hf_renderers(layout) if check else None,
                    tool_order=load_tool_order(args.tool_order) if args.tool_order else None, sample_from=args.sample_from or None)
    except ReplayError as e:
        print(f"replay audit not possible: {e}", file=sys.stderr)
        return 2
    j, m = write_report(layout, rep, args.out)
    print(render_markdown(rep).split("## Replayed, by runtime")[0].rstrip())
    print(f"report: {layout.rel(j)} and {layout.rel(m)}")
    return 0 if rep["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="samebits", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, help="repository root (default: the folder that holds configs/)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    out = argparse.ArgumentParser(add_help=False)
    out.add_argument("--output-root", type=Path, default=None, metavar="DIR",
                     help="where runs/, data/ and LEDGER.md live, relative to the repository root (default: the run spec's "
                          "output_root, else the root itself). The pilot uses `pilot`; artifacts, configs and the "
                          "Gemini ledger and cache stay at the repository root")

    p = sub.add_parser("run", parents=[out], help="run a spec: configs x benches x seeds, resumable")
    p.add_argument("spec", type=Path)
    p.add_argument("--dry-run", action="store_true", help="list what would run, start nothing")
    p.add_argument("--max-runs", type=int, help="stop after this many runs (smoke tests)")
    p.add_argument("--mock", action="store_true",
                   help="scripted backend and mock simulator instead of a model: shake down the whole pipeline, no GPU, no Gemini")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("score", parents=[out], help="rescore runs/ into data/items.parquet")
    p.add_argument("--out", type=Path, help="write here instead of data/items.parquet")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("ctx-report", parents=[out], help="longest prompt per benchmark vs the server's context window (sizes the pilot)")
    p.set_defaults(fn=cmd_ctx_report)

    p = sub.add_parser("analyze", help="data/items.parquet -> data/claims.json, every number the paper cites")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--root", dest="data_root", type=Path, metavar="DIR",
                       help="the folder that holds data/ and runs/ (default: --output-root, else the repository root); "
                            "the artifact manifests are always the repository's")
    where.add_argument("--output-root", type=Path, default=None, metavar="DIR",
                       help="the same folder, relative to the repository root, as in the other commands")
    p.add_argument("--ledger", type=Path, help="the Gemini spend ledger to copy beside claims.json (default: "
                                               "<repository>/runs/api_ledger.jsonl, else the copy already there)")
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("verify", parents=[out], help="check hash chains, ledger, manifests; rescore, rebuild claims.json and diff")
    p.add_argument("--deep", action="store_true", help="also re-hash every model file (slow)")
    p.add_argument("--release", action="store_true", help="check a published data set: also fail if data/claims.json is missing")
    p.add_argument("--ledger", type=Path, help="check against this copy of LEDGER.md (e.g. the one in the public repository)")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("replay", parents=[out], help="replay audit: re-send N traced calls through a fresh proxy; tokens must be identical")
    p.add_argument("--sample", type=int, required=True, metavar="N", help="how many traced calls to replay (the pilot: 30, about 1%%)")
    p.add_argument("--seed", type=int, default=0, help="seed of the random choice (the same seed picks the same calls)")
    p.add_argument("--cover", action="store_true", help="first take one call from every (runtime, benchmark), then random ones")
    p.add_argument("--config", action="append", help="only calls of this config id (repeatable)")
    p.add_argument("--include-canary", action="store_true", help="also sample the canary calls (the runner already checks them twice)")
    p.add_argument("--sample-from", action="append", choices=["statecarry", "bfcl-single-turn", "bfcl-multi-turn", "tau2"],
                   help="only calls of this kind (repeatable; default: every kind whose prompt can be rebuilt)")
    p.add_argument("--tool-order", type=Path, metavar="TOOLS.json",
                   help="table {canonical tool: tool in its original key order}, to rebuild a trace/1 prompt whose tools were not "
                        "written in sorted order")
    p.add_argument("--no-prompt-check", action="store_true", help="sample without rendering the prompts first (the mock backend never does)")
    p.add_argument("--out", type=Path, help="write the report here (default: <output root>/replay/)")
    p.add_argument("--health-timeout-s", type=float, default=900.0, help="how long to wait for a model server to load")
    p.add_argument("--mock", action="store_true", help="scripted backend instead of a model: test the audit itself, no GPU")
    p.set_defaults(fn=cmd_replay)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
