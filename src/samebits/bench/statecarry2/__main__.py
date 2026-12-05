"""CLI of StateCarry version 2.

    python -m samebits.bench.statecarry2 dev    --tokenizer ~/llm-models/samebits/hf/Qwen3.5-4B [--out F]
    python -m samebits.bench.statecarry2 study  --tokenizer ... --levels 3 4 5 [--out F]      # the triple the development run chose
    python -m samebits.bench.statecarry2 verify --dataset F [--tokenizer ...]                 # the independent solver and every check
    python -m samebits.bench.statecarry2 items  --dataset F --out LIST                        # the runner's item list
    python -m samebits.bench.statecarry2 run    --endpoint E --items LIST --seed S --run-id R --out-dir D
    python -m samebits.bench.statecarry2 levels --output-root dev-statecarry2                 # Decision 19's level rule
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

from samebits.bench import statecarry as v1
from samebits.bench.common import add_runner_args, emit_summary, endpoint_to_proxy_url, make_run_id
from samebits.errors import run_adapter_main
from samebits.gemini import repo_root

from . import checks, generate, levels
from .run import dataset_for_items, run, selected_ids


def _relative(path: Path) -> str:
    root = repo_root().resolve()
    path = path.resolve()
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="samebits.bench.statecarry2", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev")
    s = sub.add_parser("study")
    s.add_argument("--levels", type=int, nargs=3, required=True)
    for p, default in ((d, generate.DEV_FILE), (s, generate.STUDY_FILE)):
        p.add_argument("--tokenizer", required=True, help="original HF checkpoint dir (template + tokenizer)")
        p.add_argument("--out", type=Path, default=default)
    v = sub.add_parser("verify")
    v.add_argument("--dataset", type=Path, required=True)
    v.add_argument("--tokenizer", help="also re-render every prompt and compare the token count")
    i = sub.add_parser("items")
    i.add_argument("--dataset", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)
    lv = sub.add_parser("levels", help=f"choose the study's three levels from the six references' development run "
                                       f"(exit {levels.NO_TRIPLE}: no triple qualifies)")
    lv.add_argument("--output-root", type=Path, required=True, help="the development run's output root (holds data/items.parquet)")
    lv.add_argument("--dataset", type=Path, default=generate.DEV_FILE)
    lv.add_argument("--out", type=Path, default=generate.DEV_FILE.with_suffix(".md"))
    r = sub.add_parser("run", help="the runner calls: run --endpoint E --items F --seed S --run-id R --out-dir D")
    add_runner_args(r)
    r.add_argument("--proxy-url", help="same as --endpoint (older spelling)")
    r.add_argument("--items", required=True, help="item-list JSON that names its dataset")
    r.add_argument("--run-id")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--buckets", nargs="*", choices=list(generate.BUCKETS))
    r.add_argument("--limit-per-bucket", type=int)
    r.add_argument("--out", help="results.jsonl path (default <out-dir>/results.jsonl)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    if args.cmd in ("dev", "study"):
        doc = (generate.generate_dev(args.tokenizer) if args.cmd == "dev"
               else generate.generate_study(args.tokenizer, tuple(args.levels)))
        report = checks.verify(doc)
        if not report["ok"]:
            raise SystemExit(f"the generated set fails its checks: {report['problems']}")
        emit_summary({"file": str(args.out), "sha256": generate.write_dataset(doc, args.out), **report})
    elif args.cmd == "verify":
        renderer = generate._renderer(args.tokenizer, None) if args.tokenizer else None
        report = checks.verify(v1.load_dataset(args.dataset, args.dataset.with_suffix(".sha256")), renderer)
        emit_summary({**report, "sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest()})
        if not report["ok"]:
            raise SystemExit(1)
    elif args.cmd == "items":
        blob = args.dataset.read_bytes()
        doc = generate.make_items_doc(generate.load_dataset(args.dataset), hashlib.sha256(blob).hexdigest(),
                                      _relative(args.dataset))
        text = generate.items_text(doc)
        args.out.write_text(text, encoding="utf-8")
        emit_summary({"file": str(args.out), "sha256": generate.sha256_text(text), "items": len(doc["items"])})
    elif args.cmd == "levels":
        root = args.output_root if args.output_root.is_absolute() else repo_root() / args.output_root
        summary = levels.run(root / "data" / "items.parquet", args.dataset, args.out)
        emit_summary(summary)
        if summary["chosen"] is None:
            raise SystemExit(levels.NO_TRIPLE)
    else:
        run_id = args.run_id or make_run_id(args.config_id or "adhoc/gguf/adhoc", args.seed, "statecarry")
        out = Path(args.out) if args.out else (Path(args.out_dir) if args.out_dir else repo_root() / "runs" / run_id) / "results.jsonl"
        dataset, items = dataset_for_items(args.items)
        summary = run(proxy_url=endpoint_to_proxy_url(args.endpoint or args.proxy_url or "http://127.0.0.1:8100"),
                      run_id=run_id, seed=args.seed, out_path=out, dataset=dataset, buckets=args.buckets,
                      limit_per_bucket=args.limit_per_bucket,
                      task_ids=selected_ids(items, args.config_id.split("/")[0] if args.config_id else None))
        emit_summary({**summary, "results": str(out)})


if __name__ == "__main__":
    run_adapter_main(main)
