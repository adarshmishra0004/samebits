"""``samebits analyze`` / ``python -m samebits.analysis --root <dir>``: <dir>/data/items.parquet ->
<dir>/data/claims.json, beside a copy of the spend ledger it was built from.

Prints counts only, never an estimate or a verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .claims import write_claims
from .load import REPO, LoadError
from .stats import N_BOOT, N_PERM


def analyze(root: Path, *, repo: Path = REPO, ledger: Path | None = None, n_boot: int = N_BOOT,
            n_perm: int = N_PERM) -> int:
    try:
        out, text = write_claims(root, repo=repo, ledger=ledger, n_boot=n_boot, n_perm=n_perm)
    except LoadError as e:
        print(f"analysis not possible: {e}", file=sys.stderr)
        return 1
    n = len(json.loads(text)["claims"])
    print(f"wrote {out} ({n} claims, sha256 {hashlib.sha256(text.encode()).hexdigest()})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="samebits.analysis", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="the folder that holds data/items.parquet and runs/")
    ap.add_argument("--repo", type=Path, default=REPO, help="the folder that holds artifacts/ (default: %(default)s)")
    ap.add_argument("--ledger", type=Path, help="the Gemini spend ledger to copy (default: <repo>/runs/api_ledger.jsonl)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT,
                    help="bootstrap resamples (pre-registered: %(default)s; verify accepts no other)")
    ap.add_argument("--n-perm", type=int, default=N_PERM, help="permutations (pre-registered: %(default)s)")
    args = ap.parse_args(argv)
    return analyze(args.root, repo=args.repo, ledger=args.ledger, n_boot=args.n_boot, n_perm=args.n_perm)


if __name__ == "__main__":
    raise SystemExit(main())
