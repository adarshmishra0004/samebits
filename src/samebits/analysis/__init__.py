"""The samebits analysis (PLAN.md layer 5): ``data/items.parquet`` -> ``data/claims.json``.

Inputs, all hashed into claims.json: ``<root>/data/items.parquet``; the saved results of its tau2 and StateCarry runs
(``<root>/runs/<run_id>/results.jsonl``); ``<root>/data/mechanism/positions.parquet`` (H3's teacher-forcing test);
a copy of the Gemini spend ledger; and the artifact manifests (cost figures). Every statistical choice is fixed by
PREREGISTRATION.md §5 and Decisions 11 and 16-20.

    .venv/bin/samebits analyze [--root <dir>]      # writes <dir>/data/claims.json
    .venv/bin/samebits verify                      # rebuilds it and fails on any byte of difference
"""
from __future__ import annotations
