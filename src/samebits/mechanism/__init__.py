"""The H3 teacher-forcing test (PREREGISTRATION Decision 17): divergence at decision tokens vs prose tokens, quant
against the reference of the same runtime, on one shared set of reference trajectories.

This package MEASURES (``measure`` -> ``<root>/data/mechanism/positions.parquet``) and provides the pure statistic
functions (``aggregate``) that ``samebits.analysis.h3`` calls. How to run it and what it writes: ``docs/mechanism.md``.
Nothing here loads a model on import.
"""
from __future__ import annotations
