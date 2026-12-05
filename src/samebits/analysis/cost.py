"""Cost (Decision 16, Scope): descriptive numbers per config, with no tests.

* disk GB and bits per weight, from the artifact manifests (bpw must equal what scoring wrote into items.parquet);
* peak memory: the maximum over the episodes that record it, of the process that holds the model, the same measure
  in both runtimes (Decision 18); and for GGUF configs the proxy's own peak beside it, the Python overhead that the
  MLX number includes;
* median prefill and decode tok/s with the quartiles, per benchmark and at StateCarry 4k and 32k;
* Gemini spend of the scored runs, in total and per tau2 episode, and beside it the total of the spend ledger,
  which covers every phase, including attempts that never became a scored run.

Speed and memory come from run seed 0; the spend counts every tau2 episode, both seeds, because it was all paid.
A figure the evidence does not hold is written as null with the verdict "not recorded".
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .context import Analysis
from .design import COST_BUCKETS, DEFAULT_RECIPE, MAIN_SEED, MATCHED, SIZES, config_id, parse_config_id
from .load import LoadError, Row
from .records import NOT_COMPUTABLE, NOT_RECORDED, record

Record = dict[str, Any]
SPEEDS = ("prefill_tps", "decode_tps")
QUANTILES = (("median", 0.5), ("q25", 0.25), ("q75", 0.75))


def size_records(an: Analysis) -> list[Record]:
    """bpw and disk size per config, and the residual size gap of the matched pairs (Decision 7)."""
    bpw: dict[str, float | None] = {}
    out = []
    for config in an.items.configs():
        stated = {r["bpw_all"] for r in an.items.select(config=config)}
        if len(stated) > 1:
            raise LoadError(f"{config}: rows disagree on bpw_all ({sorted(map(str, stated))})")
        manifest = an.manifests.get(config) or {}
        value, scored = manifest.get("bpw_all"), stated.pop()
        if value is not None and scored is not None and abs(value - scored) > 1e-6:
            raise LoadError(f"{config}: the artifact manifest says bpw_all {value}, items.parquet says {scored}; "
                            "the manifest changed after scoring")
        files = manifest.get("files") or []
        gb = math.fsum(f["bytes"] for f in files) / 1e9 if files else None
        bpw[config] = value
        size = parse_config_id(config)[0]
        for cid, kind, number in ((f"bpw/{config}", "bits_per_weight", value),
                                  (f"cost/disk_gb/{config}", "disk_gb", gb)):
            out.append(record(cid, kind, size=size, configs=(config,), estimate=number,
                              verdict=None if number is not None else NOT_RECORDED))
    for size in SIZES:
        for name, pair in (("matched", MATCHED), ("default_recipe", DEFAULT_RECIPE)):
            gguf, mlx = config_id(size, "gguf", pair["gguf"]), config_id(size, "mlx", pair["mlx"])
            a, b = bpw.get(gguf), bpw.get(mlx)
            gap = None if a is None or b is None else a - b
            out.append(record(f"bpw_gap/{size}/{name}", "bits_per_weight_gap_gguf_minus_mlx", size=size,
                              configs=(gguf, mlx), estimate=gap, verdict=None if gap is not None else NOT_COMPUTABLE))
    return out


def _recorded(rows: list[Row], column: str) -> list[float]:
    return sorted(float(r[column]) for r in rows if r[column] is not None)


def memory_records(an: Analysis) -> list[Record]:
    out = []
    for config in an.items.configs():
        size, runtime, _ = parse_config_id(config)
        rows = an.items.select(config=config, seed=MAIN_SEED)
        figures = [("peak_mem_gb", "peak_memory_gb_max")]
        if runtime == "gguf":                                   # the MLX model's process is the proxy itself
            figures.append(("proxy_peak_mem_gb", "python_overhead_gb_max"))
        for column, kind in figures:
            values = _recorded(rows, column)
            out.append(record(f"cost/{column}/{config}", kind, size=size, configs=(config,), n_items=len(values),
                              n_dropped=len(rows) - len(values), estimate=values[-1] if values else None,
                              verdict=None if values else NOT_RECORDED))
    return out


def speed_records(an: Analysis) -> list[Record]:
    out = []
    for config in an.items.configs():
        size = parse_config_id(config)[0]
        for bench in an.items.benches(config):
            rows = list(an.items.cell(config, bench, MAIN_SEED).values())
            groups = [(bench, rows)]
            if bench == "statecarry":
                groups += [(f"{bench}_{b}", [r for r in rows if r["category"] == b]) for b in COST_BUCKETS]
            for group, members in groups:
                for column in SPEEDS:
                    values = _recorded(members, column)
                    for name, q in QUANTILES:
                        out.append(record(f"cost/{column}/{config}/{group}/{name}", f"{column}_{name}", size=size,
                                          bench=bench, configs=(config,), n_items=len(values),
                                          n_dropped=len(members) - len(values),
                                          estimate=float(np.quantile(values, q)) if values else None,
                                          verdict=None if values else NOT_RECORDED))
    return out


def gemini_records(an: Analysis) -> list[Record]:
    paid = an.items.select(bench="tau2")
    configs = sorted({r["config_id"] for r in paid})
    scopes: list[tuple[str, str | None, list[str], list[Row]]] = [("cost/gemini_usd", None, configs, paid)]
    scopes += [(f"cost/gemini_usd/{c}", parse_config_id(c)[0], [c], [r for r in paid if r["config_id"] == c])
               for c in configs]
    out = []
    for stem, size, used, rows in scopes:
        costs = _recorded(rows, "sim_cost_usd")
        total = math.fsum(costs) if costs else None                      # fsum: independent of the row order
        for name, kind, number in (("total", "gemini_usd_total", total),
                                   ("per_tau2_episode", "gemini_usd_per_tau2_episode",
                                    None if total is None else total / len(costs))):
            out.append(record(f"{stem}/{name}", kind, size=size, bench="tau2", configs=used, n_items=len(costs),
                              n_dropped=len(rows) - len(costs), estimate=number,
                              verdict=None if number is not None else NOT_RECORDED))
    return out


def ledger_record(an: Analysis) -> Record:
    """Every real call the ledger holds (cache hits cost nothing): the same sum as ``samebits.gemini``'s spend."""
    paid = None if an.ledger is None else [float(r["cost_usd"]) for r in an.ledger if not r["cache_hit"]]
    return record("cost/gemini_usd/ledger_total", "gemini_usd_ledger_total", bench="tau2",
                  n_items=None if paid is None else len(paid), estimate=None if paid is None else math.fsum(paid),
                  verdict=NOT_RECORDED if paid is None else None)


def cost_records(an: Analysis) -> list[Record]:
    return [*size_records(an), *memory_records(an), *speed_records(an), *gemini_records(an), ledger_record(an)]
