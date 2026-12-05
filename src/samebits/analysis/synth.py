"""A synthetic ``data/items.parquet`` with the study's real config ids, item ids, categories and counts, and
effects you choose to plant. Used to test the analysis and to compare its estimates with a known truth.

    .venv/bin/python -m samebits.analysis.synth --out <dir>      # <dir>/data/items.parquet + <dir>/truth.json

The cells come from ``configs/study.yaml`` and the item lists it names (read only). Every episode is a Bernoulli
draw; configs share each item's random number with probability ``common_random``, which imitates the common
random numbers of Decision 9. It writes the saved results of the tau2 and StateCarry runs too, with planted step
limits and failure types, and a synthetic ``data/mechanism/positions.parquet`` (Decision 17's
frozen items and comparisons) with a planted excess flip rate at decision tokens. Nothing here is evidence of
anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from samebits.bench.statecarry2.scenarios import ORDER_OF_SCENARIOS, SCENARIOS
from samebits.ledger import Layout, canonical, split_config_id
from samebits.manifest import load_artifact_manifest
from samebits.mechanism import design as mech_design
from samebits.mechanism import records as mech
from samebits.mechanism import trajectories
from samebits.runner import RunSpec, load_grid, load_items
from samebits.score import SCHEMA, size_from_model

from .context import Analysis
from .design import BUCKET_TOKENS, CALIBRATED, DEFAULT_RECIPE, FP32HEAD, MATCHED, is_reference, parse_config_id
from .h3 import POSITIONS_RELPATH
from .load import ITEMS_RELPATH, REPO, RESULTS_RELPATH, Items

ITEM_KEYS = {"bfcl": ("id", "category"), "tau2": ("task_id", "domain"), "statecarry": ("id", "bucket")}
IRRELEVANCE = ("irrelevance", "live_irrelevance")


@dataclass(frozen=True)
class Effects:
    """The planted truth, in success probability. Damage = reference - quant."""

    reference: dict[str, float] = field(default_factory=lambda: {"bfcl": 0.75, "tau2": 0.62, "statecarry": 0.84})
    reference_size_shift: dict[str, float] = field(default_factory=lambda: {"2B": -0.05, "4B": 0.0, "9B": 0.04})
    # categories planted outside Decision 11's 10%-95% band
    category_reference: dict[str, float] = field(default_factory=lambda: {
        "bfcl/irrelevance": 0.995, "bfcl/multi_turn_long_context": 0.02})
    item_spread: float = 0.08                  # items differ: reference p is uniform within +- this
    mlx_reference_offset: float = 0.0          # H0-runtime: MLX reference minus GGUF reference
    size_scale: dict[str, float] = field(default_factory=lambda: {"2B": 1.5, "4B": 1.0, "9B": 0.4})   # H5
    gguf_damage: float = 0.07                  # Q4_K_M, before the size scale
    format_gap: float = 0.18                   # extra damage of MLX 4bit-gs32, before the size scale (H1)
    context_slope: float = 0.04                # extra MLX damage per doubling of StateCarry's context (H4)
    calibration_closes: float = 0.90           # share of the gap that Q4_K_M-imat vs DWQ no longer shows (H2)
    default_recipe_extra: float = 0.05         # 4bit-gs64 on top of gs32
    other_damage: dict[str, float] = field(default_factory=lambda: {
        "gguf/Q8_0": 0.01, "gguf/Q6_K": 0.02, "gguf/Q5_K_M": 0.04, "gguf/Q3_K_M-imat": 0.18,
        "gguf/IQ4_XS-imat": 0.09, "mlx/8bit": 0.01, "mlx/6bit": 0.03, "mlx/5bit": 0.06, "mlx/3bit-gs64": 0.30,
        "mlx/mixed_4_6": 0.12, "mlx/mxfp4": 0.20})
    fp32head_gain: float = 0.02                # fp32-head over 4bit-gs64
    common_random: float = 0.9
    step_limit_ref: float = 0.10               # share of a reference's failed tau2 conversations at the step limit ...
    step_limit_quant: float = 0.40             # ... and of a quant's (Decision 20)
    looked_up_again: float = 0.15              # share of failed StateCarry episodes that only look the record up
    other_failure: float = 0.10                # ... and that fail without a labelled argument or that lookup
    failure_mix: dict[str, float] = field(default_factory=lambda: {    # the label of a wrong argument (Decision 19);
        "superseded": 0.5, "other_record": 0.2, "near_miss": 0.2, "other": 0.1})   # a failed call has 1 to 3 of them


@dataclass(frozen=True)
class MechanismEffects:
    """The planted truth of the teacher-forcing test. Every position of a reference has a margin; a prose token
    flips with probability ``base * exp(-margin)``, a decision token with that plus the comparison's excess, so
    the true D of a comparison is its excess."""

    matched: dict[str, dict[str, float]] = field(default_factory=lambda: {
        "2B": {"gguf": 0.08, "mlx": 0.14}, "4B": {"gguf": 0.07, "mlx": 0.11}, "9B": {"gguf": 0.0, "mlx": 0.01}})
    calibrated: float = 0.03
    placebo: float = 0.0
    base: float = 0.25

    def excess(self, comparison: str, size: str, runtime: str) -> float:
        return self.matched[size][runtime] if comparison == "matched" else getattr(self, comparison)


def generate_positions(effects: MechanismEffects | None = None, seed: int = 0) -> pa.Table:
    """A ``mechanism-positions/1`` table over Decision 17's frozen items: every comparison, complete."""
    effects = effects or MechanismEffects()
    shape = ["opener", "name", "name", "value", "value", "value", "reply_start"] + ["prose"] * 24 + ["scaffold"] * 5 + ["stop"]
    columns: dict[str, list[Any]] = {name: [] for name in mech.ARROW.names}
    included = []
    for comparison, model, runtime, ref, quant in mech.comparisons():
        size = mech_design.SIZE_LABEL[model]
        extra = effects.excess(comparison, size, runtime)
        episodes = 0
        for bench in mech_design.BENCHES[model]:
            for item in trajectories.frozen_items(bench):
                stratum, item_id = trajectories.item_key(bench, item)
                # the reference's side (margins) is the same in every comparison that has this reference
                at = np.random.default_rng([seed, int(_unit("ref", ref, item_id) * 2 ** 40)])
                margins = at.exponential(2.0, size=len(shape))
                rng = np.random.default_rng([seed, int(_unit(comparison, ref, quant, item_id) * 2 ** 40)])
                decision = np.isin(shape, ("opener", "name", "value"))
                chance = effects.base * np.exp(-margins) + extra * decision
                flip = rng.random(len(shape)) < chance
                kl = flip * rng.uniform(0.5, 1.5, len(shape)) + 0.02 * rng.random(len(shape))
                episodes += 1
                for i, cls in enumerate(shape):
                    row = {"comparison": comparison, "size": size, "runtime": runtime, "ref_config": ref,
                           "q_config": quant, "bench": bench, "category": stratum, "item_id": item_id,
                           "episode_id": f"{bench}:{item_id}:s0", "source_config": ref, "seq": 0, "position": i,
                           "token_id": 100 + i, "token_class": cls, "flip": bool(flip[i]),
                           "margin": round(float(margins[i]), 6), "kl": round(float(kl[i]), 6),
                           "kl_renorm": round(float(kl[i]), 6), "n_support": 64, "n_floored": int(rng.random() < 0.01),
                           "ref_tie": bool(margins[i] < 0.01), "q_tie": False, "ref_argmax": 100 + i,
                           "q_argmax": 100 + i + int(flip[i])}
                    for name, value in row.items():
                        columns[name].append(value)
        included.append({"comparison": comparison, "size": size, "runtime": runtime, "ref_config": ref,
                         "q_config": quant, "n_episodes": episodes, "dropped": []})
    meta = {"schema": mech.SCHEMA_NAME, "llamacpp_route": "synthetic", "comparisons": included, "missing": []}
    table = pa.table(columns, schema=mech.ARROW)
    return table.replace_schema_metadata({mech.META_KEY: canonical(meta).encode("utf-8")})


def write_ledger(path: str | Path, seed: int = 0, calls: int = 40) -> Path:
    """A synthetic spend ledger in samebits.gemini's line format: two phases and some cache hits."""
    rng = np.random.default_rng([seed, 2])
    lines = []
    for i in range(calls):
        hit = i % 8 == 7
        lines.append(canonical({"ts": "2000-01-01T00:00:00Z", "phase": "pilot" if i < calls // 4 else "main",
                                "model": "synthetic", "tokens_in": 2500, "tokens_out": 30,
                                "cost_usd": 0.0 if hit else round(float(rng.uniform(0.0005, 0.002)), 8),
                                "cache_hit": hit, "cache_key": f"{i:016d}"}))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_positions(root: str | Path, table: pa.Table) -> Path:
    path = Path(root) / POSITIONS_RELPATH
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return path


def null_effects() -> Effects:
    """No quantization damage at all: every config succeeds with its reference's probability."""
    base = Effects()
    return replace(base, gguf_damage=0.0, format_gap=0.0, context_slope=0.0, default_recipe_extra=0.0,
                   fp32head_gain=0.0, other_damage={k: 0.0 for k in base.other_damage})


# ------------------------------------------------------------------ the real cells
def study_cells(repo: Path = REPO, spec_path: str = "configs/study.yaml") -> list[tuple[str, str, int, list[tuple[str, str]]]]:
    """(config_id, bench, seed, [(item_id, category)]) for every cell of the run spec."""
    spec = RunSpec.from_yaml(repo / spec_path)
    cells: dict[tuple[str, str, int], list[tuple[str, str]]] = {}
    for tier in spec.all_tiers():
        for config in tier.configs:
            model = split_config_id(config)[0]
            for bench in tier.benches_for(config):
                items, _ = load_items(repo / spec.items_path(tier, bench), model)
                id_key, category_key = ITEM_KEYS[bench]
                pairs = [(f"{it['domain']}/{it['task_id']}" if bench == "tau2" else str(it[id_key]),
                          str(it[category_key])) for it in items]
                for seed in tier.seeds_for(config):
                    if (config, bench, seed) in cells:
                        raise ValueError(f"cell planned twice: {config} {bench} s{seed}")
                    cells[(config, bench, seed)] = pairs
    return [(c, b, s, cells[(c, b, s)]) for c, b, s in sorted(cells)]


# ------------------------------------------------------------------ the planted truth
def _unit(*parts: str) -> float:
    """A fixed number in [0, 1) for these strings."""
    return int.from_bytes(hashlib.sha256("/".join(parts).encode()).digest()[:6], "big") / 2 ** 48


def damage(effects: Effects, config: str, bench: str, category: str) -> float:
    size, runtime, quant = parse_config_id(config)
    if is_reference(config):
        return 0.0
    scale = effects.size_scale[size]
    gguf = effects.gguf_damage * scale
    gap = effects.format_gap * scale
    if bench == "statecarry":
        gap += effects.context_slope * float(np.log2(BUCKET_TOKENS[category] / BUCKET_TOKENS["4k"]))
    if quant == MATCHED[runtime] and runtime == "gguf":
        return gguf
    if runtime == "mlx" and quant == MATCHED["mlx"]:
        return gguf + gap
    if runtime == "mlx" and quant == DEFAULT_RECIPE["mlx"]:
        return gguf + gap + effects.default_recipe_extra
    if runtime == "mlx" and quant == FP32HEAD:
        return max(0.0, gguf + gap + effects.default_recipe_extra - effects.fp32head_gain)
    if quant == CALIBRATED[runtime] and runtime == "gguf":
        return 0.8 * gguf
    if quant == CALIBRATED[runtime]:
        return 0.8 * gguf + (1 - effects.calibration_closes) * gap
    return effects.other_damage[f"{runtime}/{quant}"] * scale


def success_probability(effects: Effects, config: str, bench: str, category: str, item_id: str) -> float:
    size, runtime, _ = parse_config_id(config)
    key = f"{bench}/{category}"
    if key in effects.category_reference:
        ref = effects.category_reference[key]
    else:
        spread = effects.item_spread * (2 * _unit("item", bench, item_id) - 1)
        ref = effects.reference[bench] + effects.reference_size_shift[size] + spread
    if runtime == "mlx":
        ref += effects.mlx_reference_offset
    return float(np.clip(ref - damage(effects, config, bench, category), 0.0, 1.0))


# ------------------------------------------------------------------ episodes
def _episode(rng: np.random.Generator, bench: str, category: str, item_id: str, success: bool) -> dict[str, Any]:
    needs = category not in IRRELEVANCE
    called = (success or rng.random() < 0.75) if needs else not success
    multi = category.startswith("multi_turn")
    wrong: bool | None = None
    if not needs:
        wrong = called
    elif not (multi or category == "live_relevance"):
        wrong = bool(not success and called and rng.random() < 0.3)
    arg: bool | None = None
    if bench == "statecarry" or (bench == "bfcl" and needs and not multi and category != "live_relevance"):
        arg = success
    elif bench == "tau2" and _unit("write", item_id) < 0.8:
        arg = bool(success or rng.random() < 0.3)
    malformed = bool(rng.random() < (0.01 if success else 0.15))
    kinds = [str(rng.choice(["bad_json", "json_format", "type_error", "unclosed_function"]))] if malformed else []
    turns = int(rng.integers(8, 20)) if multi or bench == "tau2" else 1
    return {"success": success, "strict_success": success and not malformed, "needs_tool": needs,
            "called_tool": bool(called), "wrong_tool": wrong,
            "hallucinated_tool": bool(not success and rng.random() < 0.03), "arg_exact": arg,
            "malformed": malformed, "malformed_kinds": kinds, "n_turns": turns,
            "loop": bool(not success and turns > 1 and rng.random() < 0.1), "recovered": None}


def generate(effects: Effects | None = None, seed: int = 0, repo: Path = REPO, cells: list | None = None
             ) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], float]]:
    """(rows in the scoring schema, {(config, bench, item_id): planted success probability}). ``cells``: some of
    :func:`study_cells`' (default: all of them)."""
    effects = effects or Effects()
    rng = np.random.default_rng(seed)
    cost = np.random.default_rng([seed, 1])          # its own stream: a cost column never changes an outcome
    layout = Layout(repo)
    grid = load_grid(layout)
    shared: dict[tuple[str, str, int], float] = {}
    rows: list[dict[str, Any]] = []
    probabilities: dict[tuple[str, str, str], float] = {}
    for config, bench, run_seed, items in (study_cells(repo) if cells is None else cells):
        model, runtime, quant = split_config_id(config)
        manifest, _ = load_artifact_manifest(layout, config)
        run_id = f"20000101T000000-{config.replace('/', '_')}-s{run_seed}-{bench}"
        for seq, (item_id, category) in enumerate(items):
            p = success_probability(effects, config, bench, category, item_id)
            probabilities[(config, bench, item_id)] = p
            common = shared.setdefault((bench, item_id, run_seed), float(rng.random()))
            u = common if rng.random() < effects.common_random else float(rng.random())
            row = {"run_id": run_id, "config_id": config, "model": model, "size_b": size_from_model(model),
                   "runtime": runtime, "quant": quant, "tier": grid.get((runtime, quant)),
                   "bpw_all": (manifest or {}).get("bpw_all"), "bench": bench, "category": category,
                   "item_id": item_id, "seed": run_seed, **_episode(rng, bench, category, item_id, bool(u < p))}
            row.update(ctx_tokens_max=BUCKET_TOKENS.get(category, 3000),
                       prefill_tps=round(float(cost.uniform(700, 900)), 6),
                       decode_tps=round(float(cost.uniform(40, 60)), 6),
                       # like the real runs (Decision 18): the model's process in both runtimes, the proxy in GGUF
                       peak_mem_gb=round(float(cost.uniform(4, 6)), 3),
                       proxy_peak_mem_gb=round(float(cost.uniform(0.2, 0.4)), 3) if runtime == "gguf" else None,
                       sim_calls=5 if bench == "tau2" else None,
                       sim_cost_usd=round(float(cost.uniform(0.002, 0.012)), 6) if bench == "tau2" else None,
                       trace_first_seq=seq, trace_last_seq=seq)
            rows.append(row)
    rows.sort(key=lambda r: (r["run_id"], r["item_id"], r["seed"]))
    return rows, probabilities


def to_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=SCHEMA).replace_schema_metadata({b"samebits_score_version": b"synthetic"})


def synth_results(rows: list[dict[str, Any]], effects: Effects | None = None, seed: int = 0
                  ) -> dict[str, list[dict[str, Any]]]:
    """{run id: result lines} of the tau2 and StateCarry runs, as far as the analysis reads them (``runfiles``)."""
    effects = effects or Effects()
    rng = np.random.default_rng([seed, 3])           # its own stream: a result file never changes an outcome
    kinds, shares = list(effects.failure_mix), np.array(list(effects.failure_mix.values()))
    out: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(rows, key=lambda r: (r["run_id"], r["item_id"], r["seed"])):         # whatever order they came in
        if r["bench"] not in ("tau2", "statecarry"):
            continue
        line: dict[str, Any] = {"episode_id": f"{r['bench']}:{r['item_id']}:s{r['seed']}", "item_id": r["item_id"],
                                "category": r["category"], "seed": r["seed"], "success": r["success"]}
        if r["bench"] == "tau2":
            share = effects.step_limit_ref if is_reference(r["config_id"]) else effects.step_limit_quant
            hit = not r["success"] and bool(rng.random() < share)
            line["meta"] = {"termination_reason": "max_steps" if hit else "user_stop"}
        else:
            kind = ORDER_OF_SCENARIOS[int(_unit("scenario", r["item_id"]) * len(ORDER_OF_SCENARIOS))]
            scenario = SCENARIOS[kind]
            draw = 1.0 if r["success"] else float(rng.random())
            looked = draw < effects.looked_up_again
            silent = not looked and draw < effects.looked_up_again + effects.other_failure    # no call at all
            failures = {}
            if not r["success"] and not looked and not silent:
                n = int(rng.integers(1, 4))
                failures = {f.arg: str(rng.choice(kinds, p=shares)) for f in scenario.fields[:n]}
            called = [] if silent else [{"name": scenario.lookup if looked else scenario.action, "arguments": {}}]
            line["official"] = {"name_ok": not (looked or silent), "arg_failures": failures, "called": called}
            line["expected"] = {"raw": {"scenario": kind, "name": scenario.action}}
        out.setdefault(r["run_id"], []).append(line)
    return out


def write_results(root: str | Path, results: dict[str, list[dict[str, Any]]]) -> None:
    for run_id, lines in results.items():
        path = Path(root) / RESULTS_RELPATH.format(run_id=run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(canonical(line) + "\n" for line in lines), encoding="utf-8")


def write(out: str | Path, effects: Effects | None = None, seed: int = 0, repo: Path = REPO) -> Path:
    out = Path(out).resolve()
    real = [(repo / d).resolve() for d in (".", "pilot", "pilot-recheck", "pilot-recheck2", "dev-statecarry2")]
    if out in real:
        raise ValueError(f"refusing to write synthetic data over the study's own data folder ({out})")
    effects = effects or Effects()
    rows, probabilities = generate(effects, seed, repo)
    path = out / ITEMS_RELPATH
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(to_table(rows), path, compression="zstd")
    planted = MechanismEffects()
    write_positions(out, generate_positions(planted, seed))
    write_ledger(out / "api_ledger.jsonl", seed)
    write_results(out, synth_results(rows, effects, seed))
    truth = {"seed": seed, "effects": asdict(effects), "mechanism": asdict(planted),
             "p": [[c, b, i, p] for (c, b, i), p in sorted(probabilities.items())]}
    (out / "truth.json").write_text(json.dumps(truth, sort_keys=True) + "\n", encoding="utf-8")
    return path


def true_values(sampled: Analysis, probabilities: dict[tuple[str, str, str], float]) -> dict[str, float]:
    """The value each estimand would take with the planted probabilities instead of the sampled outcomes, over the
    same items and with the same Decision 11 exclusions as ``sampled``."""
    from .curves import bitwidth_records
    from .describe import damage_retention_records, score_records
    from .hypotheses import h0_runtime, h1_h2, h4, h5

    rows = [{**r, "success": probabilities[(r["config_id"], r["bench"], r["item_id"])]} for r in sampled.items.rows]
    exact = Analysis(Items(rows), n_boot=2, n_perm=1, scores=sampled.reference_scores, manifests=sampled.manifests)
    records = [*h1_h2(exact), *h4(exact), *h5(exact), *h0_runtime(exact), *score_records(exact),
               *damage_retention_records(exact), *bitwidth_records(exact)]
    return {r["id"]: r["estimate"] for r in records
            if r["estimate"] is not None and r["kind"] not in ("size_verdict", "headline", "strict_score")}


def true_descriptives(sampled: Analysis, probabilities: dict[tuple[str, str, str], float],
                      effects: Effects | None = None) -> dict[str, float]:
    """The expected value of the step-limit shares and failure-type counts of :func:`synth_results`, over all of
    ``sampled``'s items: neither takes a Decision 11 exclusion."""
    effects = effects or Effects()
    out: dict[str, float] = {}
    for config in sampled.items.configs():
        for bench in ("tau2", "statecarry"):
            paired = sampled.items.pair([(config, 0)], [bench])
            if paired.n == 0:
                continue
            failed = np.array([1 - probabilities[(config, bench, item)] for _, _, item in paired.keys])
            if bench == "tau2":
                share = effects.step_limit_ref if is_reference(config) else effects.step_limit_quant
                out[f"tau2_step_limit/{config}"] = float(failed.mean() * share)
                continue
            expected = float(failed.sum())
            out[f"statecarry_failures/{config}/looked_up_again"] = expected * effects.looked_up_again
            out[f"statecarry_failures/{config}/other_failure"] = expected * effects.other_failure
            wrong_args = expected * (1 - effects.looked_up_again - effects.other_failure)
            for kind, p in effects.failure_mix.items():            # 2 wrong arguments on average
                out[f"statecarry_failures/{config}/{kind}"] = wrong_args * 2 * p
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="samebits.analysis.synth", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="a scratch folder: it gets data/items.parquet and truth.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--null", action="store_true", help="plant no effect at all")
    args = ap.parse_args(argv)
    path = write(args.out, null_effects() if args.null else Effects(), args.seed)
    print(f"wrote {path}, {args.out / POSITIONS_RELPATH}, the runs' results, {args.out / 'api_ledger.jsonl'} and "
          f"{args.out / 'truth.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
