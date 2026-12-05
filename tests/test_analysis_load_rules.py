"""The contract check, selection and pairing, Decision 11, and the noise floors."""
import numpy as np
import pyarrow as pa
import pytest

from samebits.score import SCHEMA

from samebits.analysis.context import Analysis
from samebits.analysis.describe import damage_retention_records, score_records
from samebits.analysis.hypotheses import h1_h2
from samebits.analysis.load import COLUMNS, Items, LoadError
from samebits.analysis.rules import excluded_categories, reference_scores
from samebits.analysis.synth import to_table


def _items(rows):
    return Items.from_table(to_table(rows))


# ------------------------------------------------------------------ the contract
def test_contract_columns_are_what_scoring_writes():
    assert list(COLUMNS) == SCHEMA.names
    assert all(SCHEMA.field(name).type == typ for name, typ in COLUMNS.items())


@pytest.mark.parametrize("damage, message", [
    (lambda t: t.drop_columns(["arg_exact"]), "missing column 'arg_exact'"),
    (lambda t: t.append_column("extra", pa.array([1] * t.num_rows)), "'extra' is not in CONTRACTS"),
    (lambda t: t.set_column(t.schema.get_field_index("seed"), "seed", t["seed"].cast(pa.int32())), "has type int32"),
])
def test_a_table_off_contract_is_refused(planted, damage, message):
    with pytest.raises(LoadError, match=message):
        Items.from_table(damage(to_table(planted[0][:50])))


@pytest.mark.parametrize("change, message", [
    ({"success": None}, "'success' is null"),
    ({"seed": 7}, "unexpected run seed"),
    ({"config_id": "qwen35-4b/gguf/other"}, "config_id does not equal"),
])
def test_a_bad_row_is_refused(planted, change, message):
    rows = [dict(r) for r in planted[0][:20]]
    rows[3].update(change)
    with pytest.raises(LoadError, match=message):
        _items(rows)


def test_a_cell_run_twice_is_refused(planted):
    rows = [dict(r) for r in planted[0][:20]]
    with pytest.raises(LoadError, match="duplicate row"):
        _items(rows + [dict(rows[0], run_id="again")])


def test_select_by_tier_config_seed_and_bench(planted_items):
    rows = planted_items.select(config="qwen35-4b/gguf/BF16", seed=1, bench="tau2")
    assert len(rows) == 30 and {r["seed"] for r in rows} == {1}
    assert {r["tier"] for r in planted_items.select(tier="ref")} == {"ref"}
    assert len(planted_items.select(bench="statecarry", seed=0, config="qwen35-9b/mlx/8bit")) == 120


# ------------------------------------------------------------------ missing items
def test_missing_items_are_dropped_and_counted(planted):
    quant, ref = "qwen35-4b/gguf/Q4_K_M", "qwen35-4b/mlx/bf16"

    def kept_category(r):
        return r["bench"] == "bfcl" and r["category"] == "live_simple" and r["seed"] == 0

    pool = sorted(r["item_id"] for r in planted[0] if kept_category(r) and r["config_id"] == quant)
    gone = {(quant, i) for i in pool[:3]} | {(ref, i) for i in pool[2:4]}            # 4 distinct items
    rows = [r for r in planted[0] if not (kept_category(r) and (r["config_id"], r["item_id"]) in gone)]
    full = {r["id"]: r for r in h1_h2(Analysis(_items(planted[0]), n_boot=100, n_perm=100))}
    cut = {r["id"]: r for r in h1_h2(Analysis(_items(rows), n_boot=100, n_perm=100))}
    for cid in ("H1/4B/bfcl", "H2/4B/bfcl"):
        assert full[cid]["n_dropped"] == 0
        assert cut[cid]["n_dropped"] == 4 and cut[cid]["n_items"] == full[cid]["n_items"] - 4
    assert cut["H1/2B/bfcl"] == {**full["H1/2B/bfcl"], "p_holm": cut["H1/2B/bfcl"]["p_holm"],
                                 "verdict": cut["H1/2B/bfcl"]["verdict"]}              # another size is untouched
    an = Analysis(_items(rows), n_boot=50, n_perm=50)
    own = {r["id"]: r for r in [*score_records(an), *damage_retention_records(an)]}
    assert own[f"score/{quant}/bfcl"]["n_dropped"] == 0                                # one config: nothing to pair
    assert own[f"score/{quant}/bfcl"]["n_items"] == full["H1/4B/bfcl"]["n_items"] - 3
    gguf_damage = own[f"damage/{quant}/bfcl"]                       # it involves the quant (3 missing), not the MLX ref
    assert (gguf_damage["n_dropped"], gguf_damage["n_items"]) == (3, full["H1/4B/bfcl"]["n_items"] - 3)


def test_an_undefined_metric_value_counts_as_dropped_only_if_defined_elsewhere(planted):
    config, other = "qwen35-4b/gguf/Q4_K_M", "qwen35-4b/gguf/BF16"
    rows = [dict(r) for r in planted[0]]
    victim = next(r for r in rows if r["config_id"] == config and r["bench"] == "statecarry")
    victim["arg_exact"] = None
    items = _items(rows)
    specs = [(other, 0), (config, 0)]
    paired = items.pair(specs, ["statecarry"], value=lambda r: r["arg_exact"])
    assert (paired.n, paired.n_dropped) == (149, 1)
    multi = items.pair(specs, ["bfcl"], value=lambda r: r["arg_exact"], keep=lambda b, c: c.startswith("multi_turn"))
    assert (multi.n, multi.n_dropped) == (0, 0)                     # never defined there: not part of the comparison


def test_the_noise_floor_does_not_count_the_other_half_as_dropped(planted_claims):
    an, claims = planted_claims
    floor = claims["floor/format/4B/statecarry"]
    assert (floor["n_items"], floor["n_dropped"]) == (75, 0)
    assert claims["flips_baseline/qwen35-4b/gguf/BF16/tau2/broke"]["n_dropped"] == 0


# ------------------------------------------------------------------ Decision 11
def _reference_rows(planted, category, k_gguf, k_mlx, n):
    template = next(r for r in planted[0] if r["bench"] == "bfcl")
    rows = []
    for runtime, quant, k in (("gguf", "BF16", k_gguf), ("mlx", "bf16", k_mlx)):
        for i in range(n):
            rows.append({**template, "config_id": f"qwen35-4b/{runtime}/{quant}", "model": "qwen35-4b",
                         "runtime": runtime, "quant": quant, "category": category, "item_id": f"{category}_{i}",
                         "seed": 0, "success": i < k})
    return rows


@pytest.mark.parametrize("k_gguf, k_mlx, n, excluded", [
    (1, 1, 10, False),       # exactly 10% is kept
    (1, 0, 10, True),        # 5%
    (19, 19, 20, False),     # exactly 95% is kept
    (20, 19, 20, True),      # 97.5%
    (0, 10, 10, False),      # the two references are pooled
])
def test_floor_and_ceiling_thresholds(planted, k_gguf, k_mlx, n, excluded):
    scores = reference_scores(_items(_reference_rows(planted, "c", k_gguf, k_mlx, n)))
    assert scores[("4B", "bfcl", "c")].excluded is excluded


def test_planted_floor_and_ceiling_categories_are_excluded(planted_claims):
    an, claims = planted_claims
    for size in ("2B", "4B", "9B"):
        assert {"irrelevance", "multi_turn_long_context"} <= an.excluded(size, "bfcl")
    assert claims["ref_score/4B/bfcl/irrelevance"]["verdict"] == "excluded"
    assert claims["ref_score/4B/bfcl/live_simple"]["verdict"] == "kept"
    assert claims["H1/4B/bfcl"]["n_items"] == 216 - 25 - 15 and claims["H1/4B/bfcl"]["n_dropped"] == 0


def test_changing_only_quant_rows_never_changes_the_exclusions(planted, planted_items):
    rng = np.random.default_rng(3)
    def is_reference_row(r):
        """Main-run reference rows. (The 4B's Q8_0 and 8bit are T3 quants; the 9B's are its references.)"""
        if r["seed"] != 0:
            return False
        if r["model"] == "qwen35-9b":
            return r["quant"] in ("Q8_0", "8bit")
        return r["quant"] in ("BF16", "bf16")

    for mode in ("scramble", "all_fail", "all_pass", "delete"):
        rows = []
        for r in planted[0]:
            if is_reference_row(r):
                rows.append(r)
            elif mode != "delete":
                value = {"scramble": bool(rng.random() < 0.5), "all_fail": False, "all_pass": True}[mode]
                rows.append({**r, "success": value})
        assert reference_scores(_items(rows)) == reference_scores(planted_items), mode
    assert excluded_categories(reference_scores(planted_items), "4B", "bfcl")


# ------------------------------------------------------------------ noise floors
def test_floors_follow_decision_16(planted_claims):
    an, claims = planted_claims
    f = claims["floor/format/4B/bfcl"]
    assert f["floor"] == max(abs(f["ci"][0]), abs(f["ci"][1]))
    singles = [claims[f"floor/single/4B/bfcl/{r}"]["floor"] for r in ("gguf", "mlx")]
    assert claims["floor/single/4B/bfcl"]["floor"] == max(singles)
    for bench in ("bfcl", "statecarry"):
        for kind in ("format", "single"):
            both = [claims[f"floor/{kind}/{s}/{bench}"]["floor"] for s in ("2B", "4B")]
            assert claims[f"floor/{kind}/9B/{bench}"]["floor"] == max(both)
        assert claims[f"H1/9B/{bench}"]["floor"] == claims[f"floor/format/9B/{bench}"]["floor"]


def test_the_format_placebo_is_the_seed_contrast_of_the_references(planted, planted_claims):
    an, claims = planted_claims
    value = {(r["config_id"], r["item_id"], r["seed"]): float(r["success"]) for r in planted[0] if r["bench"] == "tau2"}
    mlx, gguf = "qwen35-2b/mlx/bf16", "qwen35-2b/gguf/BF16"
    half = sorted({i for c, i, s in value if c == mlx and s == 1})
    kept = [i for i in half if i.split("/")[0] not in an.excluded("2B", "tau2")]
    d = [(value[mlx, i, 0] - value[mlx, i, 1]) - (value[gguf, i, 0] - value[gguf, i, 1]) for i in kept]
    assert claims["floor/format/2B/tau2"]["estimate"] == pytest.approx(np.mean(d))


def test_without_the_4b_reruns_the_9b_has_no_floor(planted):
    rows = [r for r in planted[0] if not (r["seed"] == 1 and r["model"] == "qwen35-4b")]
    claims = {r["id"]: r for r in h1_h2(Analysis(_items(rows), n_boot=100, n_perm=100))}
    for cid in ("H1/4B/bfcl", "H1/9B/bfcl", "H2/4B/bfcl"):
        assert claims[cid]["verdict"] == "not computable", cid
    assert claims["H1/9B/bfcl"]["estimate"] is not None and claims["H1/9B/bfcl"]["floor"] is None
