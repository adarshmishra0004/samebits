"""Planted effects are recovered, and every verdict follows Decision 16."""
import numpy as np
import pytest
import yaml

from samebits.runner import RunSpec

from samebits.analysis import design
from samebits.analysis.context import Analysis
from samebits.analysis.hypotheses import h1_h2, h4
from samebits.analysis.load import Items
from samebits.analysis.stats import holm
from samebits.analysis.synth import REPO, Effects, generate, null_effects, to_table, true_values


def _cell(rows, config, bench, seed=0):
    return {r["item_id"]: r for r in rows if r["config_id"] == config and r["bench"] == bench and r["seed"] == seed}


def test_design_constants_agree_with_the_study_spec():
    spec = RunSpec.from_yaml(REPO / "configs" / "study.yaml")
    tiers = {t.name: t for t in spec.all_tiers()}
    for size in design.SIZES:
        for pair in (design.MATCHED, design.DEFAULT_RECIPE):
            for config in design.pair_configs(size, pair):
                assert config in tiers["T1"].configs
                assert tuple(tiers["T1"].benches_for(config)) == design.SIZE_BENCHES[size]
    assert set(tiers["NF"].configs) == {design.reference_id(s, r) for s in design.NF_SIZES for r in design.RUNTIMES}
    for size in design.H2_SIZES:
        for pair in (design.CALIBRATED, design.SECOND_PAIR):
            assert set(design.pair_configs(size, pair)[1::2]) <= set(tiers["T2"].configs)
    assert tiers["T4"].configs == [design.config_id("4B", "mlx", design.FP32HEAD)]
    # the bit-width curves: every uncalibrated 4B config of tiers T1-T3, references included
    registered = {c for t in ("T1", "T2", "T3") for c in tiers[t].configs
                  if c.startswith("qwen35-4b/") and "imat" not in c and "dwq" not in c}
    assert registered == {design.config_id("4B", r, q) for r in design.RUNTIMES for q in design.CURVE_POINTS[r]}
    assert all(design.reference_id("4B", r).split("/")[2] in design.CURVE_POINTS[r] for r in design.RUNTIMES)
    for tier in ("T1", "T2", "T3"):
        assert set(design.CURVE_BENCHES) <= set(tiers[tier].benches)
    buckets = yaml.safe_load((REPO / "configs" / "benchmarks.yaml").read_text())["statecarry"]["buckets"]
    assert buckets == design.BUCKET_TOKENS


def test_synthetic_study_has_the_real_cells(planted_items):
    count = lambda config, bench, seed=0: len(planted_items.cell(config, bench, seed))
    assert count("qwen35-4b/gguf/BF16", "bfcl") == 216 and count("qwen35-4b/gguf/BF16", "bfcl", 1) == 112
    assert count("qwen35-2b/mlx/4bit-gs32", "tau2") == 60 and count("qwen35-9b/gguf/Q4_K_M", "tau2") == 0
    assert count("qwen35-9b/gguf/Q4_K_M", "statecarry") == 120 and count("qwen35-4b/mlx/dwq-4bit-gs32", "tau2") == 0


def test_h1_is_exactly_the_mean_format_effect_over_the_kept_items(planted, planted_claims):
    an, claims = planted_claims
    rows = planted[0]
    ref_m, q_m, ref_g, q_g = (_cell(rows, c, "bfcl") for c in design.pair_configs("4B", design.MATCHED))
    kept = [i for i, r in ref_m.items() if r["category"] not in an.excluded("4B", "bfcl")]
    d = [(int(ref_m[i]["success"]) - int(q_m[i]["success"])) - (int(ref_g[i]["success"]) - int(q_g[i]["success"]))
         for i in kept]
    assert claims["H1/4B/bfcl"]["estimate"] == pytest.approx(np.mean(d), abs=1e-12)
    assert claims["H1/4B/bfcl"]["n_items"] == len(kept)
    gap = claims["format_gap_pp/4B/bfcl"]
    assert gap["estimate"] == pytest.approx(100 * np.mean(d))
    assert gap["ci"] == pytest.approx([100 * v for v in claims["H1/4B/bfcl"]["ci"]])


def test_planted_effects_are_recovered(planted, planted_claims):
    an, claims = planted_claims
    truth = true_values(an, planted[1])
    checked = [i for i in truth if i.split("/")[0] in ("H1", "H2", "H4", "H5", "retention", "damage")]
    assert len(checked) > 60
    inside = 0
    for cid in checked:
        lo, hi = claims[cid]["ci"]
        inside += lo - 1e-9 <= truth[cid] <= hi + 1e-9
        half = (hi - lo) / 2
        assert abs(claims[cid]["estimate"] - truth[cid]) <= 2.5 * half + 1e-9, cid
    assert inside / len(checked) >= 0.85


def test_planted_verdicts(planted_claims):
    _, claims = planted_claims
    assert claims["H1"]["verdict"] == "supported"
    assert claims["H1/2B"]["verdict"] == claims["H1/4B"]["verdict"] == "holds"
    assert claims["H1/4B/statecarry"]["verdict"] == "supported"
    assert claims["H2/4B/statecarry"]["verdict"] == "supported"                    # DWQ closes 90% of the planted gap
    assert claims["H5"]["verdict"] == "supported"
    assert claims["H0-runtime/4B/statecarry"]["verdict"] == "holds"


def test_h4_finds_a_planted_context_slope():
    effects = Effects(format_gap=0.02, context_slope=0.11)
    rows, probabilities = generate(effects, seed=3)
    an = Analysis(Items.from_table(to_table(rows)), n_boot=1000, n_perm=10)
    claims = {r["id"]: r for r in h4(an)}
    truth = true_values(an, probabilities)
    for size in design.SIZES:
        r = claims[f"H4/{size}"]
        ref_m, q_m, ref_g, q_g = (_cell(rows, c, "statecarry") for c in design.pair_configs(size, design.MATCHED))
        ids = sorted(ref_m)
        assert r["n_items"] == len(ids) == (120 if size == "9B" else 150)
        x = np.log2([design.BUCKET_TOKENS[ref_m[i]["category"]] for i in ids])
        d = [(int(ref_m[i]["success"]) - int(q_m[i]["success"])) - (int(ref_g[i]["success"]) - int(q_g[i]["success"]))
             for i in ids]
        assert r["estimate"] == pytest.approx(np.polyfit(x, d, 1)[0], abs=1e-12)           # the plain OLS slope
        assert truth[f"H4/{size}"] == pytest.approx(0.11, abs=0.005)
        assert r["ci"][0] <= 0.11 <= r["ci"][1], size


def test_h4_supports_a_planted_context_slope_in_most_draws():
    """One draw can miss a real slope, so "supported" is judged as a rate: over seeds 0-19, at least half per size."""
    effects = Effects(format_gap=0.02, context_slope=0.11)
    supported = dict.fromkeys(design.SIZES, 0)
    for seed in range(20):
        an = Analysis(Items.from_table(to_table(generate(effects, seed=seed)[0])), n_boot=1000, n_perm=10)
        claims = {r["id"]: r for r in h4(an)}
        for size in design.SIZES:
            supported[size] += claims[f"H4/{size}"]["verdict"] == "supported"
    assert all(count >= 10 for count in supported.values()), supported


def test_the_verdict_conditions_are_the_registered_ones(planted_claims):
    _, claims = planted_claims
    for r in claims.values():
        if r["kind"] == "format_effect" and r["hypothesis"] == "H1":
            ok = r["estimate"] > 0 and r["ci"][0] > 0 and r["estimate"] > r["floor"] and r["p_holm"] < 0.05
            assert r["verdict"] == ("supported" if ok else "not supported"), r["id"]
        if r["kind"] == "interaction":
            parent = claims[r["id"].replace("H2/", "H1/")]["verdict"]
            margin = claims[r["id"] + "/margin"]["ci"][1]
            if parent != "supported":
                assert r["verdict"] == "not applicable"
            else:
                ok = (r["ci"][0] > 0 or r["ci"][1] < 0) and r["p_holm"] < 0.05 and margin < 0
                assert r["verdict"] == ("supported" if ok else "not supported"), r["id"]
        if r["kind"] == "runtime_difference_mlx_minus_gguf":
            ok = -r["floor"] <= r["ci"][0] and r["ci"][1] <= r["floor"]
            assert r["verdict"] == ("holds" if ok else "does not hold"), r["id"]


def test_the_holm_family_is_the_twelve_core_tests(planted_claims):
    _, claims = planted_claims
    family = {i: r for i, r in claims.items() if r["p_holm"] is not None}
    expected = {f"H1/{s}/{b}" for s in design.SIZES for b in design.SIZE_BENCHES[s]}
    expected |= {f"H2/{s}/{b}" for s in design.H2_SIZES for b in design.H2_BENCHES}
    assert set(family) == expected and len(family) == 12
    assert {i: r["p"] for i, r in claims.items() if r["p"] is not None}.keys() == family.keys()
    adjusted = holm({i: r["p"] for i, r in family.items()}, m=12)
    assert all(family[i]["p_holm"] == adjusted[i] for i in family)


def test_h2_companions_come_from_the_same_items(planted_claims):
    _, claims = planted_claims
    main, plain, cal = (claims[f"H2/2B/bfcl{x}"] for x in ("", "/e_plain", "/e_cal"))
    assert main["estimate"] == pytest.approx(plain["estimate"] - cal["estimate"])
    assert plain["estimate"] == pytest.approx(claims["H1/2B/bfcl"]["estimate"])        # nothing is missing here
    assert claims["H2/2B/bfcl/margin"]["estimate"] == pytest.approx(abs(cal["estimate"]) - 0.5 * plain["estimate"])
    assert len(main["configs"]) == 6


def test_without_an_effect_h1_is_not_supported_and_h2_is_not_applicable():
    rows, _ = generate(null_effects(), seed=5)
    claims = {r["id"]: r for r in h1_h2(Analysis(Items.from_table(to_table(rows)), n_boot=500, n_perm=2000))}
    assert claims["H1"]["verdict"] == "not supported"
    assert all(claims[f"H1/{s}/{b}"]["verdict"] == "not supported" for s in design.SIZES for b in design.SIZE_BENCHES[s])
    assert {claims[f"H2/{s}/{b}"]["verdict"] for s in design.H2_SIZES for b in design.H2_BENCHES} == {"not applicable"}


def test_retention_flips_and_pass2_are_what_they_say(planted, planted_claims):
    an, claims = planted_claims
    rows = planted[0]
    ref, q = "qwen35-4b/mlx/bf16", "qwen35-4b/mlx/4bit-gs32"
    a, b = _cell(rows, ref, "statecarry"), _cell(rows, q, "statecarry")
    kept = [i for i, r in a.items() if r["category"] not in an.excluded("4B", "statecarry")]
    retention = sum(b[i]["success"] for i in kept) / sum(a[i]["success"] for i in kept)
    assert claims[f"retention/{q}/statecarry"]["estimate"] == pytest.approx(retention)
    broke = sum(a[i]["success"] and not b[i]["success"] for i in kept)
    fixed = sum(b[i]["success"] and not a[i]["success"] for i in kept)
    got = [claims[f"flips/{q}/statecarry/{k}"]["estimate"] for k in ("broke", "fixed", "net")]
    assert got == [broke, fixed, broke - fixed]
    assert claims[f"damage/{q}/statecarry"]["estimate"] == pytest.approx((broke - fixed) / len(kept))
    s0, s1 = _cell(rows, ref, "tau2"), _cell(rows, ref, "tau2", seed=1)
    half = [i for i, r in s1.items() if r["category"] not in an.excluded("4B", "tau2")]
    assert claims[f"pass2/{ref}"]["estimate"] == pytest.approx(np.mean([s0[i]["success"] and s1[i]["success"] for i in half]))
    assert claims[f"pass1/{ref}"]["ci"] == claims[f"score/{ref}/tau2"]["ci"]
    assert f"flips_baseline/{ref}/bfcl/net" in claims and not any(i.startswith("flips_baseline/qwen35-9b") for i in claims)


def test_everything_but_the_matched_pair_is_labelled_exploratory(planted_claims):
    _, claims = planted_claims
    for config, label in (("qwen35-4b/mlx/4bit-gs32", None), ("qwen35-4b/gguf/Q4_K_M", None),
                          ("qwen35-4b/mlx/4bit-gs64", "exploratory"), ("qwen35-4b/gguf/Q6_K", "exploratory")):
        assert claims[f"damage/{config}/bfcl"]["verdict"] == claims[f"retention/{config}/bfcl"]["verdict"] == label
    for prefix in ("contrast/", "category_", "decision/", "decision_drop/"):
        group = [r for i, r in claims.items() if i.startswith(prefix)]
        assert group and {r["verdict"] for r in group} <= {"exploratory"}, prefix
        assert all(r["p"] is None and r["p_holm"] is None for r in group)


def test_decision_table(planted_claims):
    _, claims = planted_claims
    q, ref = "qwen35-4b/mlx/4bit-gs32", "qwen35-4b/mlx/bf16"
    assert claims[f"decision/{q}/bfcl/abstention"]["n_items"] == 50          # the two irrelevance categories
    assert f"decision/{q}/statecarry/abstention" not in claims               # undefined: no item without a tool
    for metric, higher_is_better in (("recall", True), ("malformed", False), ("wrong_tool", False)):
        good = [claims[f"decision/{c}/bfcl/{metric}"]["estimate"] for c in (ref, q)]
        if not higher_is_better:
            good = [1 - g for g in good]
        assert claims[f"decision_drop/{q}/bfcl/{metric}"]["estimate"] == pytest.approx(1 - good[1] / good[0]), metric
    assert claims[f"decision/{q}/bfcl/turns"]["estimate"] > 1
    dropped = {i.rsplit("/", 1)[1] for i in claims if i.startswith("decision_drop/")}
    assert dropped == {"recall", "abstention", "wrong_tool", "arg_exact", "malformed"}   # Decision 16's list
    assert f"decision/{q}/bfcl/hallucinated_tool" in claims                              # the rate itself stays
