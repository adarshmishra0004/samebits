"""The master's scope answers (Decision 16, "Scope"): where Decision 11 applies, tests that were not run, the
bit-width curves, the fp32-head contrast and the cost records."""
import math

import numpy as np
import pytest

from samebits.gemini import Budget, GuardedGemini
from samebits.ledger import sha256_file

from samebits.analysis import design
from samebits.analysis.claims import build_records
from samebits.analysis.context import Analysis
from samebits.analysis.cost import cost_records
from samebits.analysis.curves import bitwidth_records, bpw_grid, interpolation_weights
from samebits.analysis.hypotheses import h1_h2
from samebits.analysis.load import REPO, Items, LoadError, read_ledger, read_manifests
from samebits.analysis.stats import holm
from samebits.analysis.synth import Effects, generate, to_table, write_ledger


def _items(rows):
    return Items.from_table(to_table(rows))


# ------------------------------------------------------------------ Decision 11's reach
@pytest.fixture(scope="module")
def ceiling():
    """A study in which StateCarry's 4k bucket is at the ceiling."""
    effects = Effects()
    planted = {**effects.category_reference, "statecarry/4k": 0.999}
    rows, _ = generate(Effects(category_reference=planted), seed=0)
    an = Analysis(_items(rows), n_boot=50, n_perm=50)
    return an, {r["id"]: r for r in build_records(an)}


@pytest.mark.parametrize("claim, n_items", [
    ("H1/4B/statecarry", 120), ("H2/4B/statecarry", 120), ("floor/format/4B/statecarry", 60),
    ("H0-runtime/4B/statecarry", 120), ("retention/qwen35-4b/mlx/4bit-gs32/statecarry", 120),
    ("format_gap_pp/4B/statecarry", 120), ("score/qwen35-4b/mlx/4bit-gs32/statecarry", 120),
    ("H4/4B", 150),                                                    # the buckets are the variable under test
    ("decision/qwen35-4b/mlx/4bit-gs32/statecarry/malformed", 150),
    ("category_score/qwen35-4b/mlx/4bit-gs32/statecarry/4k", 30),
    ("glmm/statecarry/sigma_item", 120),                               # 150 - the 64k bucket the 9B never runs
])
def test_where_the_exclusions_apply(ceiling, claim, n_items):
    an, claims = ceiling
    assert all("4k" in an.excluded(size, "statecarry") for size in design.SIZES)
    assert claims[claim]["n_items"] == n_items


def test_h5_drops_a_category_excluded_at_any_size(planted):
    rows = [dict(r) for r in planted[0]]
    for r in rows:
        if r["model"] == "qwen35-9b" and r["quant"] in ("Q8_0", "8bit") and r["category"] == "live_simple":
            r["success"] = True                                        # a ceiling at the 9B only
    an = Analysis(_items(rows), n_boot=50, n_perm=50)
    assert "live_simple" in an.excluded("9B", "bfcl") and "live_simple" not in an.excluded("2B", "bfcl")
    before = Analysis(_items(planted[0]), n_boot=50, n_perm=50)
    from samebits.analysis.hypotheses import h5

    now, then = ({r["id"]: r for r in h5(a)}["H5"]["n_items"] for a in (an, before))
    assert now == then - 25


# ------------------------------------------------------------------ tests that were not run
def test_a_cut_tier_stays_in_the_holm_family_and_is_reported_as_not_run(planted):
    t2 = {"Q4_K_M-imat", "dwq-4bit-gs32", "IQ4_XS-imat", "mixed_4_6"}
    claims = {r["id"]: r for r in h1_h2(Analysis(_items([r for r in planted[0] if r["quant"] not in t2]),
                                                 n_boot=200, n_perm=2000))}
    h2 = [claims[f"H2/{s}/{b}"] for s in design.H2_SIZES for b in design.H2_BENCHES]
    assert all(r["verdict"] == "not run" and r["p"] is None and r["p_holm"] is None for r in h2)
    h1 = {i: r["p"] for i, r in claims.items() if r["kind"] == "format_effect" and r["hypothesis"] == "H1"}
    assert len(h1) == 8
    as_if_one = holm({**h1, **{r["id"]: 1.0 for r in h2}}, m=12)
    assert {i: claims[i]["p_holm"] for i in h1} == {i: as_if_one[i] for i in h1}
    assert claims["H1"]["verdict"] == "supported"


def test_a_size_that_was_not_run_is_reported_so_and_does_not_hold(planted):
    rows = [r for r in planted[0] if r["model"] != "qwen35-9b"]
    claims = {r["id"]: r for r in h1_h2(Analysis(_items(rows), n_boot=200, n_perm=2000))}
    assert claims["H1/9B"]["verdict"] == claims["H1/9B/statecarry"]["verdict"] == "not run"
    assert claims["H1"]["verdict"] == "supported" and claims["H1"]["estimate"] == 2
    only_2b = [r for r in rows if r["model"] == "qwen35-2b"]
    claims = {r["id"]: r for r in h1_h2(Analysis(_items(only_2b), n_boot=200, n_perm=2000))}
    assert claims["H1"]["verdict"] == "not supported"          # the sizes not run count as tests that failed


# ------------------------------------------------------------------ bit-width curves
def test_interpolation_is_linear_between_adjacent_points():
    x = [6.5, 3.5, 8.5, 4.25]
    y = np.array([0.04, 0.30, 0.01, 0.20])
    grid = [3.5, 3.75, 4.25, 5.0, 6.5, 7.0, 8.5]
    order = np.argsort(x)
    assert interpolation_weights(x, grid) @ y == pytest.approx(np.interp(grid, np.array(x)[order], y[order]))
    assert bpw_grid({"gguf": [4.334152, 5.8, 8.505295], "mlx": [3.5, 8.501718]}) == [4.5 + 0.25 * i for i in range(17)]
    assert bpw_grid({"gguf": [6.0, 7.0], "mlx": [3.0, 4.0]}) == []
    with pytest.raises(ValueError, match="same bpw"):
        interpolation_weights([4.0, 4.0], [4.0])


def test_the_curves_are_compared_at_common_bpw(planted, planted_claims):
    an, claims = planted_claims
    at = lambda i: float(i.split("bpw")[1].split("/")[0])
    ids = sorted((i for i in claims if i.startswith("H1-robustness/4B/statecarry/") and i.endswith("/difference")), key=at)
    grid = [at(i) for i in ids]
    # GGUF starts at Q4_K_M (5.19 bpw), both end at their 16-bit reference
    assert grid[0] == 5.25 and grid[-1] == 16.0 and np.allclose(np.diff(grid), 0.25)
    assert claims["H1-robustness/4B/statecarry/bpw16.00/difference"]["estimate"] == pytest.approx(0.0, abs=1e-4)
    rows = {(r["config_id"], r["item_id"]): r for r in planted[0] if r["bench"] == "statecarry" and r["seed"] == 0}
    items = [i for c, i in rows if c == "qwen35-4b/gguf/BF16"
             if rows[c, i]["category"] not in an.excluded("4B", "statecarry")]
    curves = {}
    for runtime, ref in (("gguf", "BF16"), ("mlx", "bf16")):
        points = []
        for quant in design.CURVE_POINTS[runtime]:
            config = f"qwen35-4b/{runtime}/{quant}"
            damage = np.mean([int(rows[f"qwen35-4b/{runtime}/{ref}", i]["success"]) - int(rows[config, i]["success"])
                              for i in items])
            points.append((rows[config, items[0]]["bpw_all"], damage))
        x, y = zip(*sorted(points))
        curves[runtime] = np.interp(grid, x, y)
    for k, i in enumerate(ids):
        record = claims[i]
        assert record["estimate"] == pytest.approx(curves["mlx"][k] - curves["gguf"][k])
        assert record["ci"][0] <= record["ci"][1] and record["verdict"] == "descriptive" and record["p"] is None
        assert claims[i.replace("difference", "mlx")]["estimate"] == pytest.approx(curves["mlx"][k])
        assert record["n_items"] == len(items)


def test_the_curve_points_and_a_missing_curve(planted, planted_claims):
    _, claims = planted_claims
    used = claims["H1-robustness/4B/bfcl/bpw6.00/difference"]["configs"]
    assert {"qwen35-4b/mlx/mixed_4_6", "qwen35-4b/gguf/Q4_K_M", "qwen35-4b/mlx/4bit-gs32", "qwen35-4b/gguf/BF16"} <= set(used)
    assert not any("imat" in c or "dwq" in c or "fp32head" in c for c in used) and len(used) == 14
    for quant in ("mxfp4", "mixed_4_6"):                                  # a point of T3, then one of T2, is missing
        cut = [r for r in planted[0] if r["quant"] != quant]
        got = bitwidth_records(Analysis(_items(cut), n_boot=50, n_perm=50))
        assert [(r["id"], r["verdict"]) for r in got] == [("H1-robustness/4B/bfcl", "not run"),
                                                          ("H1-robustness/4B/statecarry", "not run")]


def test_the_fp32_head_is_compared_with_the_same_weights_and_with_bf16(planted_claims):
    _, claims = planted_claims
    main = claims["contrast/fp32head_minus_4bit-gs64/4B/bfcl"]
    assert main["configs"] == ["qwen35-4b/mlx/4bit-gs64-fp32head", "qwen35-4b/mlx/4bit-gs64"]
    assert claims["retention/qwen35-4b/mlx/4bit-gs64-fp32head/bfcl"]["configs"][1] == "qwen35-4b/mlx/bf16"


# ------------------------------------------------------------------ cost
def test_disk_and_bits_per_weight_come_from_the_manifests(planted_claims):
    an, claims = planted_claims
    manifests, inputs = read_manifests(["qwen35-4b/gguf/Q4_K_M", "qwen35-4b/mlx/4bit-gs32"])
    for config, manifest in manifests.items():
        assert claims[f"bpw/{config}"]["estimate"] == manifest["bpw_all"]
        size = math.fsum(f["bytes"] for f in manifest["files"]) / 1e9
        assert claims[f"cost/disk_gb/{config}"]["estimate"] == pytest.approx(size)
    assert [i["path"] for i in inputs] == ["artifacts/qwen35-4b/gguf-Q4_K_M.manifest.json",
                                           "artifacts/qwen35-4b/mlx-4bit-gs32.manifest.json"]
    assert all(i["sha256"] == sha256_file(REPO / i["path"]) for i in inputs)
    gap = claims["bpw_gap/4B/matched"]["estimate"]
    assert gap == pytest.approx(manifests["qwen35-4b/gguf/Q4_K_M"]["bpw_all"]
                                - manifests["qwen35-4b/mlx/4bit-gs32"]["bpw_all"])


def test_a_manifest_that_changed_after_scoring_is_refused(planted):
    rows = [dict(r) for r in planted[0]]
    for r in rows:
        if r["config_id"] == "qwen35-4b/gguf/Q4_K_M":
            r["bpw_all"] += 0.5
    items = _items(rows)
    with pytest.raises(LoadError, match="manifest changed"):
        cost_records(Analysis(items, n_boot=10, n_perm=10, manifests=read_manifests(items.configs())[0]))


def test_memory_speed_and_spend(planted, planted_claims):
    _, claims = planted_claims
    rows = planted[0]
    mlx, gguf = "qwen35-4b/mlx/4bit-gs32", "qwen35-4b/gguf/Q4_K_M"
    mine = [r for r in rows if r["config_id"] == mlx and r["seed"] == 0]
    other = [r for r in rows if r["config_id"] == gguf and r["seed"] == 0]
    assert claims[f"cost/peak_mem_gb/{mlx}"]["estimate"] == max(r["peak_mem_gb"] for r in mine)
    assert claims[f"cost/peak_mem_gb/{gguf}"]["estimate"] == max(r["peak_mem_gb"] for r in other)
    overhead = claims[f"cost/proxy_peak_mem_gb/{gguf}"]                  # the Python process beside llama-server
    assert overhead["estimate"] == max(r["proxy_peak_mem_gb"] for r in other)
    assert overhead["kind"] == "python_overhead_gb_max" and overhead["n_items"] == len(other)
    assert f"cost/proxy_peak_mem_gb/{mlx}" not in claims                  # in MLX that process holds the model
    for group, members in (("bfcl", [r for r in mine if r["bench"] == "bfcl"]),
                           ("statecarry_32k", [r for r in mine if r["category"] == "32k"])):
        values = [r["decode_tps"] for r in members]
        got = [claims[f"cost/decode_tps/{mlx}/{group}/{q}"]["estimate"] for q in ("q25", "median", "q75")]
        assert got == pytest.approx(np.quantile(values, [0.25, 0.5, 0.75]))
    assert f"cost/prefill_tps/{mlx}/statecarry_4k/median" in claims
    assert f"cost/prefill_tps/{mlx}/statecarry_8k/median" not in claims
    tau = [r["sim_cost_usd"] for r in rows if r["bench"] == "tau2"]            # both seeds: all of it was paid
    assert claims["cost/gemini_usd/total"]["estimate"] == pytest.approx(math.fsum(tau))
    assert claims["cost/gemini_usd/per_tau2_episode"]["estimate"] == pytest.approx(np.mean(tau))
    assert claims["cost/gemini_usd/total"]["n_items"] == len(tau)
    assert all(r["p"] is None and r["ci"] is None for i, r in claims.items() if i.startswith("cost/"))


def test_the_ledger_total_covers_every_phase_and_is_hashed(planted_items, tmp_path):
    path = write_ledger(tmp_path / "runs" / "api_ledger.jsonl", seed=4)
    lines, entry = read_ledger(path, repo=tmp_path)
    assert entry == {"path": "runs/api_ledger.jsonl", "sha256": sha256_file(path)}
    assert {r["phase"] for r in lines} == {"pilot", "main"} and any(r["cache_hit"] for r in lines)
    got = {r["id"]: r for r in cost_records(Analysis(planted_items, n_boot=10, n_perm=10, ledger=lines))}
    total = got["cost/gemini_usd/ledger_total"]
    spend = GuardedGemini(Budget.from_dict({"model": "m-001", "ledger": str(path)}, root=tmp_path), mode="mock").spend_usd()
    assert total["estimate"] == pytest.approx(spend) and total["n_items"] == sum(not r["cache_hit"] for r in lines)
    assert got["cost/gemini_usd/total"]["estimate"] != total["estimate"]          # the scored runs are beside it


def test_without_a_ledger_the_total_is_not_recorded_and_a_torn_one_is_refused(planted_claims, tmp_path):
    _, claims = planted_claims
    assert claims["cost/gemini_usd/ledger_total"]["verdict"] == "not recorded"
    assert read_ledger(tmp_path / "none.jsonl") == (None, None)
    path = write_ledger(tmp_path / "api_ledger.jsonl")
    path.write_text(path.read_text() + '{"cost_usd": 0.1', encoding="utf-8")       # a line still being written
    with pytest.raises(LoadError, match="not a ledger line"):
        read_ledger(path)
