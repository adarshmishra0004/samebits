"""H3 (Decision 17): the behavioural failure composition."""
import pytest

from samebits.mechanism import aggregate, records
from samebits.analysis.claims import build_records
from samebits.analysis.context import Analysis
from samebits.analysis.h3 import CLASSES, composition_records, failure_class, h3
from samebits.analysis.load import Items
from samebits.analysis.stats import claim_rng
from samebits.analysis.synth import MechanismEffects, generate_positions, to_table, write_positions

CLEAN = {"malformed": False, "hallucinated_tool": False, "wrong_tool": False, "needs_tool": True,
         "called_tool": True, "arg_exact": True}


@pytest.mark.parametrize("flags, expected", [
    ({"malformed": True, "hallucinated_tool": True, "wrong_tool": True}, "malformed"),
    ({"hallucinated_tool": True, "wrong_tool": True, "called_tool": False}, "hallucinated_tool"),
    ({"wrong_tool": True, "arg_exact": False}, "wrong_tool"),
    ({"called_tool": False, "arg_exact": False}, "missing_call"),
    ({"needs_tool": False, "wrong_tool": True, "arg_exact": None}, "unneeded_call"),
    ({"arg_exact": False}, "wrong_args"),
    ({}, "non_decision"),
    ({"needs_tool": None, "wrong_tool": None, "arg_exact": None, "called_tool": False}, "non_decision"),
])
def test_the_first_flag_that_applies(flags, expected):
    assert failure_class({**CLEAN, **flags}) == expected


def test_the_composition_adds_up_to_the_broken_items(planted, planted_claims):
    _, claims = planted_claims
    config, ref = "qwen35-4b/mlx/4bit-gs32", "qwen35-4b/mlx/bf16"
    stem = f"H3/composition/{config}/bfcl"
    rows = {(r["config_id"], r["item_id"]): r for r in planted[0] if r["bench"] == "bfcl" and r["seed"] == 0}
    broken = [rows[config, i] for c, i in rows if c == ref if rows[c, i]["success"] and not rows[config, i]["success"]]
    total = claims[f"{stem}/broke"]
    assert total["estimate"] == len(broken) and total["n_items"] == 216           # no category is excluded here
    counts = {c: claims[f"{stem}/{c}/count"]["estimate"] for c in CLASSES}
    assert counts == {c: sum(failure_class(r) == c for r in broken) for c in CLASSES}
    assert sum(counts.values()) == len(broken)
    for c in CLASSES:
        share = claims[f"{stem}/{c}/share"]
        assert share["estimate"] == pytest.approx(counts[c] / len(broken))
        assert share["ci"][0] <= share["estimate"] <= share["ci"][1]
        assert share["verdict"].startswith("descriptive") and share["p"] is None
    parts = [claims[f"H3/composition/{config}/{b}/broke"]["estimate"] for b in ("bfcl", "tau2", "statecarry")]
    assert claims[f"H3/composition/{config}/all/broke"]["estimate"] == sum(parts)


def test_the_baseline_is_the_references_reruns(planted, planted_claims):
    _, claims = planted_claims
    ref = "qwen35-2b/gguf/BF16"
    s0, s1 = ({r["item_id"]: r for r in planted[0] if r["config_id"] == ref and r["bench"] == "tau2" and r["seed"] == s}
              for s in (0, 1))
    broken = [s1[i] for i in s1 if s0[i]["success"] and not s1[i]["success"]]
    total = claims[f"H3/composition_baseline/{ref}/tau2/broke"]
    assert (total["estimate"], total["n_items"], total["n_dropped"]) == (len(broken), 30, 0)
    baselines = {i.split("/")[2] for i in claims if i.startswith("H3/composition_baseline/")}
    assert baselines == {"qwen35-2b", "qwen35-4b"}                                  # the 9B has no rerun


def test_the_composition_counts_every_category_and_says_so(planted_claims):
    _, claims = planted_claims
    config = "qwen35-4b/mlx/4bit-gs32"
    mine, flips = claims[f"H3/composition/{config}/bfcl/broke"], claims[f"flips/{config}/bfcl/broke"]
    assert mine["n_items"] == 216 > flips["n_items"] and mine["estimate"] > flips["estimate"]
    notes = {r["verdict"] for i, r in claims.items() if i.startswith("H3/composition") and r["estimate"] is not None}
    assert len(notes) == 1 and "totals can differ from the flips" in notes.pop()
    assert claims[f"H3/composition/{config}/bfcl/unneeded_call/count"]["estimate"] > 0    # the no-tool categories


def test_a_reference_without_a_rerun_is_reported_as_not_run(planted):
    rows = [r for r in planted[0] if r["seed"] == 0]
    got = composition_records(Analysis(Items.from_table(to_table(rows)), n_boot=20, n_perm=20))
    baseline = [r for r in got if r["id"].startswith("H3/composition_baseline/")]
    assert baseline and all(r["verdict"] == "not run" and r["estimate"] is None for r in baseline)


# ------------------------------------------------------------------ (b) teacher forcing
PLANTED = MechanismEffects()


@pytest.fixture(scope="module")
def positions():
    return generate_positions(PLANTED, seed=0)


@pytest.fixture(scope="module")
def an():
    return Analysis(Items([]), n_boot=1000, n_perm=1000)


@pytest.fixture(scope="module")
def forced(an, positions, tmp_path_factory):
    root = tmp_path_factory.mktemp("forced")
    write_positions(root, positions)
    return root, {r["id"]: r for r in h3(an, root)}


def test_h3_calls_the_mechanism_statistics_with_the_claim_stream(an, forced):
    root, claims = forced
    columns, _ = records.read(root)
    for size, runtime in (("4B", "mlx"), ("9B", "gguf")):
        chosen = aggregate.select(columns, comparison="matched", size=size, runtime=runtime)
        direct = aggregate.excess(aggregate.episodes(chosen, "flip"), claim_rng(f"H3/matched/{size}/{runtime}"),
                                  n_boot=1000, n_perm=1000)
        got = claims[f"H3/matched/{size}/{runtime}"]
        assert (got["estimate"], got["ci"], got["p"]) == (direct["estimate"], direct["ci"], direct["p"])
        assert got["n_items"] == direct["n_episodes"] == (73 if size == "4B" else 58)      # the 9B replays BFCL only
        assert got["bench"] == ("bfcl+tau2" if size == "4B" else "bfcl")


def test_planted_excess_flips_are_recovered_and_judged(forced):
    _, claims = forced
    for size in ("2B", "4B", "9B"):
        for runtime in ("gguf", "mlx"):
            r = claims[f"H3/matched/{size}/{runtime}"]
            truth = PLANTED.matched[size][runtime]
            half = (r["ci"][1] - r["ci"][0]) / 2
            assert abs(r["estimate"] - truth) <= 2.5 * half, r["id"]
            floor = claims[f"H3/placebo/{size}/{runtime}"]["floor"]
            assert r["floor"] == floor
            ok = r["estimate"] > 0 and r["ci"][0] > 0 and r["estimate"] > floor
            assert r["verdict"] == ("supported" if ok else "not supported"), r["id"]
            assert r["p"] is not None and r["p_holm"] is None                      # descriptive, outside Holm
    assert claims["H3/2B"]["verdict"] == claims["H3/4B"]["verdict"] == "supported"
    assert claims["H3/9B"]["verdict"] == "not supported"
    assert claims["H3"]["verdict"] == "supported" and claims["H3"]["estimate"] == 2
    for runtime in ("gguf", "mlx"):
        two = [claims[f"H3/placebo/{s}/{runtime}"] for s in ("2B", "4B")]
        for r in two:
            assert r["floor"] == max(abs(r["ci"][0]), abs(r["ci"][1]))
        assert claims[f"H3/placebo/9B/{runtime}"]["floor"] == max(r["floor"] for r in two)


def test_the_secondary_h3_claims(forced):
    _, claims = forced
    d = claims["H3/mlx_minus_gguf/2B"]
    assert d["estimate"] == pytest.approx(claims["H3/matched/2B/mlx"]["estimate"] - claims["H3/matched/2B/gguf"]["estimate"])
    assert claims["H3/kl/4B/gguf"]["verdict"] == claims["H3/calibrated/flip/4B/mlx"]["verdict"] == "descriptive"
    assert "H3/calibrated/flip/9B/mlx" not in claims                                # no calibrated 9B pair
    for name in ("opener", "name", "value", "reply_start"):
        assert claims[f"H3/class_rate/flip/4B/mlx/{name}"]["estimate"] is not None
    bins = [r for i, r in claims.items() if i.startswith("H3/bin/flip/4B/mlx/") and i.endswith("/prose")]
    assert len(bins) >= 4 and sum(r["n_items"] for r in bins) == 73 * 24
    assert claims["H3/fractions/placebo/2B/gguf/ref_ties"]["n_items"] == 73 * 37      # positions per episode
    assert claims["H3/matched/4B/mlx/decision_mean"]["estimate"] - claims["H3/matched/4B/mlx/matched_prose_mean"]["estimate"] \
        == pytest.approx(claims["H3/matched/4B/mlx"]["estimate"])


def test_without_replays_h3_is_reported_as_not_run(an, tmp_path):
    for root in (None, tmp_path):
        claims = {r["id"]: r for r in h3(an, root)}
        assert claims["H3"]["verdict"] == claims["H3/4B"]["verdict"] == claims["H3/matched/4B/mlx"]["verdict"] == "not run"
        assert claims["H3/matched/4B/mlx"]["estimate"] is None and claims["H3/matched/4B/mlx"]["p"] is None
    assert {r["id"] for r in h3(an, None)} <= {r["id"] for r in build_records(an)}


def test_a_missing_placebo_leaves_its_cells_open(an, positions, tmp_path):
    import pyarrow.compute as pc

    lost = pc.and_(pc.equal(positions["comparison"], "placebo"), pc.equal(positions["size"], "4B"))
    write_positions(tmp_path, positions.filter(pc.invert(lost)))
    claims = {r["id"]: r for r in h3(an, tmp_path)}
    for size in ("4B", "9B"):                                  # the 9B borrows the 4B's floor and needs both
        assert claims[f"H3/matched/{size}/gguf"]["verdict"] == "not computable", size
        assert claims[f"H3/matched/{size}/gguf"]["estimate"] is not None
    assert claims["H3/4B"]["verdict"] == claims["H3/9B"]["verdict"] == "not computable"
    # a size that cannot be computed counts as not supported: one supported size is not two
    assert claims["H3/2B"]["verdict"] == "supported" and claims["H3"]["verdict"] == "not supported"


def test_two_supported_sizes_are_enough_without_the_third(an, positions, tmp_path):
    import pyarrow.compute as pc

    kept = pc.invert(pc.equal(positions["size"], "9B"))
    write_positions(tmp_path, positions.filter(kept))
    claims = {r["id"]: r for r in h3(an, tmp_path)}
    assert claims["H3/9B"]["verdict"] == "not run" and claims["H3"]["verdict"] == "supported"
