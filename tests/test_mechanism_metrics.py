"""Per-position metrics and the margin-matched statistic, on numbers worked by hand."""
import importlib

import numpy as np
import pytest

from samebits.mechanism import aggregate as ag
from samebits.mechanism import metrics

L = np.log


def rng(seed=0):
    return np.random.default_rng(seed)


def test_flip_margin_and_kl_by_hand():
    got = metrics.compare([5, 7, 9], L([0.6, 0.3, 0.05]), [7, 5, 9], L([0.5, 0.4, 0.05]), k=2)
    assert got.flip and (got.ref_argmax, got.q_argmax) == (5, 7) and got.floored == 0
    assert got.margin == pytest.approx(L(2.0))
    # support {5, 7} plus rest 0.1 on both sides
    assert got.kl == pytest.approx(0.6 * L(0.6 / 0.4) + 0.3 * L(0.3 / 0.5))
    assert got.kl_renorm == pytest.approx(2 / 3 * L(1.5) + 1 / 3 * L(0.6))


def test_identical_lists_in_any_order_are_no_divergence():
    got = metrics.compare([1, 2, 3], L([0.7, 0.2, 0.1]), [3, 1, 2], L([0.1, 0.7, 0.2]))
    assert not got.flip and got.kl == pytest.approx(0, abs=1e-12) and got.kl_renorm == pytest.approx(0, abs=1e-12)


def test_mass_the_quant_moves_outside_the_support_counts():
    got = metrics.compare([1, 2, 3], L([0.90, 0.09, 0.01]), [3, 1, 2], L([0.80, 0.18, 0.018]), k=2)
    assert got.kl_renorm == pytest.approx(0, abs=1e-9)        # same shape on the support...
    assert got.kl > 1.0 and got.flip                          # ...but the quant left it


def test_a_support_token_missing_from_the_quant_list_gets_its_smallest_logprob():
    got = metrics.compare([5, 7, 9], L([0.6, 0.3, 0.05]), [5, 9], L([0.4, 0.05]), k=2)
    assert got.floored == 1
    assert got.kl == pytest.approx(0.6 * L(0.6 / 0.4) + 0.3 * L(0.3 / 0.05) + 0.1 * L(0.1 / 0.55))


def test_ties_go_to_the_lowest_id_and_padding_is_ignored():
    got = metrics.compare([9, 3, 4, -1], [L(0.4), L(0.4), L(0.2), -np.inf], [3, 9, 4], L([0.4, 0.4, 0.2]))
    assert got.ref_argmax == 3 == got.q_argmax and got.ref_tie and got.q_tie and got.margin == 0 and not got.flip


@pytest.mark.parametrize("ids,lps", [([1, 1], L([0.5, 0.4])), ([1, 2], [0.5, -1.0]), ([1], [-0.1]), ([1, 2], [np.nan, -1])])
def test_bad_lists_are_refused(ids, lps):
    with pytest.raises(ValueError):
        metrics.compare(ids, lps, [1, 2], L([0.5, 0.4]))


# ---------------------------------------------------------------------------- aggregation
def episode(eid, stratum, rows):
    classes, values, margins = zip(*rows)
    return ag.Episode(eid, stratum, np.array(classes), np.array(values, float), np.array(margins, float))


def test_the_excess_statistic_by_hand():
    a = episode("a", "s", [("opener", 1, 0.1), ("value", 0, 5.0), ("prose", 1, 0.1), ("prose", 0, 0.1),
                           ("prose", 0, 5.0), ("prose", 0, 5.0), ("scaffold", 1, 0.1), ("stop", 1, 0.1)])
    b = episode("b", "s", [("name", 1, 5.0), ("prose", 0, 5.0), ("prose", 0, 0.1)])
    got = ag.excess([a, b], rng(), edges=(1.0,), min_prose=1, n_boot=200, n_perm=199)
    # g(low) = 1/3, g(high) = 0; d_a = ((1 - 1/3) + 0) / 2 = 1/3; d_b = 1
    assert got["estimate"] == pytest.approx(2 / 3)
    assert got["decision_mean"] == pytest.approx(0.75) and got["matched_prose_mean"] == pytest.approx(1 / 12)
    assert (got["n_decision"], got["n_prose"], got["n_episodes"]) == (3, 6, 2)
    assert [(x["n_decision"], x["n_prose"]) for x in got["bins"]] == [(1, 3), (2, 3)]


def test_thin_prose_bins_merge_into_a_neighbour():
    rows = [("prose", 0, 0.1)] * 40 + [("prose", 0, 1.5)] * 3 + [("prose", 0, 9.0)] * 40
    kept = ag.merged_edges([episode("a", "s", rows)], (0.25, 1.0, 2.0, 4.0, 8.0), 30)
    counts = np.bincount(ag.margin_bin(np.array([r[2] for r in rows]), kept), minlength=len(kept) + 1)
    assert (counts >= 30).all() and 1 <= len(kept) <= 2
    assert ag.merged_edges([episode("a", "s", [("prose", 0, 0.1)])]) == ()


def planted(rate_decision, rate_prose, seed=0, n=40, confound=False):
    """``rate_*`` are flip probabilities at (low margin, high margin)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        rows = []
        for cls, count, rates, p_low in (("value", 20, rate_decision, 0.1 if confound else 0.5),
                                         ("prose", 60, rate_prose, 0.9 if confound else 0.5)):
            low = rng.random(count) < p_low
            flips = rng.random(count) < np.where(low, rates[0], rates[1])
            rows += [(cls, int(f), 0.1 if lw else 6.0) for f, lw in zip(flips, low)]
        out.append(episode(f"e{i:02d}", f"s{i % 3}", rows))
    return out


def test_a_planted_concentration_is_found_and_margin_control_matters():
    # decision tokens sit at high margins (90%), prose at low ones; at EQUAL margin decision tokens flip more
    eps = planted((0.40, 0.15), (0.30, 0.01), confound=True)     # expected D = .1*(.40-.30) + .9*(.15-.01) = .136
    got = ag.excess(eps, rng(), n_boot=2000, n_perm=999)
    assert got["decision_mean"] < got["prose_mean"]              # raw rates point the wrong way
    assert got["estimate"] > 0.08 and got["ci"][0] > 0 and got["p"] < 0.01


def test_no_difference_is_zero_with_p_one():
    eps = [episode(f"e{i}", "s", [("value", 0, 0.1)] * 3 + [("prose", 0, 0.1)] * 40) for i in range(5)]
    got = ag.excess(eps, rng(), n_boot=200, n_perm=199)
    assert got["estimate"] == 0 and got["ci"] == [0, 0] and got["p"] == 1


def test_a_d_of_exactly_zero_does_not_exclude_it():
    """In every margin bin the decision tokens flip at exactly the prose rate, so D is 0 in every resample. The shares
    are not exact in floating point: D came out as +6e-17 with a CI above 0, which is "supported" over a floor of 0."""
    bins = {1.5: (3, 7), 0.1: (3, 7), 0.5: (2, 3), 5.0: (1, 11)}                    # margin: flips of n decisions
    rows = []
    for margin, (flips, n) in bins.items():
        rows += [("value", int(k < flips), margin) for k in range(n)]
        rows += [("prose", int(k < 10 * flips), margin) for k in range(10 * n)]
    eps = [episode(f"e{i}", "s", rows) for i in range(6)]
    got = ag.excess(eps, rng(), n_boot=400, n_perm=99)
    assert got["estimate"] == 0 and got["ci"] == [0, 0] and got["p"] == 1
    assert ag.cell_verdict(got, 0.0) == ag.NOT_SUPPORTED and ag.floor_of(got) == 0
    other = [episode(e.episode_id, "s", [("value", 1, 0.1), ("value", 0, 0.1), ("value", 0, 0.1)]
                     + [("prose", int(k < 10), 0.1) for k in range(30)]) for e in eps]         # D = 0 another way
    between = ag.difference(eps, other, rng(), n_boot=200)
    assert between["estimate"] == 0 and between["ci"] == [0, 0]


def test_not_computable_without_decision_or_prose_positions():
    assert ag.excess([episode("a", "s", [("prose", 0, 0.1)] * 40)], rng(), n_boot=50, n_perm=9)["estimate"] is None
    assert ag.excess([episode("a", "s", [("value", 0, 0.1)] * 4)], rng(), n_boot=50, n_perm=9)["estimate"] is None
    assert ag.excess([], rng())["estimate"] is None


def test_the_callers_rng_is_the_only_randomness():
    eps = planted((0.3, 0.05), (0.2, 0.02))
    one, again, other = (ag.excess(eps, rng(s), n_boot=500, n_perm=99) for s in (1, 1, 2))
    assert one == again and one["ci"] != other["ci"] and one["estimate"] == other["estimate"]
    stats = importlib.import_module("samebits.analysis.stats")        # h3 passes the claim's own stream
    assert ag.excess(eps, stats.claim_rng("H3/x"), n_boot=200, n_perm=9) == \
        ag.excess(eps, stats.claim_rng("H3/x"), n_boot=200, n_perm=9)


def test_columns_become_episodes_and_fractions():
    columns = {"episode_id": np.array(["b", "a", "b"]), "bench": np.array(["bfcl"] * 3),
               "category": np.array(["x", "y", "x"]), "token_class": np.array(["value", "prose", "prose"]),
               "flip": np.array([True, False, False]), "kl": np.array([0.5, 0.0, 0.1]),
               "margin": np.array([0.1, 2.0, 3.0]), "ref_tie": np.array([True, False, False]),
               "q_tie": np.array([False] * 3), "n_support": np.array([64, 64, 64]), "n_floored": np.array([0, 3, 0]),
               "size": np.array(["4B", "4B", "2B"])}
    eps = ag.episodes(columns)
    assert [(e.episode_id, e.stratum, e.classes.tolist(), e.values.tolist()) for e in eps] == \
        [("a", "bfcl/y", ["prose"], [0.0]), ("b", "bfcl/x", ["value", "prose"], [1.0, 0.0])]
    assert ag.episodes(columns, "kl")[1].values.tolist() == [0.5, 0.1]
    assert ag.episodes(ag.select(columns, size="4B"))[1].classes.tolist() == ["value"]
    assert ag.fractions(columns) == {"positions": 3, "ref_ties": pytest.approx(1 / 3), "q_ties": 0.0,
                                     "floored_support": pytest.approx(3 / 192)}
    assert ag.episodes(ag.select(columns, size="9B")) == []


def test_difference_between_runtimes_is_paired():
    a = planted((0.40, 0.20), (0.05, 0.05))
    same = ag.difference(a, a, rng(), n_boot=300)
    assert same["estimate"] == 0 and same["ci"] == [0, 0] and same["a"] == same["b"]
    b = planted((0.10, 0.05), (0.05, 0.05), seed=5)
    got = ag.difference(a, b, rng(), n_boot=1000)
    assert got["estimate"] == pytest.approx(got["a"] - got["b"]) and got["ci"][0] > 0 and got["n_episodes_total"] == 40
    assert ag.difference(a, [], rng())["estimate"] is None


def test_class_rates():
    eps = [episode("a", "s", [("value", 1, 1), ("value", 0, 1), ("prose", 0, 1)]),
           episode("b", "s", [("value", 1, 1), ("reply_start", 1, 1)])]
    got = ag.class_rates(eps, rng(), n_boot=200)
    assert got["value"]["mean"] == pytest.approx(0.75) and got["value"]["n_positions"] == 3
    assert got["reply_start"] == {"mean": 1.0, "ci": [1.0, 1.0], "n_episodes": 1, "n_positions": 1}
    assert got["opener"]["mean"] is None


def test_floors_and_verdict_rules():
    claim = {"estimate": 0.04, "ci": [0.02, 0.06], "p": 0.9}              # p is descriptive: no verdict reads it
    floor = ag.floor_of({"ci": [-0.01, 0.015]})
    assert floor == 0.015 and ag.cell_verdict(claim, floor) == ag.SUPPORTED
    assert ag.cell_verdict(claim, 0.05) == ag.NOT_SUPPORTED
    assert ag.cell_verdict({"estimate": 0.04, "ci": [-0.01, 0.08], "p": 0.0001}, 0.0) == ag.NOT_SUPPORTED
    assert ag.cell_verdict({"estimate": -0.04, "ci": [-0.06, -0.02]}, 0.0) == ag.NOT_SUPPORTED
    assert ag.cell_verdict(claim, None) == ag.NOT_COMPUTABLE
    floors = {("2B", "gguf"): 0.01, ("4B", "gguf"): 0.03, ("2B", "mlx"): 0.02, ("4B", "mlx"): None}
    assert ag.floor_for("4B", "gguf", floors) == 0.03 and ag.floor_for("9B", "gguf", floors) == 0.03
    assert ag.floor_for("9B", "mlx", floors) is None                      # the 9B needs both borrowed floors
    yes, no, nc = ag.SUPPORTED, ag.NOT_SUPPORTED, ag.NOT_COMPUTABLE
    assert ag.size_verdict({"gguf": yes, "mlx": yes}) == yes and ag.size_verdict({"gguf": yes, "mlx": no}) == no
    assert ag.size_verdict({"gguf": yes, "mlx": nc}) == nc
    assert ag.overall_verdict({"2": yes, "4": yes, "9": no}) == yes
    assert ag.overall_verdict({"2": yes, "4": no, "9": no}) == no
    assert ag.overall_verdict({"2": yes, "4": nc, "9": no}) == nc
