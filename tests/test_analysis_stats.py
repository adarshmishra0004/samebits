"""Resampling, the permutation test, Holm, claim streams, and calibration on null data (all kept small)."""
import numpy as np
import pytest
from scipy.stats import binomtest

from samebits.analysis.stats import bootstrap_means, claim_rng, excludes_zero, holm, percentile_ci, signflip_p


def test_holm_matches_a_worked_example():
    # sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> carried up to .06
    got = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert got == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})


def test_holm_keeps_the_family_size_and_caps_at_one():
    got = holm({"x": 0.001, "y": None, "z": 0.9}, m=12)
    assert got["x"] == pytest.approx(0.012) and got["y"] is None and got["z"] == 1.0
    with pytest.raises(ValueError):
        holm({"a": 0.1, "b": 0.2}, m=1)


def test_permutation_p_is_one_plus_the_count_over_n_plus_one():
    d = np.array([1, 1, 0, -1, 2, 0, 1, -2, 1, 1], dtype=float)
    n_perm = 999
    signs = 2 * claim_rng("p").integers(0, 2, size=(n_perm, d.size), dtype=np.int8) - 1
    count = sum(abs(float((s * d).sum())) >= abs(d.sum()) for s in signs)
    assert signflip_p(d, n_perm, claim_rng("p")) == (1 + count) / (n_perm + 1)
    assert signflip_p(np.zeros(7), 500, claim_rng("zero")) == 1.0                 # every |T*| >= |T| = 0
    smallest = signflip_p(np.ones(40), 10_000, claim_rng("ones"))                  # P(all signs equal) = 2^-39
    assert smallest == 1 / 10_001


def test_permutation_test_is_mcnemar_for_a_single_contrast():
    d = np.concatenate([np.ones(15), -np.ones(5), np.zeros(50)])                   # 15 broke, 5 fixed
    exact = binomtest(5, 20, 0.5).pvalue
    assert signflip_p(d, 20_000, claim_rng("mcnemar")) == pytest.approx(exact, abs=0.006)


def test_claim_streams_are_stable_and_independent():
    first = claim_rng("H1/4B/bfcl").integers(0, 1_000_000, size=4).tolist()
    claim_rng("another claim").integers(0, 10, size=1000)                          # using another stream changes nothing
    assert claim_rng("H1/4B/bfcl").integers(0, 1_000_000, size=4).tolist() == first
    assert claim_rng("H1/2B/bfcl").integers(0, 1_000_000, size=4).tolist() != first
    assert claim_rng("H1/4B/bfcl", study_seed=1).integers(0, 1_000_000, size=4).tolist() != first


def test_bootstrap_resamples_within_strata_and_keeps_rows_together():
    strata = np.repeat([0, 1, 2], [5, 11, 4])
    marker = strata * 10.0
    means = bootstrap_means(marker, strata, 200, claim_rng("strata"))
    assert np.allclose(means, marker.mean())                  # per-stratum counts are fixed in every resample
    x = np.random.default_rng(0).random(20)
    pair = bootstrap_means(np.vstack([x, 3 * x]), strata, 200, claim_rng("paired"))
    assert np.allclose(pair[:, 1], 3 * pair[:, 0])            # the same items are drawn for every row
    assert np.std(pair[:, 0]) > 0


def _null_format_effect(rng, n=150):
    """Format effect of four configs that all succeed with probability p, partly sharing random numbers."""
    p = rng.uniform(0.4, 0.9, size=n)
    common = rng.random(n)
    draws = [np.where(rng.random(n) < 0.6, common, rng.random(n)) < p for _ in range(4)]
    ref_m, q_m, ref_g, q_g = (d.astype(float) for d in draws)
    return (ref_m - q_m) - (ref_g - q_g)


def test_null_data_coverage_is_near_95_percent_and_rejection_near_5():
    rng = np.random.default_rng(1)
    strata = np.repeat([0, 1, 2], 50)
    reps, covered, rejected = 300, 0, 0
    for i in range(reps):
        d = _null_format_effect(rng)
        stream = claim_rng(f"null/{i}")
        ci = percentile_ci(bootstrap_means(d, strata, 500, stream))
        covered += not excludes_zero(ci)
        rejected += signflip_p(d, 499, stream) < 0.05
    assert 0.90 <= covered / reps <= 0.99                     # 300 replications: Monte Carlo SE about 1.3 points
    assert rejected / reps <= 0.095
