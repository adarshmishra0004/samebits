"""The random-intercept logistic model: checked against simulated data and against direct numerical integration."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from samebits.analysis.glmm import BOUNDARY, OK, SEPARATION, _Model, fit_random_intercept_logistic, logistic
from samebits.analysis.mixed import design_matrix

BETA = np.array([1.0, -0.4, -0.9, 0.7])          # intercept, runtime, quant, interaction
SIGMA = 1.4


def _simulate(n_items=500, sigma=SIGMA, seed=2):
    rng = np.random.default_rng(seed)
    cells = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]], dtype=float)
    X = np.repeat(cells, n_items, axis=0)
    groups = np.tile(np.arange(n_items), len(cells))
    u = rng.normal(0, sigma, n_items) if sigma else np.zeros(n_items)
    y = (rng.random(len(X)) < expit(X @ BETA + u[groups])).astype(float)
    return X, y, groups


@pytest.fixture(scope="module")
def fitted():
    X, y, groups = _simulate()
    return X, y, groups, fit_random_intercept_logistic(X, y, groups)


def test_simulated_parameters_are_recovered(fitted):
    *_, fit = fitted
    assert fit.status == OK
    se = np.sqrt(np.diag(fit.cov))[:4]
    assert np.all(np.abs(fit.beta - BETA) < 3 * se) and np.all(se < 0.25)
    assert fit.sigma == pytest.approx(SIGMA, abs=0.25)
    lo, hi = fit.sigma_ci()
    assert lo < SIGMA < hi
    estimate, (low, high) = fit.contrast(np.array([0.0, 0, 0, 1]))
    assert low < BETA[3] < high and estimate == fit.beta[3]


def test_likelihood_matches_direct_integration():
    X, y, groups = _simulate(n_items=25)
    theta = np.append(BETA, np.log(SIGMA))
    exact = 0.0
    for j in range(25):
        eta, obs = X[groups == j] @ BETA, y[groups == j]

        def integrand(u):
            p = expit(eta + u)
            return np.prod(np.where(obs == 1, p, 1 - p)) * np.exp(-u * u / (2 * SIGMA ** 2)) / (SIGMA * np.sqrt(2 * np.pi))

        exact += np.log(quad(integrand, -12, 12, epsabs=1e-13, epsrel=1e-13)[0])
    assert _Model(X, y, groups, 20).loglik(theta) == pytest.approx(exact, abs=1e-6)


@pytest.mark.parametrize("sigma", [1.1, 6.0])
def test_the_gradient_is_that_of_the_quadrature_likelihood(sigma):
    X, y, groups = _simulate(n_items=60, sigma=sigma)
    model = _Model(X, y, groups, 20)
    theta = np.append(BETA + 0.2, np.log(sigma))
    gradient = model.gradient(theta)
    step = 1e-5
    for i in range(theta.size):
        e = np.eye(theta.size)[i] * step
        assert (model.loglik(theta + e) - model.loglik(theta - e)) / (2 * step) == pytest.approx(gradient[i], abs=1e-5)


@pytest.mark.parametrize("sigma", [5.0, 9.0])
def test_a_large_item_variance_still_converges(sigma):
    """Items that every config solves, or none does: the usual case for a benchmark."""
    X, y, groups = _simulate(n_items=216, sigma=sigma, seed=7)
    fit = fit_random_intercept_logistic(X, y, groups)
    assert fit.status == OK
    assert np.abs(_Model(X, y, groups, 20).gradient(np.append(fit.beta, np.log(fit.sigma)))).max() < 1e-6
    finer = fit_random_intercept_logistic(X, y, groups, n_quad=60)
    assert finer.status == OK and np.all(np.abs(finer.beta - fit.beta) < 0.1 * np.sqrt(np.diag(fit.cov))[:4])


def test_the_maximum_has_a_zero_score(fitted):
    X, y, groups, fit = fitted
    assert np.abs(_Model(X, y, groups, 20).gradient(np.append(fit.beta, np.log(fit.sigma)))).max() < 1e-6


def test_row_order_does_not_change_the_fit(fitted):
    X, y, groups, fit = fitted
    order = np.random.default_rng(1).permutation(len(y))
    again = fit_random_intercept_logistic(X[order], y[order], groups[order])
    assert again.beta == pytest.approx(fit.beta, abs=1e-8) and again.sigma == pytest.approx(fit.sigma, abs=1e-8)


def test_no_item_variance_falls_back_to_plain_logistic():
    rng = np.random.default_rng(4)
    X = np.column_stack([np.ones(800), np.repeat([0.0, 1.0], 400)])
    groups = np.tile(np.arange(400), 2)
    y = (rng.random(800) < 0.5).astype(float)
    y[400:] = 1 - y[:400]                                     # within an item the outcomes repel: no item effect
    fit = fit_random_intercept_logistic(X, y, groups)
    assert fit.status == BOUNDARY and fit.sigma == 0.0 and fit.sigma_ci() is None
    assert fit.beta == pytest.approx(logistic(X, y)[0])


def test_a_cell_that_always_succeeds_is_reported_as_separation():
    X, y, groups = _simulate(n_items=80)
    y[X[:, 3] == 1] = 1.0
    assert fit_random_intercept_logistic(X, y, groups).status == SEPARATION


def test_the_design_is_the_full_factorial():
    cells = [(r, lv, s) for s in ("2B", "4B", "9B") for r in ("gguf", "mlx") for lv in ("ref", "q4")]
    names, X = design_matrix(cells, ("2B", "4B", "9B"))
    assert len(names) == 12 and np.linalg.matrix_rank(X) == 12
    assert names[0] == "intercept" and "runtime[mlx]:level[q4]:size[9B]" in names
    assert len(design_matrix([c for c in cells if c[2] != "9B"], ("2B", "4B"))[0]) == 8


def test_mixed_model_claims_on_the_planted_study(planted_claims):
    _, claims = planted_claims
    for bench, terms in (("bfcl", 12), ("tau2", 8), ("statecarry", 12)):
        coefficients = [r for i, r in claims.items() if i.startswith(f"glmm/{bench}/coef/")]
        assert len(coefficients) == terms and all(r["verdict"] == "exploratory" for r in coefficients)
        assert claims[f"glmm/{bench}/sigma_item"]["estimate"] > 0
    assert claims["glmm/statecarry/sigma_item"]["n_items"] == 120          # the items all 12 configs have
    assert claims["glmm/statecarry/format_effect_logodds/4B"]["ci"][0] > 0
    assert claims["glmm/bfcl/damage_logodds/gguf/2B"]["estimate"] > 0
