"""Random-intercept logistic regression by maximum likelihood (PREREGISTRATION Decision 16, mixed model).

    logit P(y_ij = 1) = x_ij' beta + u_j,    u_j ~ N(0, sigma^2)

Each group's integral over u_j is computed by **adaptive Gauss-Hermite quadrature**: the nodes are centred at the
mode of that group's integrand and scaled by its curvature. What is maximised is that quadrature likelihood itself,
by Newton's method in (beta, log sigma): its gradient is analytic, including how the nodes move with the parameters,
and its Hessian is the central difference of the gradient. (With a large item variance, the score of the exact
integral is not the derivative of a 20-node sum, and a search that mixes the two stalls.) Standard errors come from
the inverse observed information; intervals are Wald. numpy and scipy only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import norm

N_QUAD = 20
SIGMA_ZERO = 0.02          # an item SD that falls below this is on the boundary: refit without the random intercept
MAX_ABS_BETA = 20.0        # a log-odds coefficient this large means the maximum does not exist (separation)

OK = "ok"
BOUNDARY = "item variance at zero"
SEPARATION = "separation"
NO_CONVERGENCE = "no convergence"


@dataclass
class GLMMFit:
    status: str
    beta: np.ndarray | None = None
    sigma: float | None = None
    cov: np.ndarray | None = None          # covariance of (beta, log sigma); of beta alone on the boundary
    loglik: float | None = None
    n_iter: int = 0

    @property
    def usable(self) -> bool:
        return self.status in (OK, BOUNDARY)

    def contrast(self, c: np.ndarray, level: float = 0.95) -> tuple[float, tuple[float, float]]:
        """c' beta with its Wald interval."""
        assert self.beta is not None and self.cov is not None
        c = np.asarray(c, dtype=np.float64)
        k = c.size
        estimate = float(c @ self.beta)
        se = float(np.sqrt(c @ self.cov[:k, :k] @ c))
        z = float(norm.ppf(0.5 + level / 2))
        return estimate, (estimate - z * se, estimate + z * se)

    def sigma_ci(self, level: float = 0.95) -> tuple[float, float] | None:
        """Wald interval on log sigma, transformed back."""
        if self.status != OK or self.cov is None or self.sigma is None:
            return None
        se = float(np.sqrt(self.cov[-1, -1]))
        z = float(norm.ppf(0.5 + level / 2))
        return self.sigma * float(np.exp(-z * se)), self.sigma * float(np.exp(z * se))


class _Model:
    def __init__(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_quad: int):
        order = np.argsort(groups, kind="stable")
        self.X = np.asarray(X, dtype=np.float64)[order]
        self.y = np.asarray(y, dtype=np.float64)[order]
        _, self.g = np.unique(np.asarray(groups)[order], return_inverse=True)
        self.size = np.bincount(self.g)
        self.J = self.size.size
        self.starts = np.concatenate([[0], np.cumsum(self.size)[:-1]])
        self.nodes, self.weights = np.polynomial.hermite.hermgauss(n_quad)

    def modes(self, eta: np.ndarray, sigma2: float) -> tuple[np.ndarray, np.ndarray]:
        """Mode and curvature scale of every group's integrand (safeguarded Newton; its slope only decreases)."""
        lo, hi = -sigma2 * self.size - 1e-9, sigma2 * self.size + 1e-9
        u = np.zeros(self.J)
        for _ in range(200):
            p = expit(eta + u[self.g])
            grad = np.bincount(self.g, self.y - p, self.J) - u / sigma2
            curv = np.bincount(self.g, p * (1 - p), self.J) + 1 / sigma2
            lo = np.where(grad > 0, u, lo)
            hi = np.where(grad < 0, u, hi)
            step = grad / curv
            done = np.abs(step) < 1e-11
            if done.all():
                break
            new = u + step
            new = np.where((new <= lo) | (new >= hi), 0.5 * (lo + hi), new)
            u = np.where(done, u, new)
        p = expit(eta + u[self.g])
        curv = np.bincount(self.g, p * (1 - p), self.J) + 1 / sigma2
        return u, 1 / np.sqrt(curv)

    def _integrate(self, theta: np.ndarray):
        """The quadrature at theta = (beta, log sigma): everything the likelihood and its gradient need."""
        beta, lam = theta[:-1], float(theta[-1])
        sigma2 = float(np.exp(2 * lam))
        eta = self.X @ beta
        mode, scale = self.modes(eta, sigma2)
        u = mode[:, None] + np.sqrt(2.0) * scale[:, None] * self.nodes[None, :]          # (J, K)
        full = eta[:, None] + u[self.g]                                                  # (N, K)
        by_group = np.add.reduceat(self.y[:, None] * full - np.logaddexp(0.0, full), self.starts, axis=0)
        log_integrand = by_group - u ** 2 / (2 * sigma2) - lam - 0.5 * np.log(2 * np.pi)
        a = np.log(self.weights)[None, :] + self.nodes[None, :] ** 2 + log_integrand
        total = logsumexp(a, axis=1)
        loglik = float(np.sum(np.log(np.sqrt(2.0) * scale) + total))
        return loglik, eta, mode, scale, u, full, np.exp(a - total[:, None]), sigma2     # last array: node weights

    def loglik(self, theta: np.ndarray) -> float:
        return self._integrate(theta)[0]

    def gradient(self, theta: np.ndarray) -> np.ndarray:
        """The exact gradient of :meth:`loglik`: direct terms plus the motion of each group's mode and scale."""
        _, eta, mode, scale, u, full, post, sigma2 = self._integrate(theta)
        # the integrand's derivatives at the mode (implicit differentiation of h'(mode) = 0)
        p0 = expit(eta + mode[self.g])
        v = p0 * (1 - p0)
        t = v * (1 - 2 * p0)
        h2 = -np.bincount(self.g, v, self.J) - 1 / sigma2
        h3 = -np.bincount(self.g, t, self.J)
        d_h1 = np.column_stack([-np.add.reduceat(v[:, None] * self.X, self.starts, axis=0), 2 * mode / sigma2])
        d_h2 = np.column_stack([-np.add.reduceat(t[:, None] * self.X, self.starts, axis=0),
                                np.full(self.J, 2 / sigma2)])
        d_mode = -d_h1 / h2[:, None]                                                     # (J, P+1)
        d_scale = 0.5 * (scale ** 3)[:, None] * (d_h2 + h3[:, None] * d_mode)
        # the log integrand's derivatives at the nodes
        resid = self.y[:, None] - expit(full)                                            # (N, K)
        d_u = np.add.reduceat(resid, self.starts, axis=0) - u / sigma2                   # (J, K)
        along_mode = (post * d_u).sum(axis=1)
        along_scale = np.sqrt(2.0) * (post * d_u * self.nodes[None, :]).sum(axis=1)
        gradient = (d_scale / scale[:, None] + along_mode[:, None] * d_mode + along_scale[:, None] * d_scale).sum(axis=0)
        gradient[:-1] += self.X.T @ (post[self.g] * resid).sum(axis=1)
        gradient[-1] += float((post * (u ** 2 / sigma2 - 1)).sum())
        return gradient

    def evaluate(self, theta: np.ndarray, step: float = 1e-5) -> tuple[float, np.ndarray, np.ndarray]:
        """Log-likelihood at theta, its gradient and its Hessian."""
        columns = [(self.gradient(theta + e) - self.gradient(theta - e)) / (2 * step)
                   for e in step * np.eye(theta.size)]
        hessian = np.column_stack(columns)
        return self.loglik(theta), self.gradient(theta), 0.5 * (hessian + hessian.T)


def logistic(X: np.ndarray, y: np.ndarray, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray, bool]:
    """Plain logistic regression by Newton: (beta, information, converged)."""
    beta = np.zeros(X.shape[1])
    info = np.eye(X.shape[1])
    for _ in range(max_iter):
        p = expit(X @ beta)
        info = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(info + 1e-10 * np.eye(beta.size), X.T @ (y - p))
        step *= min(1.0, 5.0 / max(float(np.abs(step).max()), 1e-300))
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            return beta, info, True
        if np.abs(beta).max() > MAX_ABS_BETA:
            break
    return beta, info, False


def _ascent_step(gradient: np.ndarray, hessian: np.ndarray) -> np.ndarray:
    """Newton step, with a ridge added until the observed information is positive definite."""
    info = -hessian
    ridge = 0.0
    while True:
        try:
            chol = np.linalg.cholesky(info + ridge * np.eye(gradient.size))
            break
        except np.linalg.LinAlgError:
            ridge = max(2 * ridge, 1e-6 * max(1.0, float(np.abs(np.diag(info)).max())))
    step = np.linalg.solve(chol.T, np.linalg.solve(chol, gradient))
    return step * min(1.0, 3.0 / max(float(np.abs(step).max()), 1e-300))


def fit_random_intercept_logistic(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_quad: int = N_QUAD,
                                  max_iter: int = 100) -> GLMMFit:
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if X.shape[0] == 0 or np.linalg.matrix_rank(X) < X.shape[1]:
        return GLMMFit(NO_CONVERGENCE)
    start, _, plain_ok = logistic(X, y)
    if not plain_ok:
        return GLMMFit(SEPARATION)
    model = _Model(X, y, groups, n_quad)
    theta = np.append(start, 0.0)
    loglik, gradient, hessian = model.evaluate(theta)
    for iteration in range(1, max_iter + 1):
        step = _ascent_step(gradient, hessian)
        t = 1.0
        while t > 1e-8 and model.loglik(theta + t * step) < loglik - 1e-9:
            t /= 2
        theta = theta + t * step
        loglik, gradient, hessian = model.evaluate(theta)
        if theta[-1] < np.log(SIGMA_ZERO):
            beta, info, _ = logistic(X, y)
            p = expit(X @ beta)
            ll = float(np.sum(y * np.log(p) + (1 - y) * np.log1p(-p)))
            return GLMMFit(BOUNDARY, beta, 0.0, np.linalg.inv(info), ll, iteration)
        if np.abs(theta[:-1]).max() > MAX_ABS_BETA:
            return GLMMFit(SEPARATION, n_iter=iteration)
        if np.abs(t * step).max() < 1e-9 or np.abs(gradient).max() < 1e-8:
            try:
                np.linalg.cholesky(-hessian)
            except np.linalg.LinAlgError:
                return GLMMFit(NO_CONVERGENCE, n_iter=iteration)
            return GLMMFit(OK, theta[:-1].copy(), float(np.exp(theta[-1])), np.linalg.inv(-hessian), loglik, iteration)
    return GLMMFit(NO_CONVERGENCE, n_iter=max_iter)
