"""Gaussian-process models of per-case quantities: pressure drag, and the wall-Cp mode coefficients.

The flow model's integrated pressure drag is poor (fold 0: R^2 0.78) because
Cd_p is the small remainder of large cancelling surface forces. A GP on the
per-case condition vector [z, AoA, log10 Re] predicts it far better (fold 0:
R^2 0.983 on 160 validation airfoils), and ``wall_forces.project_drag`` then
moves the predicted wall Cp just enough to match it.

Exact GP regression (about 640 training airfoils, so no sparse approximation
is needed) with an ARD kernel plus white noise:

* ``kernel="rbf"``: squared exponential (the original drag GP);
* ``kernel="matern52"``: Matern 5/2, less strictly smooth.

``linear_mean=True`` first fits a least-squares linear mean in the inputs and
puts the GP on the residual, so far from the data predictions fall back to a
trend, not a constant. ``log_target=True`` models the log of a positive target,
so one very high value pulls its neighbours up less. Hyperparameters maximise the log marginal likelihood
(analytic gradient, L-BFGS) from several starting length scales. Only numpy
and scipy, both already dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.optimize import minimize

Kernel = Literal["rbf", "matern52"]
JITTER: float = 1e-8
INITIAL_LENGTH_SCALES: tuple[float, ...] = (3.0,)  # standardised input units; one start per value
INITIAL_NOISE: float = 0.1  # in standardised target units
MAX_ITERATIONS: int = 300
SQRT5: float = float(np.sqrt(5.0))


def _sq_dists(a: np.ndarray, b: np.ndarray, length: np.ndarray) -> np.ndarray:
    """(n, m, d) squared per-dimension distances, scaled by the length scales."""
    return ((a[:, None, :] - b[None, :, :]) / length) ** 2


def _kernel(sq: np.ndarray, amp2: float, kernel: Kernel) -> tuple[np.ndarray, np.ndarray]:
    """Kernel matrix from scaled squared distances, and dK/d(scaled sq distance of each dimension)."""
    r2 = sq.sum(-1)
    if kernel == "rbf":
        k = amp2 * np.exp(-0.5 * r2)
        return k, 0.5 * k  # d k / d log l_d = k * sq_d = (0.5 k) * 2 sq_d
    r = np.sqrt(np.maximum(r2, 0.0))
    e = np.exp(-SQRT5 * r)
    k = amp2 * (1.0 + SQRT5 * r + 5.0 / 3.0 * r2) * e
    # d k / d log l_d = amp2 * 5/3 * (1 + sqrt5 r) e * sq_d; written as (factor) * 2 sq_d like the RBF case
    return k, 0.5 * amp2 * 5.0 / 3.0 * (1.0 + SQRT5 * r) * e


def _negative_log_likelihood(theta: np.ndarray, x: np.ndarray, y: np.ndarray, kernel: Kernel = "rbf"
                             ) -> tuple[float, np.ndarray]:
    """NLL (constant dropped) and its gradient; theta = [log length (d), log amplitude, log noise]."""
    d = x.shape[1]
    length, amp2, noise2 = np.exp(theta[:d]), np.exp(2 * theta[d]), np.exp(2 * theta[d + 1])
    sq = _sq_dists(x, x, length)
    k_f, dk_factor = _kernel(sq, amp2, kernel)
    k = k_f + (noise2 + JITTER) * np.eye(len(x))
    try:
        chol = np.linalg.cholesky(k)
    except np.linalg.LinAlgError:
        return 1e10, np.zeros_like(theta)
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
    nll = 0.5 * y @ alpha + np.log(np.diag(chol)).sum()
    k_inv = np.linalg.solve(chol.T, np.linalg.solve(chol, np.eye(len(x))))
    w = k_inv - np.outer(alpha, alpha)  # dNLL/dK = 0.5 * w
    grad = np.empty_like(theta)
    grad[:d] = np.einsum("ij,ijk->k", w * dk_factor, sq)  # 0.5 * sum w * dK/dlog l
    grad[d] = np.sum(w * k_f)  # dK/dlog amp = 2 K_f
    grad[d + 1] = noise2 * np.trace(w)  # dK/dlog noise = 2 noise^2 I
    return float(nll), grad


@dataclass
class DragGP:
    """A fitted GP: standardisation, optional linear mean, hyperparameters and the conditioning data."""

    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float
    theta: np.ndarray  # [log length (d), log amplitude, log noise], standardised units
    x_train: np.ndarray  # standardised
    alpha: np.ndarray  # K^-1 (standardised residual)
    kernel: Kernel = "rbf"
    linear: np.ndarray = field(default_factory=lambda: np.zeros(0))  # [bias, slopes] on standardised x; empty = none
    chol: np.ndarray | None = None  # Cholesky of K, for the predictive variance
    log_target: bool = False  # fitted to log(y); ``predict`` still returns y

    @property
    def length_scales(self) -> np.ndarray:
        return np.exp(self.theta[:-2])

    @property
    def noise_std(self) -> float:
        """Fitted noise standard deviation in target units (of log(y) with ``log_target``)."""
        return float(np.exp(self.theta[-1]) * self.y_std)

    def _mean(self, xs: np.ndarray) -> np.ndarray:
        return self.linear[0] + xs @ self.linear[1:] if len(self.linear) else np.zeros(len(xs))

    def _cross(self, xs: np.ndarray) -> np.ndarray:
        return _kernel(_sq_dists(xs, self.x_train, self.length_scales), np.exp(2 * self.theta[-2]), self.kernel)[0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Posterior mean at ``x`` (n, d) raw inputs."""
        xs = (np.asarray(x, dtype=np.float64) - self.x_mean) / self.x_std
        y = self.y_mean + self.y_std * (self._mean(xs) + self._cross(xs) @ self.alpha)
        return np.exp(y) if self.log_target else y

    def predict_std(self, x: np.ndarray) -> np.ndarray:
        """Posterior standard deviation of the latent function at ``x`` (no noise), in the units of ``noise_std``."""
        if self.chol is None:
            raise ValueError("this GP was saved without its Cholesky factor")
        xs = (np.asarray(x, dtype=np.float64) - self.x_mean) / self.x_std
        v = np.linalg.solve(self.chol, self._cross(xs).T)
        var = np.exp(2 * self.theta[-2]) - (v**2).sum(0)
        return self.y_std * np.sqrt(np.maximum(var, 0.0))

    def save(self, path: Path) -> None:
        np.savez(path, x_mean=self.x_mean, x_std=self.x_std, y=np.array([self.y_mean, self.y_std]),
                 theta=self.theta, x_train=self.x_train, alpha=self.alpha, kernel=np.array(self.kernel),
                 linear=self.linear, log_target=np.array(self.log_target))

    @classmethod
    def load(cls, path: Path) -> DragGP:
        """Load a saved GP; files from before an option existed load with it off."""
        with np.load(path) as f:
            kernel: Kernel = str(f["kernel"]) if "kernel" in f.files else "rbf"  # type: ignore[assignment]
            linear = f["linear"] if "linear" in f.files else np.zeros(0)
            return cls(f["x_mean"], f["x_std"], float(f["y"][0]), float(f["y"][1]), f["theta"], f["x_train"],
                       f["alpha"], kernel, linear, log_target="log_target" in f.files and bool(f["log_target"]))


def fit_drag_gp(
    x: np.ndarray,
    y: np.ndarray,
    kernel: Kernel = "rbf",
    linear_mean: bool = False,
    initial_length_scales: tuple[float, ...] = INITIAL_LENGTH_SCALES,
    log_target: bool = False,
) -> DragGP:
    """Fit on raw inputs ``x`` (n, d) and targets ``y`` (n,): training cases only.

    Each value in ``initial_length_scales`` is one optimiser start; the fit
    with the lowest negative log likelihood is kept.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if log_target:
        if (y <= 0).any():
            raise ValueError("log_target needs positive targets")
        y = np.log(y)
    x_mean, x_std = x.mean(0), x.std(0) + 1e-9
    y_mean, y_std = float(y.mean()), float(y.std()) or 1.0
    xs, ys = (x - x_mean) / x_std, (y - y_mean) / y_std
    linear = np.zeros(0)
    if linear_mean:
        design = np.column_stack([np.ones(len(xs)), xs])
        linear = np.linalg.lstsq(design, ys, rcond=None)[0]
        ys = ys - design @ linear
    d = x.shape[1]
    best: tuple[float, np.ndarray] | None = None
    for ls in initial_length_scales:
        theta0 = np.concatenate([np.full(d, np.log(ls)), [0.0, np.log(INITIAL_NOISE)]])
        res = minimize(_negative_log_likelihood, theta0, args=(xs, ys, kernel), jac=True, method="L-BFGS-B",
                       options={"maxiter": MAX_ITERATIONS})
        if best is None or res.fun < best[0]:
            best = (float(res.fun), res.x)
    assert best is not None
    theta = best[1]
    k = _kernel(_sq_dists(xs, xs, np.exp(theta[:d])), np.exp(2 * theta[d]), kernel)[0]
    k += (np.exp(2 * theta[d + 1]) + JITTER) * np.eye(len(xs))
    chol = np.linalg.cholesky(k)
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, ys))
    return DragGP(x_mean, x_std, y_mean, y_std, theta, xs, alpha, kernel, linear, chol, log_target)
