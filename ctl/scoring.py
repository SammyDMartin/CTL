"""
GP scoring: closed-form LOO (R&W §5.4.2) and marginal log-likelihood.

The key win over the original thesis: LOO is analytic for GPs.
One Cholesky factorisation gives all N leave-one-out predictive densities.
No cross-validation folds, no heuristic p/N scaling, no approximation.
"""

from __future__ import annotations
import warnings
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process.kernels import ConstantKernel, WhiteKernel
from scipy.linalg import solve_triangular


def _fit_gp(X: np.ndarray, y: np.ndarray, kernel, n_restarts: int = 5
            ) -> GaussianProcessRegressor:
    # A signal variance and an observation-noise term are essential: without
    # them the true structure cannot explain noisy data and always loses.
    kernel = ConstantKernel(1.0) * kernel + WhiteKernel(0.1, (1e-6, 1e1))
    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=n_restarts,
        normalize_y=True,
        alpha=1e-6,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        gp.fit(X, y)
    return gp


def loo_score(X: np.ndarray, y: np.ndarray, kernel,
              n_restarts: int = 5) -> tuple[GaussianProcessRegressor, float]:
    """
    Fit GP and return (fitted_gp, analytic LOO log predictive density).

    LOO derivation (R&W §5.4.2):
      Let K_y = K(X,X) + noise·I,  alpha = K_y^{-1} y_norm
      [K_y^{-1}]_{ii} = ||L^{-1}[:,i]||²   (from Cholesky factor L)
      LOO mean_i  = y_i - alpha_i / [K_y^{-1}]_{ii}
      LOO var_i   = 1  / [K_y^{-1}]_{ii}
    """
    gp = _fit_gp(X, y, kernel, n_restarts)

    # sklearn stores L_ = cholesky(K + noise·I) in normalised y space
    L = gp.L_                          # (n, n) lower triangular
    alpha = gp.alpha_                  # (n,) = K_y^{-1} y_norm

    # Diagonal of K_y^{-1}: solve L·V = I, then diag = col-wise sum of squares
    n = L.shape[0]
    V = solve_triangular(L, np.eye(n), lower=True)   # (n, n)
    diag_inv = np.sum(V ** 2, axis=0)                # (n,)

    loo_var      = 1.0 / diag_inv                    # (n,) LOO predictive variances
    loo_residual = alpha / diag_inv                  # (n,) = (y_i - mu_loo_i) in norm'd space

    # LOO log predictive density (R&W eq 5.10 in normalised y space)
    loo_lpd = -0.5 * (np.log(2 * np.pi * loo_var)
                      + loo_residual ** 2 / loo_var).sum()

    return gp, float(loo_lpd)


def mll_score(X: np.ndarray, y: np.ndarray, kernel,
              n_restarts: int = 5) -> tuple[GaussianProcessRegressor, float]:
    """Fit GP and return (fitted_gp, training marginal log-likelihood)."""
    gp = _fit_gp(X, y, kernel, n_restarts)
    mll = float(gp.log_marginal_likelihood(gp.kernel_.theta))
    return gp, mll
