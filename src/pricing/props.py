import numpy as np
from typing import Tuple


def _sigma_from_quantiles(q10: float, q90: float, z10: float = -1.2816, z90: float = 1.2816) -> float:
    return max(1e-9, (q90 - q10) / (z90 - z10))


def _lognormal_params_from_quantiles(q10: float, q50: float, q90: float) -> tuple[float, float]:
    q10p = max(1e-6, q10)
    q50p = max(1e-6, q50)
    q90p = max(1e-6, q90)
    mu = float(np.log(q50p))
    sigma = _sigma_from_quantiles(np.log(q10p), np.log(q90p))
    return mu, sigma


def sample_lognormal_from_quantiles(q10: float, q50: float, q90: float, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    mu, sigma = _lognormal_params_from_quantiles(q10, q50, q90)
    return rng.lognormal(mean=mu, sigma=sigma, size=n)


essential_draws_default = 25000


def _neg_binom_from_mean_var(mean: float, var: float) -> Tuple[float, float]:
    # NegBin parameterization: r, p such that mean = r(1-p)/p, var = r(1-p)/p^2
    # Solve for p = mean/var, r = mean * p / (1-p)
    p = min(0.999, max(1e-6, mean / max(var, mean + 1e-6)))
    r = max(1e-6, mean * p / max(1e-6, 1.0 - p))
    return r, p


def sample_volume_negbin(mean: float, var: float, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    r, p = _neg_binom_from_mean_var(mean, var)
    return rng.negative_binomial(r, p, size=n)


def sample_gamma_from_mean_var(mean: float, var: float, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    shape = max(1e-6, (mean ** 2) / max(1e-6, var))
    scale = max(1e-6, var / max(1e-6, mean))
    return rng.gamma(shape, scale, size=n)


def gaussian_copula(u1: np.ndarray, u2: np.ndarray, rho: float, rng: np.random.Generator | None = None) -> Tuple[np.ndarray, np.ndarray]:
    from numpy.linalg import cholesky
    rng = rng or np.random.default_rng()
    z = rng.standard_normal(size=(len(u1), 2))
    L = cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    g = z @ L.T
    from math import erf, sqrt
    def norm_cdf(x):
        return 0.5 * (1.0 + erf(x / sqrt(2.0)))
    v1 = norm_cdf(g[:, 0])
    v2 = norm_cdf(g[:, 1])
    return v1, v2


def price_over_probability_from_quantiles(
    volume_q10: float,
    volume_q50: float,
    volume_q90: float,
    eff_q10: float,
    eff_q50: float,
    eff_q90: float,
    line: float,
    draws: int = essential_draws_default,
    seed: int | None = None,
) -> float:
    rng = np.random.default_rng(seed)
    v = sample_lognormal_from_quantiles(volume_q10, volume_q50, volume_q90, draws, rng)
    e = sample_lognormal_from_quantiles(eff_q10, eff_q50, eff_q90, draws, rng)
    y = v * e
    return float(np.mean(y >= line))


def price_over_probability_negbin_gamma(
    vol_mean: float,
    vol_var: float,
    eff_mean: float,
    eff_var: float,
    line: float,
    rho: float = 0.0,
    draws: int = essential_draws_default,
    seed: int | None = None,
) -> float:
    rng = np.random.default_rng(seed)
    if abs(rho) < 1e-6:
        v = sample_volume_negbin(vol_mean, vol_var, draws, rng)
        e = sample_gamma_from_mean_var(eff_mean, eff_var, draws, rng)
    else:
        u1 = rng.random(draws)
        u2 = rng.random(draws)
        c1, c2 = gaussian_copula(u1, u2, rho, rng)
        # inverse CDFs: approximate with quantile functions
        # For simplicity: map to samples by ranking
        v = np.sort(sample_volume_negbin(vol_mean, vol_var, draws, rng))[np.clip((c1 * (draws - 1)).astype(int), 0, draws - 1)]
        e = np.sort(sample_gamma_from_mean_var(eff_mean, eff_var, draws, rng))[np.clip((c2 * (draws - 1)).astype(int), 0, draws - 1)]
    y = v * e
    return float(np.mean(y >= line))


def price_over_probability_from_samples(volume_samples: np.ndarray, efficiency_samples: np.ndarray, line: float) -> float:
    n = min(len(volume_samples), len(efficiency_samples))
    if n == 0:
        return 0.0
    y = volume_samples[:n] * efficiency_samples[:n]
    return float(np.mean(y >= line))
