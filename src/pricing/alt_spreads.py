from math import erf, sqrt
from typing import Tuple


def _phi(z: float) -> float:
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def price_alt_cover_prob(mean_margin: float, sigma: float, alt_spread: float) -> float:
    if sigma <= 1e-6:
        return float(mean_margin > alt_spread)
    z = (alt_spread - mean_margin) / sigma
    return 1.0 - _phi(z)


def quantiles_to_sigma(q20: float, q50: float, q80: float) -> float:
    return max(1e-6, (q80 - q20) / 1.6832)


def mixture_price_alt_cover_prob(mean_margin: float, sigma: float, skew: float, alt_spread: float) -> float:
    """Simple mixture of two shifted normals to emulate skew.
    weight w tilts towards right tail when skew>0.
    """
    if sigma <= 1e-6:
        return float(mean_margin > alt_spread)
    w = max(0.0, min(1.0, 0.5 + 0.25 * skew))
    mu1 = mean_margin + skew * 0.5
    mu2 = mean_margin - skew * 0.5
    z1 = (alt_spread - mu1) / sigma
    z2 = (alt_spread - mu2) / sigma
    p1 = 1.0 - _phi(z1)
    p2 = 1.0 - _phi(z2)
    return w * p1 + (1.0 - w) * p2
