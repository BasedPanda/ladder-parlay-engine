from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from src.pricing.props import price_over_probability_from_quantiles


@dataclass
class PropQuantiles:
    q10: float
    q50: float
    q90: float


@dataclass
class PlayerPropConfig:
    draws: int = 25000


class PlayerPropModel:
    def __init__(self, cfg: Optional[PlayerPropConfig] = None) -> None:
        self.cfg = cfg or PlayerPropConfig()
        # quantile heads for volume and efficiency
        def qreg(alpha: float) -> GradientBoostingRegressor:
            return GradientBoostingRegressor(loss="quantile", alpha=alpha, random_state=42)
        self.vol_q10 = qreg(0.10)
        self.vol_q50 = qreg(0.50)
        self.vol_q90 = qreg(0.90)
        self.eff_q10 = qreg(0.10)
        self.eff_q50 = qreg(0.50)
        self.eff_q90 = qreg(0.90)

    def fit(self, X: np.ndarray, y_volume: np.ndarray, y_efficiency: np.ndarray) -> "PlayerPropModel":
        for mdl, target in (
            (self.vol_q10, y_volume),
            (self.vol_q50, y_volume),
            (self.vol_q90, y_volume),
        ):
            mdl.fit(X, target)
        for mdl, target in (
            (self.eff_q10, y_efficiency),
            (self.eff_q50, y_efficiency),
            (self.eff_q90, y_efficiency),
        ):
            mdl.fit(X, target)
        return self

    def predict_quantiles(self, X: np.ndarray) -> Tuple[PropQuantiles, PropQuantiles]:
        v_q = PropQuantiles(
            q10=float(self.vol_q10.predict(X)[0]),
            q50=float(self.vol_q50.predict(X)[0]),
            q90=float(self.vol_q90.predict(X)[0]),
        )
        e_q = PropQuantiles(
            q10=float(self.eff_q10.predict(X)[0]),
            q50=float(self.eff_q50.predict(X)[0]),
            q90=float(self.eff_q90.predict(X)[0]),
        )
        return v_q, e_q

    def price_over_prob(self, X: np.ndarray, line: float) -> float:
        v_q, e_q = self.predict_quantiles(X)
        return price_over_probability_from_quantiles(
            v_q.q10, v_q.q50, v_q.q90, e_q.q10, e_q.q50, e_q.q90, line, draws=self.cfg.draws
        )
