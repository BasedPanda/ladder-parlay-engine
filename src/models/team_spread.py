from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from src.pricing.alt_spreads import quantiles_to_sigma


@dataclass
class TeamSpreadConfig:
    quantiles: Tuple[float, float, float] = (0.2, 0.5, 0.8)


class TeamSpreadModel:
    def __init__(self, cfg: Optional[TeamSpreadConfig] = None) -> None:
        self.cfg = cfg or TeamSpreadConfig()
        # mean margin model
        self.mu_model = GradientBoostingRegressor(random_state=42)
        # quantile models for variance estimation
        q20, q50, q80 = self.cfg.quantiles
        self.q_models = {
            q20: GradientBoostingRegressor(loss="quantile", alpha=q20, random_state=42),
            q50: GradientBoostingRegressor(loss="quantile", alpha=q50, random_state=42),
            q80: GradientBoostingRegressor(loss="quantile", alpha=q80, random_state=42),
        }

    def fit(self, X: np.ndarray, y_margin: np.ndarray) -> "TeamSpreadModel":
        self.mu_model.fit(X, y_margin)
        for q, model in self.q_models.items():
            model.fit(X, y_margin)
        return self

    def predict_mu(self, X: np.ndarray) -> np.ndarray:
        return self.mu_model.predict(X)

    def predict_sigma(self, X: np.ndarray) -> np.ndarray:
        q20, q50, q80 = self.cfg.quantiles
        p20 = self.q_models[q20].predict(X)
        p50 = self.q_models[q50].predict(X)
        p80 = self.q_models[q80].predict(X)
        sig = np.array([quantiles_to_sigma(a, b, c) for a, b, c in zip(p20, p50, p80)])
        sig[sig <= 1e-6] = 1e-6
        return sig

    def predict_mu_sigma(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.predict_mu(X), self.predict_sigma(X)
