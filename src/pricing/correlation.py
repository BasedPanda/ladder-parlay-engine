from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Tuple, Iterable


Key = Tuple[str, str, bool, bool, bool]


@dataclass
class CorrelationMatrix:
    rho: Dict[Key, float]

    def get(self, key: Key) -> float:
        return self.rho.get(key, 0.0)


def rho_sum_for_legs(legs: Iterable, rho_lookup: CorrelationMatrix) -> float:
    total = 0.0
    legs_list = list(legs)
    for a, b in combinations(legs_list, 2):
        key = (
            a.market,
            b.market,
            a.game_id == b.game_id,
            (a.team_key is not None and a.team_key == b.team_key),
            (a.team_key is not None and b.team_key is not None and a.team_key != b.team_key and a.game_id == b.game_id),
        )
        total += rho_lookup.get(key)
    return total


def apply_penalty(p_joint: float, legs: Iterable, rho_lookup: CorrelationMatrix, lambda_penalty: float) -> tuple[float, float]:
    rho_sum = rho_sum_for_legs(legs, rho_lookup)
    p_adj = max(0.0, min(1.0, p_joint * (1.0 - lambda_penalty * rho_sum)))
    return p_adj, rho_sum
