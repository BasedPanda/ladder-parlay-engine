from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

from src.data.odds_adapter import american_to_decimal, edge as edge_calc
from src.optimizer.parlay_optimizer import Leg


@dataclass
class RawLeg:
    id: str
    market: str
    game_id: str
    team_key: Optional[str]
    player_key: Optional[str]
    price_amer: int
    p_model: float
    q_novig: float


def _american_ok(amer: int, cfg: Dict[str, Any]) -> bool:
    return cfg["candidates"]["price_min_american"] <= amer <= cfg["candidates"]["price_max_american"]


def _leg_from_raw(r: RawLeg) -> Leg:
    return Leg(
        id=r.id,
        market=r.market,
        game_id=r.game_id,
        team_key=r.team_key,
        player_key=r.player_key,
        dec_odds=american_to_decimal(r.price_amer),
        p_model=r.p_model,
        q_novig=r.q_novig,
        edge=edge_calc(r.p_model, r.q_novig),
    )


def generate_candidates(raws: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[Leg]:
    out: List[Leg] = []
    min_edge = float(cfg["candidates"]["min_edge"])  # baseline
    per_game_cap = int(cfg["parlay"]["max_legs_per_game"]) * 3  # allow more in pool than final parlay
    per_game_counts: Dict[str, int] = {}

    for rd in raws:
        rl = RawLeg(
            id=str(rd["id"]),
            market=str(rd["market"]),
            game_id=str(rd.get("game_id", "")),
            team_key=(rd.get("team_key") if rd.get("team_key") else None),
            player_key=(rd.get("player_key") if rd.get("player_key") else None),
            price_amer=int(rd["price_amer"]),
            p_model=float(rd["p_model"]),
            q_novig=float(rd["q_novig"]),
        )
        if not _american_ok(rl.price_amer, cfg):
            continue
        lg = _leg_from_raw(rl)
        if lg.edge < min_edge:
            continue
        cnt = per_game_counts.get(lg.game_id, 0)
        if cnt >= per_game_cap:
            continue
        per_game_counts[lg.game_id] = cnt + 1
        out.append(lg)

    # Sort by edge then by model probability desc
    out.sort(key=lambda x: (x.edge, x.p_model), reverse=True)
    return out
