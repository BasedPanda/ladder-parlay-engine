from dataclasses import dataclass
from itertools import combinations
from typing import Optional, List, Tuple, Dict, Any, Set


@dataclass
class Leg:
    id: str
    market: str
    game_id: str
    team_key: Optional[str]
    player_key: Optional[str]
    dec_odds: float
    p_model: float
    q_novig: float
    edge: float
    corr_keys: Tuple[str, str, bool, bool, bool] | None = None


def violates_rules(sel: List[Leg], cand: Leg, cfg: Dict[str, Any]) -> bool:
    same_game = sum(1 for lg in sel if lg.game_id == cand.game_id)
    if same_game >= cfg["parlay"]["max_legs_per_game"]:
        return True
    for lg in sel:
        pair = {lg.market, cand.market}
        for hb_a, hb_b in cfg["correlation"]["hard_blocks"]:
            if {hb_a, hb_b} == pair and lg.game_id == cand.game_id:
                return True
    return False


def parlay_stats(legs: List[Leg], rho_lookup: Dict[Tuple[str, str, bool, bool, bool], float], lambda_penalty: float) -> Tuple[float, float, float, float]:
    p = 1.0
    dec = 1.0
    for lg in legs:
        p *= lg.p_model
        dec *= lg.dec_odds
    rho_sum = 0.0
    for a, b in combinations(legs, 2):
        key = (
            a.market,
            b.market,
            a.game_id == b.game_id,
            (a.team_key is not None and a.team_key == b.team_key),
            (a.team_key is not None and b.team_key is not None and a.team_key != b.team_key and a.game_id == b.game_id),
        )
        rho_sum += rho_lookup.get(key, 0.0)
    p_adj = max(0.0, min(1.0, p * (1.0 - lambda_penalty * rho_sum)))
    ev = p_adj * (dec - 1.0) - (1.0 - p_adj)
    return p_adj, dec, ev, rho_sum


def build_parlay(cands: List[Leg], cfg: Dict[str, Any], rho_lookup: Dict[Tuple[str, str, bool, bool, bool], float]) -> Tuple[List[Leg], Tuple[float, float, float, float]]:
    min_dec = cfg["parlay"]["odds_decimal_min"]
    max_dec = cfg["parlay"]["odds_decimal_max"]
    legs_min = cfg["parlay"]["legs_min"]
    legs_max = cfg["parlay"]["legs_max"]
    lam = cfg["correlation"]["lambda_penalty"]

    pool = sorted(cands, key=lambda x: (x.edge, x.p_model), reverse=True)

    sel: List[Leg] = []
    dec_prod = 1.0
    for c in pool:
        if len(sel) >= legs_max:
            break
        if violates_rules(sel, c, cfg):
            continue
        if dec_prod * c.dec_odds <= max_dec:
            sel.append(c)
            dec_prod *= c.dec_odds

    improved = True
    while improved:
        improved = False
        p_adj, dec, ev, rho_sum = parlay_stats(sel, rho_lookup, lam)

        for i, out_leg in enumerate(list(sel)):
            for inn_leg in pool:
                if inn_leg in sel:
                    continue
                trial = sel[:i] + sel[i + 1 :] + [inn_leg]
                p_t, dec_t, ev_t, _ = parlay_stats(trial, rho_lookup, lam)
                if legs_min <= len(trial) <= legs_max and (min_dec <= dec_t <= max_dec) and ev_t > ev:
                    sel = trial
                    improved = True
                    break
            if improved:
                break

        if not improved:
            p_adj, dec, ev, rho_sum = parlay_stats(sel, rho_lookup, lam)
            if dec < min_dec and len(sel) < legs_max:
                for inn_leg in pool:
                    if inn_leg in sel:
                        continue
                    trial = sel + [inn_leg]
                    p_t, dec_t, ev_t, _ = parlay_stats(trial, rho_lookup, lam)
                    if dec_t <= max_dec and ev_t >= ev:
                        sel = trial
                        improved = True
                        break
            elif dec > max_dec and len(sel) > legs_min:
                worst_idx, worst_drop = None, 0.0
                for i, lg in enumerate(sel):
                    trial = sel[:i] + sel[i + 1 :]
                    _, dec_t, ev_t, _ = parlay_stats(trial, rho_lookup, lam)
                    drop = ev - ev_t
                    if dec_t >= min_dec and drop < worst_drop:
                        worst_drop = drop
                        worst_idx = i
                if worst_idx is not None:
                    sel.pop(worst_idx)
                    improved = True

    return sel, parlay_stats(sel, rho_lookup, lam)


def diversify_tickets(parlay_a_ids: set[str], pool: List[Leg], max_overlap: int = 2) -> List[Leg]:
    demoted: List[Leg] = []
    untouched: List[Leg] = []
    for lg in pool:
        if lg.id in parlay_a_ids:
            demoted.append(lg)
        else:
            untouched.append(lg)
    return untouched + demoted


def _overlap_count(legs: List[Leg], a_ids: Set[str]) -> int:
    return sum(1 for lg in legs if lg.id in a_ids)


def build_parlay_with_overlap(
    cands: List[Leg],
    cfg: Dict[str, Any],
    rho_lookup: Dict[Tuple[str, str, bool, bool, bool], float],
    a_ids: Set[str],
    max_overlap: int,
) -> Tuple[List[Leg], Tuple[float, float, float, float]]:
    min_dec = cfg["parlay"]["odds_decimal_min"]
    max_dec = cfg["parlay"]["odds_decimal_max"]
    legs_min = cfg["parlay"]["legs_min"]
    legs_max = cfg["parlay"]["legs_max"]
    lam = cfg["correlation"]["lambda_penalty"]

    pool = sorted(cands, key=lambda x: (x.edge, x.p_model), reverse=True)

    sel: List[Leg] = []
    dec_prod = 1.0
    overlap = 0
    for c in pool:
        if len(sel) >= legs_max:
            break
        if violates_rules(sel, c, cfg):
            continue
        if c.id in a_ids and overlap >= max_overlap:
            continue
        if dec_prod * c.dec_odds <= max_dec:
            sel.append(c)
            dec_prod *= c.dec_odds
            if c.id in a_ids:
                overlap += 1

    improved = True
    while improved:
        improved = False
        p_adj, dec, ev, rho_sum = parlay_stats(sel, rho_lookup, lam)

        for i, out_leg in enumerate(list(sel)):
            for inn_leg in pool:
                if inn_leg in sel:
                    continue
                trial = sel[:i] + sel[i + 1 :] + [inn_leg]
                if _overlap_count(trial, a_ids) > max_overlap:
                    continue
                p_t, dec_t, ev_t, _ = parlay_stats(trial, rho_lookup, lam)
                if legs_min <= len(trial) <= legs_max and (min_dec <= dec_t <= max_dec) and ev_t > ev:
                    sel = trial
                    improved = True
                    break
            if improved:
                break

        if not improved:
            p_adj, dec, ev, rho_sum = parlay_stats(sel, rho_lookup, lam)
            if dec < min_dec and len(sel) < legs_max:
                for inn_leg in pool:
                    if inn_leg in sel:
                        continue
                    trial = sel + [inn_leg]
                    if _overlap_count(trial, a_ids) > max_overlap:
                        continue
                    p_t, dec_t, ev_t, _ = parlay_stats(trial, rho_lookup, lam)
                    if dec_t <= max_dec and ev_t >= ev:
                        sel = trial
                        improved = True
                        break
            elif dec > max_dec and len(sel) > legs_min:
                worst_idx, worst_drop = None, 0.0
                for i, lg in enumerate(sel):
                    trial = sel[:i] + sel[i + 1 :]
                    if _overlap_count(trial, a_ids) > max_overlap:
                        continue
                    _, dec_t, ev_t, _ = parlay_stats(trial, rho_lookup, lam)
                    drop = ev - ev_t
                    if dec_t >= min_dec and drop < worst_drop:
                        worst_drop = drop
                        worst_idx = i
                if worst_idx is not None:
                    sel.pop(worst_idx)
                    improved = True

    return sel, parlay_stats(sel, rho_lookup, lam)
