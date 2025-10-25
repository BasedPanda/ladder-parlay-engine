import os
import json
from typing import List, Dict, Any

from src.utils.config import load_thresholds
from src.data.odds_adapter import (
    MarketQuote,
    consensus_novig,
    american_to_implied_probability,
    no_vig_two_way,
    edge as edge_calc,
)
from src.pricing.alt_spreads import quantiles_to_sigma, price_alt_cover_prob
from src.pricing.props import price_over_probability_from_quantiles
from src.optimizer.parlay_optimizer import Leg, build_parlay, diversify_tickets
from src.data.store import Store


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_consensus() -> Dict[str, Any]:
    cfg = {
        "allowlist": ["DraftKings", "FanDuel", "Caesars"],
        "weights": {"DraftKings": 1.0, "FanDuel": 1.0, "Caesars": 0.5},
    }
    quotes = [
        MarketQuote(book="DraftKings", side_a_amer=-200, side_b_amer=+170, ts="t1"),
        MarketQuote(book="FanDuel", side_a_amer=-210, side_b_amer=+175, ts="t1"),
        MarketQuote(book="Caesars", side_a_amer=-190, side_b_amer=+160, ts="t1"),
    ]
    qa_nv, qb_nv = consensus_novig(quotes, cfg)
    return {
        "qa_nv": qa_nv,
        "qb_nv": qb_nv,
        "sum_to_one": abs((qa_nv + qb_nv) - 1.0) < 1e-6,
        "ranges_ok": (0.5 < qa_nv < 0.7) and (0.3 < qb_nv < 0.5),
    }


def test_no_vig_sum() -> bool:
    qa, qb = american_to_implied_probability(-120), american_to_implied_probability(+100)
    qa_nv, qb_nv = no_vig_two_way(qa, qb)
    return abs((qa_nv + qb_nv) - 1.0) < 1e-9


def test_alt_spread_sigma_and_price() -> Dict[str, Any]:
    q20, q50, q80 = -3.0, 0.0, 3.0
    sigma = quantiles_to_sigma(q20, q50, q80)
    p_cover = price_alt_cover_prob(mean_margin=1.5, sigma=sigma, alt_spread=-2.5)
    return {"sigma": sigma, "p_cover": p_cover, "sigma_positive": sigma > 0}


def test_props_monotonicity() -> Dict[str, Any]:
    p_low = price_over_probability_from_quantiles(
        20, 25, 30, 0.5, 0.6, 0.7, line=200, draws=20000, seed=123
    )
    p_high_vol = price_over_probability_from_quantiles(
        25, 30, 35, 0.5, 0.6, 0.7, line=200, draws=20000, seed=123
    )
    p_high_eff = price_over_probability_from_quantiles(
        20, 25, 30, 0.6, 0.7, 0.8, line=200, draws=20000, seed=123
    )
    return {
        "p_low": p_low,
        "p_high_vol": p_high_vol,
        "p_high_eff": p_high_eff,
        "mono_vol": p_high_vol >= p_low,
        "mono_eff": p_high_eff >= p_low,
    }


def test_optimizer_and_diversification(cfg: Dict[str, Any]) -> Dict[str, Any]:
    legs = [
        Leg(id=f"L{i}", market="team_alt_minus", game_id=str(i % 3), team_key=None, player_key=None,
            dec_odds=1.15, p_model=0.87, q_novig=0.84, edge=0.03)
        for i in range(8)
    ]
    rho = {}
    a_sel, a_stats = build_parlay(legs, cfg, rho)
    ids_a = {lg.id for lg in a_sel}
    pool_b = diversify_tickets(ids_a, legs, max_overlap=cfg["parlay"]["max_overlap_between_tickets"])
    b_sel, b_stats = build_parlay(pool_b, cfg, rho)
    overlap = len({lg.id for lg in b_sel} & ids_a)
    return {
        "A_len": len(a_sel),
        "A_dec": a_stats[1],
        "B_len": len(b_sel),
        "B_dec": b_stats[1],
        "overlap": overlap,
        "A_in_band": cfg["parlay"]["odds_decimal_min"] <= a_stats[1] <= cfg["parlay"]["odds_decimal_max"],
        "B_in_band": cfg["parlay"]["odds_decimal_min"] <= b_stats[1] <= cfg["parlay"]["odds_decimal_max"],
        "overlap_ok": overlap <= cfg["parlay"]["max_overlap_between_tickets"],
    }


def test_store_snapshot() -> Dict[str, Any]:
    store = Store(PROJECT_ROOT)
    quotes = [
        MarketQuote(book="DraftKings", side_a_amer=-200, side_b_amer=+170, ts="t1"),
        MarketQuote(book="FanDuel", side_a_amer=-210, side_b_amer=+175, ts="t1"),
    ]
    from src.data.odds_adapter import snapshot_lines

    qa_nv, qb_nv = snapshot_lines(store, market_id="TEST_MKT", quotes=quotes, note="entry")
    # Read back raw count
    import sqlite3
    conn = sqlite3.connect(store.db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM snapshots WHERE market_id=?", ("TEST_MKT",))
        count = cur.fetchone()[0]
    finally:
        conn.close()
    return {"qa_nv": qa_nv, "qb_nv": qb_nv, "snapshots_count": count, "wrote": count >= 1}


def test_cli_like(cfg: Dict[str, Any]) -> Dict[str, Any]:
    # Build from a temp candidates JSON
    tmp_dir = os.path.join(PROJECT_ROOT, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    path = os.path.join(tmp_dir, "candidates.json")
    sample = [
        {
            "id": "game1_teamA_alt_-2.5",
            "market": "team_alt_minus",
            "game_id": "2025W08_NE@BUF",
            "team_key": "BUF",
            "player_key": None,
            "dec_odds": 1.54,
            "price_amer": -650,
            "p_model": 0.878,
            "q_novig": 0.86,
        },
        {
            "id": "game1_qbY_200plus",
            "market": "qb_yards_over_200",
            "game_id": "2025W08_NE@BUF",
            "team_key": "BUF",
            "player_key": "BUF_QB",
            "dec_odds": 1.54,
            "price_amer": -650,
            "p_model": 0.874,
            "q_novig": 0.85,
        },
        {
            "id": "game2_teamC_plus_6.5",
            "market": "team_alt_plus",
            "game_id": "2025W08_DAL@PHI",
            "team_key": "DAL",
            "player_key": None,
            "dec_odds": 1.67,
            "price_amer": -600,
            "p_model": 0.865,
            "q_novig": 0.84,
        },
        {
            "id": "game3_wrZ_3plus",
            "market": "wr_rec_over_3",
            "game_id": "2025W08_KC@LAC",
            "team_key": "KC",
            "player_key": "KC_WR1",
            "dec_odds": 1.64,
            "price_amer": -610,
            "p_model": 0.862,
            "q_novig": 0.84,
        }
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sample, f)

    # Build parlays using module functions (mimic CLI behavior)
    from src.cli.main import _load_candidates, _to_leg, _filter_candidates

    raw = _load_candidates(path)
    cands = [_to_leg(r) for r in raw]
    cands = _filter_candidates(cands, cfg)
    rho: Dict[tuple, float] = {}
    a_sel, a_stats = build_parlay(cands, cfg, rho)
    b_sel, b_stats = build_parlay([c for c in cands if c.id not in {lg.id for lg in a_sel}], cfg, rho)

    return {
        "A_len": len(a_sel),
        "A_dec": a_stats[1],
        "B_len": len(b_sel),
        "B_dec": b_stats[1],
        "A_in_band": cfg["parlay"]["odds_decimal_min"] <= a_stats[1] <= cfg["parlay"]["odds_decimal_max"],
        "B_in_band": cfg["parlay"]["odds_decimal_min"] <= b_stats[1] <= cfg["parlay"]["odds_decimal_max"],
    }


def main() -> None:
    cfg = load_thresholds(PROJECT_ROOT)

    results = {
        "consensus": test_consensus(),
        "no_vig_sum": test_no_vig_sum(),
        "alt_spread": test_alt_spread_sigma_and_price(),
        "props_mono": test_props_monotonicity(),
        "optimizer": test_optimizer_and_diversification(cfg),
        "store_snapshot": test_store_snapshot(),
        "cli_like": test_cli_like(cfg),
    }

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
