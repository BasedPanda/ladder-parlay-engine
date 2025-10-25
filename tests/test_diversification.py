from src.optimizer.parlay_optimizer import Leg, build_parlay, diversify_tickets


def test_diversify_tickets_and_build():
    # Build a pool with overlapping IDs; ensure diversification reorders pool
    pool = [
        Leg(id=f"A{i}", market="team_alt_minus", game_id=str(i%3), team_key=None, player_key=None,
            dec_odds=1.17, p_model=0.87, q_novig=0.84, edge=0.03)
        for i in range(8)
    ]
    cfg = {
        "parlay": {"odds_decimal_min": 1.75, "odds_decimal_max": 2.25, "legs_min": 4, "legs_max": 6, "max_legs_per_game": 2, "max_overlap_between_tickets": 2},
        "correlation": {"lambda_penalty": 0.45, "hard_blocks": []},
    }
    rho = {}
    a_sel, a_stats = build_parlay(pool, cfg, rho)
    ids_a = {lg.id for lg in a_sel}
    pool_b = diversify_tickets(ids_a, pool, max_overlap=cfg["parlay"]["max_overlap_between_tickets"])
    b_sel, b_stats = build_parlay(pool_b, cfg, rho)
    overlap = len({lg.id for lg in b_sel} & ids_a)
    assert overlap <= cfg["parlay"]["max_overlap_between_tickets"]
