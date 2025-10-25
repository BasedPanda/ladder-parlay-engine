def test_devig_two_way_sums_to_one():
    from src.data.odds_adapter import american_to_implied_probability, no_vig_two_way

    qa, qb = american_to_implied_probability(-120), american_to_implied_probability(+100)
    qa_nv, qb_nv = no_vig_two_way(qa, qb)
    assert abs((qa_nv + qb_nv) - 1.0) < 1e-9


def test_parlay_odds_window():
    from src.optimizer.parlay_optimizer import Leg, build_parlay

    # Create 5 legs with dec ~1.15, p ~0.87
    legs = [
        Leg(id=f"L{i}", market="team_alt_minus", game_id=str(i), team_key=None, player_key=None,
            dec_odds=1.15, p_model=0.87, q_novig=0.84, edge=0.03)
        for i in range(5)
    ]
    cfg = {
        "parlay": {"odds_decimal_min": 1.75, "odds_decimal_max": 2.25, "legs_min": 4, "legs_max": 6, "max_legs_per_game": 2},
        "correlation": {"lambda_penalty": 0.45, "hard_blocks": []},
    }
    rho = {}
    sel, stats = build_parlay(legs, cfg, rho)
    _, dec, _, _ = stats
    assert 1.75 <= dec <= 2.25
