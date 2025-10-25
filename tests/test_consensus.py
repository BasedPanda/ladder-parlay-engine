from src.data.odds_adapter import MarketQuote, consensus_novig
from src.utils.config import load_yaml


def test_consensus_weighted_mean(tmp_path, monkeypatch):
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
    assert 0.5 < qa_nv < 0.7
    assert 0.3 < qb_nv < 0.5
    assert abs((qa_nv + qb_nv) - 1.0) < 1e-6
