from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple

from src.utils.config import load_yaml
from src.utils.time import now_iso
from .store import Store


def american_to_decimal(odds: int | float) -> float:
    o = float(odds)
    if o >= 0:
        return 1.0 + (o / 100.0)
    return 1.0 + (100.0 / abs(o))


def american_to_implied_probability(odds: int | float) -> float:
    o = float(odds)
    if o >= 0:
        return 100.0 / (o + 100.0)
    return abs(o) / (abs(o) + 100.0)


def implied_probability_to_decimal(p: float) -> float:
    p = max(1e-12, min(1.0 - 1e-12, p))
    return 1.0 / p


def no_vig_two_way(q_a: float, q_b: float) -> tuple[float, float]:
    s = q_a + q_b
    if s <= 0.0:
        return 0.0, 0.0
    return q_a / s, q_b / s


def normalize_mutually_exclusive(probabilities: list[float]) -> list[float]:
    total = sum(probabilities)
    if total <= 0.0:
        return [0.0 for _ in probabilities]
    return [p / total for p in probabilities]


def edge(p_model: float, q_novig: float) -> float:
    return p_model - q_novig


@dataclass
class MarketQuote:
    book: str
    side_a_amer: int
    side_b_amer: int
    ts: str


def devig_two_way(q_a: float, q_b: float) -> Tuple[float, float]:
    s = q_a + q_b
    return (q_a / s, q_b / s) if s > 0 else (0.5, 0.5)


def consensus_novig(quotes: List[MarketQuote], cfg_books: Dict) -> Tuple[float, float]:
    w = cfg_books.get("weights", {})
    allow = set(cfg_books.get("allowlist", []))
    qa_nv_wsum = qb_nv_wsum = wsum = 0.0
    for q in quotes:
        if allow and q.book not in allow:
            continue
        qa = american_to_implied_probability(q.side_a_amer)
        qb = american_to_implied_probability(q.side_b_amer)
        qa_nv, qb_nv = devig_two_way(qa, qb)
        wt = float(w.get(q.book, 0.5))
        qa_nv_wsum += wt * qa_nv
        qb_nv_wsum += wt * qb_nv
        wsum += wt
    if wsum == 0:
        return (0.5, 0.5)
    return (qa_nv_wsum / wsum, qb_nv_wsum / wsum)


def snapshot_lines(store: Store, market_id: str, quotes: List[MarketQuote], note: str = "entry"):
    ts = now_iso()
    cfg_books = load_yaml("config/books.yaml")
    qa_nv, qb_nv = consensus_novig(quotes, cfg_books)
    payload = {
        "market_id": market_id,
        "ts": ts,
        "note": note,
        "quotes": [q.__dict__ for q in quotes],
        "consensus": {"qa_nv": qa_nv, "qb_nv": qb_nv},
    }
    store.insert_snapshot(payload)
    return qa_nv, qb_nv


def clv_decimal(entry_dec: float, close_dec: float) -> float:
    return (entry_dec - close_dec)
