from __future__ import annotations
from typing import List, Dict, Any

# network disabled in this environment; stub the interface
from src.data.odds_adapter import MarketQuote


def fetch_two_way_market_quotes(api_key: str, sport_key: str, market: str) -> List[MarketQuote]:
    # TODO: implement HTTP fetch to the-odds-api and map to MarketQuote
    return []


def fetch_markets_bundle(api_key: str, sport_key: str, markets: List[str]) -> Dict[str, Any]:
    """Fetch multiple markets in one go (if API supports) and return normalized dict.
    Keys: market_id -> list[MarketQuote]
    """
    out: Dict[str, Any] = {}
    for m in markets:
        out[m] = fetch_two_way_market_quotes(api_key, sport_key, m)
    return out
