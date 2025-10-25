from __future__ import annotations
from dataclasses import dataclass
from typing import List


@dataclass
class BacktestConfig:
    entry_cutoff_pt: str = "09:00"


def run_backtest(cfg: BacktestConfig) -> None:
    # Placeholder: implement weekly retrains and evaluation
    print(f"[backtest] entry cutoff PT: {cfg.entry_cutoff_pt}")
