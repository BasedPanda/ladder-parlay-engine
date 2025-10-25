import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Tuple

from src.utils.config import load_thresholds
from src.data.odds_adapter import american_to_decimal, american_to_implied_probability, edge as edge_calc
from src.optimizer.parlay_optimizer import Leg, build_parlay, diversify_tickets, build_parlay_with_overlap
from src.optimizer.candidate_generator import generate_candidates


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")


def cmd_pull_data(args: Any) -> None:
    print("[pull_data] stub — implement data ingestion per plan")


def cmd_train_models(args: Any) -> None:
    print("[train_models] stub — implement team and props models per plan")


def cmd_price_markets(args: Any) -> None:
    print("[price_markets] stub — implement pricing of alt spreads and props")


def _load_candidates(path: str | None) -> List[Dict[str, Any]]:
    if path is None:
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _to_leg(raw: Dict[str, Any]) -> Leg:
    price_amer = raw.get("price_amer")
    if price_amer is not None:
        price_amer = int(price_amer)
        dec = american_to_decimal(price_amer)
    else:
        dec = float(raw.get("dec_odds", 0.0))
        price_amer = None
    p_model = float(raw["p_model"])  # calibrated model probability
    if "q_novig" in raw:
        q_nv = float(raw["q_novig"])
    else:
        q_nv = american_to_implied_probability(price_amer) if price_amer is not None else 0.0
    return Leg(
        id=str(raw["id"]),
        market=str(raw["market"]),
        game_id=str(raw.get("game_id", "")),
        team_key=(raw.get("team_key") if raw.get("team_key") else None),
        player_key=(raw.get("player_key") if raw.get("player_key") else None),
        dec_odds=dec,
        p_model=p_model,
        q_novig=q_nv,
        edge=edge_calc(p_model, q_nv),
    )


def _filter_candidates(cands: List[Leg], cfg: Dict[str, Any]) -> List[Leg]:
    out: List[Leg] = []
    price_min = int(cfg["candidates"]["price_min_american"])
    price_max = int(cfg["candidates"]["price_max_american"])
    min_edge = float(cfg["candidates"]["min_edge"])  # baseline
    for c in cands:
        dec_extra = c.dec_odds - 1.0
        if dec_extra <= 0:
            continue
        amer = int(round(dec_extra * 100)) if c.dec_odds >= 2.0 else int(round(-100.0 / dec_extra))
        if amer < price_min or amer > price_max:
            continue
        if c.edge < min_edge:
            continue
        out.append(c)
    return out


def _write_report(path: str, title: str, parlay_legs: List[Leg], stats: Tuple[float, float, float, float]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    p_adj, dec, ev, rho_sum = stats
    lines: List[str] = []
    lines.append(f"## {title}")
    lines.append("")
    lines.append(f"- decimal_odds: {dec:.3f}")
    lines.append(f"- adjusted_probability: {p_adj:.4f}")
    lines.append(f"- EV: {ev:.4f}")
    lines.append(f"- corr_rho_sum: {rho_sum:.4f}")
    lines.append("")
    for lg in parlay_legs:
        lines.append(
            f"- {lg.market} [{lg.id}] — dec={lg.dec_odds:.3f}, p={lg.p_model:.4f}, q_nv={lg.q_novig:.4f}, edge={lg.edge:.4f}"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def cmd_build_parlays(args: Any) -> None:
    cfg = load_thresholds(PROJECT_ROOT)
    rho_lookup: Dict[tuple, float] = {}

    if getattr(args, "candidates_json", None):
        raw = _load_candidates(getattr(args, "candidates_json", None))
        cands = [_to_leg(r) for r in raw]
    else:
        # Expect raw dicts containing id,market,game_id,team_key,player_key,price_amer,p_model,q_novig
        from_path = getattr(args, "generated_json", None)
        raw = _load_candidates(from_path) if from_path else []
        cands = generate_candidates(raw, cfg)

    cands = _filter_candidates(cands, cfg)

    parlay_a, stats_a = build_parlay(cands, cfg, rho_lookup)

    ids_a = {lg.id for lg in parlay_a}
    pool_b_ordered = cands  # already ordered; overlap-aware builder will cap overlap
    parlay_b, stats_b = build_parlay_with_overlap(
        pool_b_ordered,
        cfg,
        rho_lookup,
        a_ids=ids_a,
        max_overlap=cfg["parlay"]["max_overlap_between_tickets"],
    )

    week = getattr(args, "week", None)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"week{week}" if week else ts

    out_dir = getattr(args, "report_path", None) or REPORTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    out_a = os.path.join(out_dir, f"parlay_A_{suffix}.md")
    out_b = os.path.join(out_dir, f"parlay_B_{suffix}.md")

    _write_report(out_a, f"Parlay A ({len(parlay_a)} legs)", parlay_a, stats_a)
    _write_report(out_b, f"Parlay B ({len(parlay_b)} legs)", parlay_b, stats_b)

    if not getattr(args, "dry_run", False):
        print(f"Wrote {out_a} and {out_b}")


def cmd_backtest(args: Any) -> None:
    print("[backtest] stub — implement walk-forward backtest per plan")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nfl-parlay")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("pull_data")
    s.add_argument("--since", required=False)
    s.set_defaults(func=cmd_pull_data)

    s = sub.add_parser("train_models")
    s.add_argument("--asof", required=False)
    s.set_defaults(func=cmd_train_models)

    s = sub.add_parser("price_markets")
    s.add_argument("--week", required=False)
    s.set_defaults(func=cmd_price_markets)

    s = sub.add_parser("build_parlays")
    s.add_argument("--week", required=False)
    s.add_argument("--tickets", type=int, default=2)
    s.add_argument("--candidates-json", required=False)
    s.add_argument("--generated-json", required=False)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--report-path", required=False)
    s.set_defaults(func=cmd_build_parlays)

    s = sub.add_parser("backtest")
    s.add_argument("--from", dest="from_date", required=False)
    s.add_argument("--to", dest="to_date", required=False)
    s.set_defaults(func=cmd_backtest)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
