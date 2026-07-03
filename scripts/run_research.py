#!/usr/bin/env python3
"""Research loop runner: attribution → patterns → hypotheses → report.

Reads the Trade Intelligence DB (live paper trades and/or backfilled
walk-forward OOS trades), runs the full analysis battery, evaluates any
hypothesis that gathered enough evidence, and writes the monthly report.
Proposals that pass validation land in state/proposals/ for HUMAN review;
nothing is applied to production automatically.

Usage:
    python scripts/run_research.py [--backfill] [--evaluate] [--month YYYY-MM]

    --backfill  first run a walk-forward on cached real data and backfill
                the OOS trades into the DB (needs downloaded history)
    --evaluate  run alpha-lab evaluation for hypotheses with enough votes
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from alpha_engine.backtest.engine import BacktestConfig
from alpha_engine.backtest.walkforward import walk_forward
from alpha_engine.config import get_settings
from alpha_engine.data.store import ParquetStore
from alpha_engine.intel import alphalab
from alpha_engine.intel.attribution import factor_attribution, redundancy_matrix
from alpha_engine.intel.backfill import backfill_trades
from alpha_engine.intel.db import TradeIntelDB
from alpha_engine.intel.patterns import discover
from alpha_engine.intel.report import monthly_report
from alpha_engine.intel.scorecard import strategy_stats
from run_backtest import load_symbol_data

log = logging.getLogger("research")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backfill", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--month", default=None)
    args = parser.parse_args()

    settings = get_settings()
    db = TradeIntelDB(settings.intel_db_path)
    store = ParquetStore(settings.data_dir)
    data = load_symbol_data(store, settings.symbols, settings.signal_timeframe,
                            settings.context_timeframes)

    base_cfg = BacktestConfig(
        initial_equity=settings.account_equity,
        taker_fee_bps=settings.taker_fee_bps,
        slippage_bps=settings.slippage_bps,
        min_conviction=settings.min_conviction,
        min_expected_rr=settings.min_expected_rr,
        max_signals_per_day=settings.max_signals_per_day,
        cooldown_hours=settings.per_symbol_cooldown_hours,
    )

    if args.backfill:
        if not data:
            log.error("no cached data; run scripts/download_data.py first")
            return 2
        log.info("walk-forward for backfill...")
        _, trades, _, _ = walk_forward(data, base_cfg, {"min_conviction": [settings.min_conviction]},
                                       n_folds=3)
        ids = backfill_trades(db, trades, data)
        log.info("backfilled %d OOS trades into intel DB", len(ids))

    closed = [v.payload for v in db.latest_all()
              if (v.payload.get("outcome") or {}).get("r_multiple") is not None]
    log.info("analysis sample: %d closed trades", len(closed))
    if not closed:
        print("no closed trades in the intel DB — run live or --backfill first")
        return 0

    print("\n=== Strategy scorecard ===")
    for s in strategy_stats(closed):
        flag = "  [SUSPEND-CANDIDATE]" if s.suspended else ""
        print(f"{s.strategy:22s} n={s.n:3d} win%={100 * s.win_rate:4.1f} PF={s.profit_factor:5.2f} "
              f"E={s.expectancy_r:+.2f}R CI=({s.expectancy_ci95[0]:+.2f},{s.expectancy_ci95[1]:+.2f}){flag}")

    print("\n=== Factor attribution ===")
    for f in factor_attribution(closed):
        print(f"{f.component:12s} IC={f.ic:+.2f} (p={f.ic_p:.3f}) stability={f.stability:.2f} "
              f"decay={f.decay:+.2f} -> {f.verdict}")
    for a, b, rho in redundancy_matrix(closed):
        print(f"redundant pair: {a} / {b} (rho={rho:+.2f})")

    print("\n=== Pattern findings (FDR q<=0.10) ===")
    findings = discover(closed)
    for f in findings[:15]:
        print("  " + f.describe())
    if not findings:
        print("  none at current sample size")

    forensic_payloads = [v.payload for v in db.latest_all(stage="forensics")]
    candidates = alphalab.generate_hypotheses(forensic_payloads, findings)
    print(f"\n=== Hypotheses with enough evidence: {candidates or 'none'} ===")

    if args.evaluate and candidates:
        if not data:
            log.error("hypothesis evaluation needs cached history; run download_data.py")
            return 2
        for name in candidates:
            log.info("evaluating hypothesis %s ...", name)
            result = alphalab.evaluate_hypothesis(data, base_cfg, name)
            path = alphalab.record_and_propose(db, result, Path(settings.proposals_dir))
            verdict = "ACCEPTED -> " + str(path) if result.accepted else "rejected"
            print(f"  {name}: {verdict}")
            print(f"    evidence: {result.evidence}")

    report = monthly_report(db, args.month)
    out = Path(settings.state_dir) / f"research-report-{args.month or 'current'}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(f"\nmonthly report written to {out}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(main())
