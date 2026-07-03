#!/usr/bin/env python3
"""Full validation battery: walk-forward + Monte Carlo + acceptance gates.

This is the script that decides whether a configuration is deployable.
It refuses to bless a strategy that fails any gate:

  G1  walk-forward OOS Sharpe > 0.5 and OOS expectancy > 0
  G2  OOS profit factor > 1.15
  G3  trade bootstrap: p5 terminal return > -5%, P(DD>25%) < 5%
  G4  block-bootstrap Sharpe 5th percentile > 0
  G5  at least 30 OOS trades (otherwise: not enough evidence, reject)

Run on REAL cached Binance data. Running it on synthetic data is refused.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_backtest import load_symbol_data  # noqa: E402

from alpha_engine.backtest.engine import BacktestConfig  # noqa: E402
from alpha_engine.backtest.montecarlo import block_bootstrap_sharpe, trade_bootstrap  # noqa: E402
from alpha_engine.backtest.walkforward import walk_forward  # noqa: E402
from alpha_engine.config import get_settings  # noqa: E402
from alpha_engine.data.store import ParquetStore  # noqa: E402

log = logging.getLogger("validation")

PARAM_GRID = {
    # deliberately small grid: conviction gate and risk fraction only.
    # Strategy internals are NOT walk-forward tuned — that is how curve
    # fitting starts. See docs/VALIDATION.md.
    "min_conviction": [65.0, 70.0, 75.0],
    "risk_per_trade_pct": [0.5, 0.75],
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--folds", type=int, default=4)
    args = parser.parse_args()

    settings = get_settings()
    store = ParquetStore(settings.data_dir)
    symbols = args.symbols or settings.symbols
    data = load_symbol_data(store, symbols, settings.signal_timeframe, settings.context_timeframes)
    if not data:
        log.error("no cached data. Download real history first: python scripts/download_data.py")
        return 2

    base = BacktestConfig(
        initial_equity=settings.account_equity,
        taker_fee_bps=settings.taker_fee_bps,
        slippage_bps=settings.slippage_bps,
        min_expected_rr=settings.min_expected_rr,
        max_signals_per_day=settings.max_signals_per_day,
        cooldown_hours=settings.per_symbol_cooldown_hours,
    )

    log.info("running %d-fold walk-forward over %d symbols...", args.folds, len(data))
    report, trades, equity, diags = walk_forward(data, base, PARAM_GRID, n_folds=args.folds)

    print("\n=== Walk-forward OUT-OF-SAMPLE report ===")
    print(report.summary())
    print("\nPer-fold parameter selections:")
    for d in diags:
        print(f"  params={d['params']}  train_score={d['train_score']:.2f}  "
              f"oos_sharpe={d['oos_sharpe']:.2f}  oos_trades={d['oos_trades']}")

    failures: list[str] = []
    if report.n_trades < 30:
        failures.append(f"G5: only {report.n_trades} OOS trades (<30) — insufficient evidence")
    else:
        if report.sharpe <= 0.5 or report.expectancy_r <= 0:
            failures.append(f"G1: OOS sharpe {report.sharpe:.2f} / expectancy {report.expectancy_r:+.2f}R")
        if report.profit_factor <= 1.15:
            failures.append(f"G2: OOS profit factor {report.profit_factor:.2f}")
        mc = trade_bootstrap(trades, risk_per_trade_pct=0.75)
        print("\n" + mc.summary())
        if mc.p5_return_pct <= -5.0:
            failures.append(f"G3a: p5 bootstrap return {mc.p5_return_pct:+.1f}%")
        if mc.ruin_probability >= 0.05:
            failures.append(f"G3b: P(DD>25%) = {100 * mc.ruin_probability:.1f}%")
        p5, p50, p95 = block_bootstrap_sharpe(equity.pct_change(), base.periods_per_year)
        print(f"Block-bootstrap Sharpe: p5={p5:.2f} p50={p50:.2f} p95={p95:.2f}")
        if p5 <= 0:
            failures.append(f"G4: block-bootstrap Sharpe p5 {p5:.2f} <= 0")

    print("\n=== VERDICT ===")
    if failures:
        print("REJECTED — do not deploy this configuration:")
        for f in failures:
            print("  ✗ " + f)
        return 1
    print("ACCEPTED — all gates passed. Configuration may be deployed.")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(main())
