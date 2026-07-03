#!/usr/bin/env python3
"""Run a single backtest over the cached history.

Usage:
    python scripts/run_backtest.py [--symbols ...] [--long-only|--short-only]
"""

from __future__ import annotations

import argparse
import logging

from alpha_engine.backtest.engine import BacktestConfig, Backtester
from alpha_engine.config import get_settings
from alpha_engine.data.store import ParquetStore
from alpha_engine.router import SymbolData

log = logging.getLogger("backtest")


def load_symbol_data(store: ParquetStore, symbols: list[str], tf: str, htfs: list[str]) -> dict[str, SymbolData]:
    out: dict[str, SymbolData] = {}
    for sym in symbols:
        df = store.load("klines", sym, tf)
        if df.empty or len(df) < 1000:
            log.warning("%s: no cached %s data (run scripts/download_data.py first)", sym, tf)
            continue
        context = {}
        funding = store.load("funding", sym)
        if not funding.empty:
            context["funding"] = funding
        oi = store.load("oi", sym)
        if not oi.empty:
            context["oi"] = oi
        data = SymbolData(symbol=sym, df=df, context=context)
        for htf in htfs:
            hdf = store.load("klines", sym, htf)
            if not hdf.empty:
                data.attach_htf(htf, hdf)
        out[sym] = data
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--long-only", action="store_true")
    parser.add_argument("--short-only", action="store_true")
    parser.add_argument("--min-conviction", type=float, default=None)
    args = parser.parse_args()

    settings = get_settings()
    store = ParquetStore(settings.data_dir)
    symbols = args.symbols or settings.symbols
    data = load_symbol_data(store, symbols, settings.signal_timeframe, settings.context_timeframes)
    if not data:
        raise SystemExit("no data cached; run scripts/download_data.py first")

    cfg = BacktestConfig(
        initial_equity=settings.account_equity,
        taker_fee_bps=settings.taker_fee_bps,
        slippage_bps=settings.slippage_bps,
        risk_per_trade_pct=settings.risk_per_trade_pct,
        min_conviction=args.min_conviction or settings.min_conviction,
        min_expected_rr=settings.min_expected_rr,
        max_signals_per_day=settings.max_signals_per_day,
        cooldown_hours=settings.per_symbol_cooldown_hours,
    )
    report, trades, equity = Backtester(cfg).run(data)

    if args.long_only or args.short_only:
        want = 1 if args.long_only else -1
        trades = [t for t in trades if t.direction == want]
        log.info("filtered to %s trades only", "long" if want == 1 else "short")

    print("\n=== Combined report ===")
    print(report.summary())
    print("\n=== Per instrument ===")
    for sym in sorted({t.symbol for t in trades}):
        sub = [t for t in trades if t.symbol == sym]
        wr = sum(1 for t in sub if t.pnl > 0) / len(sub) if sub else 0
        print(f"{sym:12s} trades={len(sub):4d} win%={100 * wr:5.1f} "
              f"pnl={sum(t.pnl for t in sub):+10.2f} avgR={sum(t.r_multiple for t in sub) / max(len(sub), 1):+.2f}")
    print("\n=== Per strategy ===")
    for strat in sorted({t.strategy for t in trades}):
        sub = [t for t in trades if t.strategy == strat]
        wr = sum(1 for t in sub if t.pnl > 0) / len(sub) if sub else 0
        print(f"{strat:22s} trades={len(sub):4d} win%={100 * wr:5.1f} "
              f"pnl={sum(t.pnl for t in sub):+10.2f}")
    if len(report.monthly_returns):
        print("\n=== Monthly returns ===")
        print((100 * report.monthly_returns).round(2).to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
