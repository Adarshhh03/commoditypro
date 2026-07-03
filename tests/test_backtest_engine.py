"""Backtest engine integrity: no lookahead, conservative fills, cost model."""

import numpy as np
import pandas as pd
import pytest

from alpha_engine.backtest.engine import BacktestConfig, Backtester
from alpha_engine.exits import ExitEngine, Position
from alpha_engine.router import Router, SymbolData
from alpha_engine.strategies.base import Signal, Strategy
from alpha_engine.testing import make_ohlcv


class AlwaysLong(Strategy):
    """Test double: goes long every `every` bars with a fixed ATR bracket."""

    name = "always_long"
    allowed_vol = {"low_vol", "normal_vol", "high_vol", "extreme_vol"}
    blocked_overlays = set()

    def __init__(self, every: int = 100):
        super().__init__()
        self.every = every

    def generate(self, symbol, df, features, regimes, i, context=None):
        if i % self.every != 0 or i < 200:
            return None
        atr = features["atr"].iloc[i]
        if not (atr > 0):
            return None
        close = float(df["close"].iloc[i])
        return Signal(
            time=df.index[i], symbol=symbol, direction=1, entry=close,
            stop=close - 2 * atr, target=close + 4 * atr,
            strategy=self.name, strength=1.0,
        )


@pytest.fixture(scope="module")
def data():
    df = make_ohlcv(n=4000, seed=11)
    return {"PAXGUSDT": SymbolData(symbol="PAXGUSDT", df=df)}


def _run(data, **overrides):
    cfg = BacktestConfig(min_conviction=0.0, min_expected_rr=1.0,
                         max_signals_per_day=50, cooldown_hours=0.0, **overrides)
    router = Router(strategies=[AlwaysLong()], min_expected_rr=1.0)
    return Backtester(cfg, router=router).run(data)


def test_fills_at_next_bar_open(data):
    _, trades, _ = _run(data)
    assert len(trades) > 5
    df = data["PAXGUSDT"].df
    for t in trades[:10]:
        # entry time exists and entry price ~ that bar's open (+slippage)
        i = df.index.get_loc(t.entry_time)
        open_px = df["open"].iloc[i]
        assert t.entry == pytest.approx(open_px * (1 + 3 / 10_000), rel=1e-9)


def test_costs_reduce_pnl(data):
    _, trades_cheap, _ = _run(data, taker_fee_bps=0.0, slippage_bps=0.0)
    _, trades_costly, _ = _run(data, taker_fee_bps=20.0, slippage_bps=20.0)
    pnl_cheap = sum(t.pnl for t in trades_cheap)
    pnl_costly = sum(t.pnl for t in trades_costly)
    assert pnl_costly < pnl_cheap


def test_no_lookahead_truncation_invariance(data):
    """Trades decided before the truncation point must be identical when
    the future is removed — the definitive lookahead test."""
    full_data = data
    df = full_data["PAXGUSDT"].df
    cut = {"PAXGUSDT": SymbolData(symbol="PAXGUSDT", df=df.iloc[:-500])}
    _, trades_full, _ = _run(full_data)
    _, trades_cut, _ = _run(cut)
    cutoff = df.index[-500 - 100]  # margin for positions open across the cut
    f = [(t.entry_time, t.exit_time, round(t.pnl, 6)) for t in trades_full if t.exit_time < cutoff]
    c = [(t.entry_time, t.exit_time, round(t.pnl, 6)) for t in trades_cut if t.exit_time < cutoff]
    assert f == c


def test_stop_priority_over_target():
    """If a bar spans both stop and target, the stop must fill (worst case)."""
    ex = ExitEngine()
    pos = Position(symbol="X", direction=1, entry=100.0, stop=98.0, target=104.0,
                   qty=1.0, opened_at=pd.Timestamp("2024-01-01", tz="UTC"), strategy="t")
    bar = pd.Series({"open": 100.0, "high": 105.0, "low": 97.0, "close": 101.0})
    events = ex.on_bar(pos, bar, atr=1.0, time=pd.Timestamp("2024-01-01 01:00", tz="UTC"))
    assert len(events) == 1
    assert events[0].kind == "stop"
    assert events[0].price == 98.0


def test_gap_through_stop_fills_at_open():
    ex = ExitEngine()
    pos = Position(symbol="X", direction=1, entry=100.0, stop=98.0, target=110.0,
                   qty=1.0, opened_at=pd.Timestamp("2024-01-01", tz="UTC"), strategy="t")
    bar = pd.Series({"open": 95.0, "high": 96.0, "low": 94.0, "close": 95.5})
    events = ex.on_bar(pos, bar, atr=1.0, time=pd.Timestamp("2024-01-01 01:00", tz="UTC"))
    assert events[0].kind == "stop"
    assert events[0].price == 95.0  # open, not the (better) stop level


def test_partial_then_breakeven():
    ex = ExitEngine(partial_fraction=0.5)
    pos = Position(symbol="X", direction=1, entry=100.0, stop=98.0, target=104.0,
                   qty=2.0, opened_at=pd.Timestamp("2024-01-01", tz="UTC"), strategy="t")
    bar = pd.Series({"open": 103.0, "high": 104.5, "low": 102.5, "close": 104.0})
    events = ex.on_bar(pos, bar, atr=1.0, time=pd.Timestamp("2024-01-01 01:00", tz="UTC"))
    assert [e.kind for e in events] == ["target_partial"]
    assert events[0].qty == pytest.approx(1.0)
    assert pos.qty == pytest.approx(1.0)
    assert pos.stop >= 100.0  # runner protected at breakeven or better


def test_time_stop():
    ex = ExitEngine(max_hold_bars=3)
    pos = Position(symbol="X", direction=1, entry=100.0, stop=90.0, target=200.0,
                   qty=1.0, opened_at=pd.Timestamp("2024-01-01", tz="UTC"), strategy="t")
    bar = pd.Series({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.1})
    t = pd.Timestamp("2024-01-01 01:00", tz="UTC")
    for _ in range(2):
        assert ex.on_bar(pos, bar, atr=1.0, time=t) == []
    events = ex.on_bar(pos, bar, atr=1.0, time=t)
    assert [e.kind for e in events] == ["time"]


def test_equity_curve_consistency(data):
    report, trades, equity = _run(data)
    assert len(equity) == len(data["PAXGUSDT"].df)
    # terminal equity ~ initial + sum of trade pnl (open position tolerance)
    expected = 10_000 + sum(t.pnl for t in trades)
    assert equity.iloc[-1] == pytest.approx(expected, rel=0.02)
    assert not np.isnan(equity).any()
