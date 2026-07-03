"""Metrics known-value tests and Monte Carlo sanity."""

import numpy as np
import pandas as pd
import pytest

from alpha_engine.backtest.metrics import (
    TradeRecord,
    build_report,
    drawdown_series,
    max_losing_streak,
    sharpe_ratio,
)
from alpha_engine.backtest.montecarlo import block_bootstrap_sharpe, trade_bootstrap


def _trade(pnl: float, r: float, hours: int = 5) -> TradeRecord:
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    return TradeRecord(
        symbol="PAXGUSDT", strategy="s", direction=1, entry_time=t0,
        exit_time=t0 + pd.Timedelta(hours=hours), entry=100, exit=100 + pnl,
        qty=1.0, pnl=pnl, r_multiple=r, exit_kind="stop",
    )


def test_max_losing_streak():
    assert max_losing_streak([1, -1, -1, -1, 2, -1]) == 3
    assert max_losing_streak([]) == 0
    assert max_losing_streak([1, 2]) == 0


def test_drawdown_known_value():
    eq = pd.Series([100.0, 110.0, 99.0, 121.0, 60.5])
    dd = drawdown_series(eq)
    assert dd.min() == pytest.approx(-0.5)  # 121 -> 60.5


def test_sharpe_known_value():
    rng = np.random.default_rng(0)
    r = pd.Series(0.001 + 0.01 * rng.standard_normal(10_000))
    s = sharpe_ratio(r, 252)
    expected = r.mean() / r.std() * np.sqrt(252)
    assert s == pytest.approx(expected)


def test_report_fields_consistent():
    idx = pd.date_range("2024-01-01", periods=200, freq="1h", tz="UTC")
    eq = pd.Series(np.linspace(10_000, 11_000, 200), index=idx)
    trades = [_trade(50, 1.0), _trade(-25, -0.5), _trade(75, 1.5)]
    rep = build_report(eq, trades, periods_per_year=24 * 365)
    assert rep.net_return_pct == pytest.approx(10.0)
    assert rep.n_trades == 3
    assert rep.win_rate == pytest.approx(2 / 3)
    assert rep.profit_factor == pytest.approx(125 / 25)
    assert rep.expectancy_r == pytest.approx((1.0 - 0.5 + 1.5) / 3)


def test_trade_bootstrap_positive_edge():
    trades = [_trade(10, 1.0) if k % 3 else _trade(-10, -1.0) for k in range(60)]
    mc = trade_bootstrap(trades, risk_per_trade_pct=1.0, n_sims=500)
    assert mc.p50_return_pct > 0
    assert 0 <= mc.ruin_probability <= 1


def test_trade_bootstrap_negative_edge_is_flagged():
    trades = [_trade(-10, -1.0) if k % 3 else _trade(10, 1.0) for k in range(60)]
    mc = trade_bootstrap(trades, risk_per_trade_pct=1.0, n_sims=500)
    assert mc.p50_return_pct < 0  # a losing book must look like one


def test_block_bootstrap_sharpe_brackets_point_estimate():
    rng = np.random.default_rng(1)
    r = pd.Series(0.0002 + 0.01 * rng.standard_normal(3000))
    p5, p50, p95 = block_bootstrap_sharpe(r, 24 * 365, n_sims=300)
    point = sharpe_ratio(r, 24 * 365)
    assert p5 < point < p95
