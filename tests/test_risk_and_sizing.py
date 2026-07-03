"""Risk manager limits, cooldowns, circuit breakers, and sizing math."""

import pandas as pd
import pytest

from alpha_engine.risk.limits import RiskConfig, RiskManager
from alpha_engine.risk.sizing import SizingInputs, kelly_fraction, position_size


def _mgr(**kw) -> RiskManager:
    return RiskManager(config=RiskConfig(**kw), equity=10_000.0)


T0 = pd.Timestamp("2024-03-04 10:00", tz="UTC")


def test_daily_loss_limit_blocks():
    m = _mgr(max_daily_loss_pct=2.0)
    m.on_time(T0)
    m.on_trade_closed(-250.0, T0)  # -2.5% on the day
    ok, reason = m.can_open("PAXGUSDT", 50.0, [], [], T0 + pd.Timedelta(hours=1))
    assert not ok and "daily" in reason


def test_daily_limit_resets_next_day():
    m = _mgr(max_daily_loss_pct=2.0, max_weekly_loss_pct=99.0, max_monthly_loss_pct=99.0)
    m.on_time(T0)
    m.on_trade_closed(-250.0, T0)
    ok, _ = m.can_open("PAXGUSDT", 50.0, [], [], T0 + pd.Timedelta(days=1))
    assert ok


def test_weekly_limit_survives_day_roll():
    m = _mgr(max_daily_loss_pct=50.0, max_weekly_loss_pct=4.0, max_monthly_loss_pct=99.0)
    m.on_time(T0)
    m.on_trade_closed(-450.0, T0)
    ok, reason = m.can_open("PAXGUSDT", 50.0, [], [], T0 + pd.Timedelta(days=1))
    assert not ok and "weekly" in reason


def test_drawdown_circuit_breaker_halts():
    m = _mgr(max_drawdown_halt_pct=12.0, max_daily_loss_pct=99.0,
             max_weekly_loss_pct=99.0, max_monthly_loss_pct=99.0)
    m.on_trade_closed(-1300.0, T0)
    assert m.halted
    ok, reason = m.can_open("PAXGUSDT", 10.0, [], [], T0 + pd.Timedelta(days=40))
    assert not ok and "circuit breaker" in reason


def test_loss_streak_cooldown():
    m = _mgr(loss_streak_cooldown_after=3, loss_streak_cooldown_hours=24,
             max_daily_loss_pct=99.0, max_weekly_loss_pct=99.0, max_monthly_loss_pct=99.0)
    for k in range(3):
        m.on_trade_closed(-10.0, T0 + pd.Timedelta(hours=k))
    ok, reason = m.can_open("PAXGUSDT", 10.0, [], [], T0 + pd.Timedelta(hours=5))
    assert not ok and "cooldown" in reason
    ok, _ = m.can_open("PAXGUSDT", 10.0, [], [], T0 + pd.Timedelta(hours=30))
    assert ok


def test_correlation_bucket_cap():
    m = _mgr(max_correlated_positions=1, max_daily_loss_pct=99.0,
             max_weekly_loss_pct=99.0, max_monthly_loss_pct=99.0,
             max_portfolio_risk_pct=99.0)

    class P:  # minimal open-position stub
        symbol = "PAXGUSDT"

    ok, reason = m.can_open("XAGUSDT", 10.0, [P()], [10.0], T0)
    assert not ok and "metals" in reason
    ok, _ = m.can_open("WTIUSDT", 10.0, [P()], [10.0], T0)
    assert ok  # energy bucket is free


def test_portfolio_risk_cap():
    m = _mgr(max_portfolio_risk_pct=2.0, max_daily_loss_pct=99.0,
             max_weekly_loss_pct=99.0, max_monthly_loss_pct=99.0)
    ok, reason = m.can_open("PAXGUSDT", 150.0, [], [100.0], T0)
    assert not ok and "open-risk" in reason


def test_state_roundtrip():
    m = _mgr()
    m.on_trade_closed(-100.0, T0)
    m2 = RiskManager.from_state(m.to_state(), m.config)
    assert m2.equity == m.equity
    assert m2.consecutive_losses == 1


# --- sizing ----------------------------------------------------------------


def test_fixed_fractional_base():
    # notional band disabled here: this test pins the pure fixed-fractional
    # formula; the $1-2k capital-profile cap is covered in
    # test_alphalab_and_report.py::test_notional_cap_binds
    qty, diag = position_size(SizingInputs(
        equity=10_000, entry=100.0, stop=98.0, risk_per_trade_pct=1.0,
        instrument_annual_vol=0.10, annual_vol_target=0.12,
        max_notional_usd=0.0, min_notional_usd=0.0,
    ))
    # $100 risk over $2 stop distance = 50 units; vol under target -> no cut
    assert qty == pytest.approx(50.0)
    assert diag["vol_mult"] == 1.0


def test_vol_targeting_cuts_size():
    qty, diag = position_size(SizingInputs(
        equity=10_000, entry=100.0, stop=98.0, risk_per_trade_pct=1.0,
        instrument_annual_vol=0.48, annual_vol_target=0.12,
    ))
    assert diag["vol_mult"] == pytest.approx(0.25)
    assert qty == pytest.approx(12.5)


def test_kelly_only_cuts_never_boosts():
    strong_edge = position_size(SizingInputs(
        equity=10_000, entry=100.0, stop=98.0, risk_per_trade_pct=1.0,
        instrument_annual_vol=0.10, annual_vol_target=0.12,
        win_rate=0.9, avg_win_r=3.0, avg_loss_r=1.0, kelly_cap=0.25,
    ))[0]
    assert strong_edge <= 50.0 + 1e-9
    no_edge = position_size(SizingInputs(
        equity=10_000, entry=100.0, stop=98.0, risk_per_trade_pct=1.0,
        instrument_annual_vol=0.10, annual_vol_target=0.12,
        win_rate=0.3, avg_win_r=1.0, avg_loss_r=1.0, kelly_cap=0.25,
    ))[0]
    assert no_edge < 50.0 * 0.2  # negative edge -> near zero


def test_kelly_fraction_math():
    assert kelly_fraction(0.5, 1.0, 1.0) == 0.0
    assert kelly_fraction(0.6, 1.0, 1.0) == pytest.approx(0.2)
    assert kelly_fraction(0.4, 2.0, 1.0) == pytest.approx(0.1)
    assert kelly_fraction(0.2, 1.0, 1.0) == 0.0  # never negative
