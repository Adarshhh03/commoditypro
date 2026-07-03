"""Ensemble scoring, gating, budget, and router integration."""

import numpy as np
import pandas as pd

from alpha_engine.ensemble import SignalBudget, score_signal, select_best
from alpha_engine.instruments import get_instrument
from alpha_engine.macro.score import MacroInputs, score_instrument
from alpha_engine.strategies.base import Signal


def _sig(direction=1, rr_target=2.0, strength=0.8) -> Signal:
    entry, stop = 100.0, 98.0
    target = entry + direction * rr_target * abs(entry - stop)
    return Signal(
        time=pd.Timestamp("2024-06-03 10:00", tz="UTC"), symbol="PAXGUSDT",
        direction=direction, entry=entry, stop=stop if direction == 1 else 102.0,
        target=target, strategy="trend_follow", strength=strength,
    )


def _htf(trend="strong_trend", d=1):
    return pd.Series({"trend": trend, "trend_direction": d, "vol": "normal_vol", "overlay": "none"})


def test_aligned_evidence_scores_high():
    s = score_signal(_sig(), "normal_vol", [_htf(), _htf()], orderflow=0.6,
                     macro_effective=0.5, seasonal=1)
    assert not s.vetoed
    assert s.conviction > 70


def test_opposing_htf_trend_vetoes():
    s = score_signal(_sig(), "normal_vol", [_htf(d=-1)], orderflow=0.6, macro_effective=0.5)
    assert s.vetoed
    assert any("higher-timeframe" in r for r in s.veto_reasons)


def test_poor_rr_vetoes():
    s = score_signal(_sig(rr_target=0.8), "normal_vol", [_htf()])
    assert s.vetoed


def test_opposed_macro_vetoes():
    s = score_signal(_sig(), "normal_vol", [_htf()], macro_effective=-0.6)
    assert s.vetoed


def test_missing_evidence_lowers_conviction():
    rich = score_signal(_sig(), "normal_vol", [_htf()], orderflow=0.8, macro_effective=0.6, seasonal=1)
    poor = score_signal(_sig(), "normal_vol", [], orderflow=0.0, macro_effective=0.0, seasonal=0)
    assert rich.conviction > poor.conviction


def test_select_best_picks_highest():
    a = score_signal(_sig(strength=0.5), "normal_vol", [_htf()])
    b = score_signal(_sig(strength=0.95), "normal_vol", [_htf()], orderflow=0.5)
    best = select_best([a, b], min_conviction=0.0)
    assert best is b
    assert select_best([a, b], min_conviction=99.0) is None


def test_budget_caps_daily_signals():
    budget = SignalBudget(max_per_day=2, cooldown_hours=0.0)
    s1, s2, s3 = _sig(), _sig(), _sig()
    s2.symbol, s3.symbol = "WTIUSDT", "XAGUSDT"
    for s in (s1, s2):
        ok, _ = budget.allow(s)
        assert ok
        budget.commit(s)
    ok, why = budget.allow(s3)
    assert not ok and "budget" in why


def test_budget_cooldown_and_rollover():
    budget = SignalBudget(max_per_day=5, cooldown_hours=12.0)
    s1 = _sig()
    budget.commit(s1)
    again = _sig()
    again.time = s1.time + pd.Timedelta(hours=3)
    ok, why = budget.allow(again)
    assert not ok and "cooldown" in why
    tomorrow = _sig()
    tomorrow.time = s1.time + pd.Timedelta(hours=26)
    ok, _ = budget.allow(tomorrow)
    assert ok


def test_budget_state_roundtrip():
    budget = SignalBudget(max_per_day=2, cooldown_hours=12.0)
    budget.commit(_sig())
    restored = SignalBudget.from_state(budget.to_state(), max_per_day=2, cooldown_hours=12.0)
    ok, why = restored.allow(_sig())
    assert not ok  # cooldown survives restart


# --- macro ------------------------------------------------------------------


def test_macro_no_data_means_zero_coverage():
    ms = score_instrument(get_instrument("PAXGUSDT"), MacroInputs(), pd.Timestamp.now(tz="UTC"))
    assert ms.coverage == 0.0
    assert ms.effective == 0.0


def test_macro_rising_real_yields_bearish_gold():
    now = pd.Timestamp.now(tz="UTC")
    idx = pd.date_range(end=now, periods=200, freq="1D")
    rising = pd.Series(np.linspace(0.5, 2.5, 200), index=idx)
    ms = score_instrument(get_instrument("PAXGUSDT"), MacroInputs(real_yield_10y=rising), now)
    assert ms.coverage > 0
    assert ms.effective < 0  # tailwind for shorts / headwind for longs


def test_macro_stale_data_ignored():
    now = pd.Timestamp.now(tz="UTC")
    idx = pd.date_range(end=now - pd.Timedelta(days=60), periods=200, freq="1D")
    stale = pd.Series(np.linspace(0.5, 2.5, 200), index=idx)
    ms = score_instrument(get_instrument("PAXGUSDT"), MacroInputs(real_yield_10y=stale), now)
    assert ms.coverage == 0.0


# --- router end-to-end -------------------------------------------------------


def test_router_produces_bounded_signal_rate(symbol_data):
    """On 6000 hours of mixed synthetic data, the full pipeline must be
    selective: strictly fewer than 1 candidate per 50 bars survives at the
    production conviction gate."""
    from alpha_engine.router import Router

    router = Router()
    survivors = 0
    for i in range(500, len(symbol_data.df)):
        scored = router.evaluate(symbol_data, i)
        if scored and not scored.vetoed and scored.conviction >= 70.0:
            survivors += 1
    assert survivors < (len(symbol_data.df) - 500) / 50
