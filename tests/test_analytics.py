"""Scorecard/governor, pattern discovery, attribution, forensics, calibration."""

import numpy as np
import pytest

from alpha_engine.intel.attribution import factor_attribution, redundancy_matrix
from alpha_engine.intel.forensics import calibration_table, forensic_report
from alpha_engine.intel.patterns import discover
from alpha_engine.intel.scorecard import Governor, regime_matrix, strategy_stats

RNG = np.random.default_rng(42)


def _trade(r, strategy="trend_follow", trend="strong_trend", adx=30.0, conviction=75.0,
           components=None, month=6, t="2026-06-01T10:00:00+00:00"):
    return {
        "symbol": "PAXGUSDT", "strategy": strategy, "direction": 1,
        "signal_time": t, "conviction": conviction,
        "context": {
            "session": {"weekday": 1, "hour_utc": 10, "month": month},
            "regime": {"trend": trend, "vol": "normal_vol", "overlay": "none"},
            "features": {"adx": adx, "er": 0.3, "vol_pctile": 0.5, "rel_vol": 1.2,
                         "atr_pct": 0.01, "bb_bw": 0.05},
            "macro": {"effective": 0.1, "coverage": 0.5, "components": {}},
            "orderflow": {"funding_z": 0.0},
        },
        "decision": {"components": components or {"strategy": 0.7, "htf": 0.6, "orderflow": 0.5,
                                                  "macro": 0.55, "seasonal": 0.5, "volatility": 0.9},
                     "expected_rr": 2.0, "reasons": ["test"], "entry": 100, "stop": 98, "target": 104},
        "lifecycle": {"mfe_r": max(r, 0) + 0.5, "mae_r": abs(min(r, 0)) + 0.2,
                      "bars_held": 10, "efficiency": 0.6,
                      "profile_r": [0.1, 0.5, r]},
        "outcome": {"r_multiple": r, "win": r > 0, "net_pnl": r * 10,
                    "exit_time": "2026-06-01T20:00:00+00:00", "exit_reason": "stop"},
    }


# --- scorecard / governor -----------------------------------------------------


def test_scorecard_stats_and_suspension():
    good = [_trade(float(r)) for r in RNG.normal(0.4, 0.8, 60)]
    bad = [_trade(float(r), strategy="funding_fade") for r in RNG.normal(-0.8, 0.5, 60)]
    stats = strategy_stats(good + bad)
    by_name = {s.strategy: s for s in stats}
    assert by_name["trend_follow"].expectancy_r > 0
    assert not by_name["trend_follow"].suspended
    assert by_name["funding_fade"].suspended  # statistically negative


def test_scorecard_small_sample_never_suspends():
    bad_few = [_trade(-1.0, strategy="panic_reversion") for _ in range(10)]
    stats = strategy_stats(bad_few, min_trades=30)
    assert not stats[0].suspended  # not enough evidence to act


def test_governor_suspend_reinstate_and_state():
    bad = [_trade(float(r), strategy="funding_fade") for r in RNG.normal(-0.8, 0.5, 60)]
    g = Governor(min_trades=30)
    g.refresh(bad, "2026-06-02T00:00:00+00:00")
    assert not g.allows("funding_fade")
    assert g.allows("trend_follow")

    restored = Governor.from_state(g.to_state(), min_trades=30)
    assert not restored.allows("funding_fade")

    # strategy recovers -> reinstated automatically, event logged
    recovered = [_trade(float(r), strategy="funding_fade") for r in RNG.normal(0.5, 0.8, 80)]
    restored.refresh(recovered, "2026-07-01T00:00:00+00:00")
    assert restored.allows("funding_fade")
    assert any(e["action"] == "reinstate" for e in restored.events)


def test_regime_matrix():
    trades = ([_trade(1.0, trend="strong_trend") for _ in range(10)]
              + [_trade(-0.5, trend="range") for _ in range(10)])
    m = regime_matrix(trades, "trend")
    strong = m[m["trend"] == "strong_trend"].iloc[0]
    rng_row = m[m["trend"] == "range"].iloc[0]
    assert strong["expectancy_r"] > 0 > rng_row["expectancy_r"]


# --- patterns -------------------------------------------------------------------


def test_pattern_discovery_finds_planted_effect():
    # high-ADX trades win strongly, low-ADX lose — a real, large effect
    trades = []
    for _ in range(80):
        trades.append(_trade(float(RNG.normal(0.8, 0.4)), adx=float(RNG.normal(40, 3))))
        trades.append(_trade(float(RNG.normal(-0.6, 0.4)), adx=float(RNG.normal(12, 3)),
                             strategy="funding_fade"))
    findings = discover(trades, min_cell=20)
    adx_findings = [f for f in findings if f.feature == "adx"]
    assert adx_findings, "planted ADX effect not found"
    high = [f for f in adx_findings if f.bucket == "high"]
    assert high and high[0].delta_r > 0


def test_pattern_discovery_controls_false_positives():
    # pure noise: R independent of everything -> FDR should yield ~nothing
    trades = [_trade(float(r), adx=float(RNG.uniform(10, 50)),
                     conviction=float(RNG.uniform(60, 90)))
              for r in RNG.normal(0.0, 1.0, 300)]
    findings = discover(trades, min_cell=20)
    assert len(findings) <= 2  # occasional fluke allowed, flood is a bug


def test_pattern_discovery_needs_sample():
    assert discover([_trade(1.0)] * 10) == []


# --- attribution ------------------------------------------------------------------


def test_attribution_detects_informative_factor():
    trades = []
    for _ in range(120):
        htf = float(RNG.uniform(0, 1))
        r = 1.2 * (htf - 0.5) + float(RNG.normal(0, 0.3))
        comps = {"strategy": float(RNG.uniform(0, 1)), "htf": htf,
                 "orderflow": float(RNG.uniform(0, 1)), "macro": float(RNG.uniform(0, 1)),
                 "seasonal": 0.5, "volatility": float(RNG.uniform(0, 1))}
        trades.append(_trade(r, components=comps))
    reports = {f.component: f for f in factor_attribution(trades)}
    assert reports["htf"].verdict == "informative"
    assert reports["htf"].ic > 0.3
    assert reports["strategy"].verdict in ("weak", "dead")  # random factor


def test_redundancy_detection():
    trades = []
    for _ in range(60):
        x = float(RNG.uniform(0, 1))
        comps = {"strategy": x, "htf": x * 0.95 + 0.02, "orderflow": float(RNG.uniform(0, 1)),
                 "macro": 0.5, "seasonal": 0.5, "volatility": float(RNG.uniform(0, 1))}
        trades.append(_trade(float(RNG.normal()), components=comps))
    pairs = redundancy_matrix(trades)
    assert any({a, b} == {"strategy", "htf"} for a, b, _ in pairs)


# --- forensics / calibration ----------------------------------------------------------


def test_forensics_loser_with_open_profit():
    t = _trade(-1.0)
    t["lifecycle"]["mfe_r"] = 1.6
    t["lifecycle"]["profile_r"] = [0.5, 1.4, -1.0]
    rep = forensic_report(t)
    assert rep["won"] is False
    assert rep["hindsight_diagnostics"]["hindsight"] is True
    assert rep["hindsight_diagnostics"]["earlier_exit_would_improve"]
    assert "partial at +1R" in rep["single_change_hypothesis"]
    assert "lost_because" in rep["why"]


def test_forensics_clean_winner():
    t = _trade(2.0)
    t["lifecycle"].update({"mfe_r": 2.4, "mae_r": 0.1, "efficiency": 0.83,
                           "profile_r": [0.5, 1.5, 2.0]})
    rep = forensic_report(t)
    assert rep["won"] is True
    assert rep["single_change_hypothesis"].startswith("none")
    assert rep["expected_vs_actual"]["prediction_error_r"] == pytest.approx(0.0)


def test_calibration_table_math():
    # overconfident book: implied 0.75, realized 0.4
    trades = [_trade(1.0 if k % 5 < 2 else -1.0, conviction=75.0) for k in range(50)]
    cal = calibration_table(trades)
    assert not cal.empty
    row = cal[cal["n"] > 0].iloc[-1]
    assert row["implied"] == pytest.approx(0.75)
    assert row["realized"] == pytest.approx(0.4)
    assert row["gap"] == pytest.approx(-0.35)
    assert cal.attrs["brier"] > 0.25  # badly calibrated must score badly
