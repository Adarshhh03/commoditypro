"""Alpha lab gating, paper tracker, replay, report, backfill, sizing caps."""

import numpy as np
import pandas as pd
import pytest

from alpha_engine.backtest.engine import BacktestConfig
from alpha_engine.intel import alphalab
from alpha_engine.intel.backfill import backfill_trades
from alpha_engine.intel.db import TradeIntelDB
from alpha_engine.intel.paper import PaperTracker
from alpha_engine.intel.replay import build_replay
from alpha_engine.intel.report import monthly_report
from alpha_engine.risk.sizing import SizingInputs, position_size
from alpha_engine.router import SymbolData
from alpha_engine.testing import make_ohlcv
from tests.test_analytics import _trade  # reuse payload factory

# --- alpha lab -----------------------------------------------------------------


def test_apply_delta_semantics():
    base = BacktestConfig(min_conviction=70.0, risk_per_trade_pct=0.8, max_signals_per_day=2)
    out = alphalab.apply_delta(base, {"min_conviction": +5.0, "risk_per_trade_pct": "*0.5",
                                      "max_signals_per_day": "=1", "not_a_field": 9})
    assert out.min_conviction == 75.0
    assert out.risk_per_trade_pct == 0.4
    assert out.max_signals_per_day == 1
    assert base.min_conviction == 70.0  # base untouched


def test_hypothesis_generation_requires_votes():
    forensics = [{"forensics": {"single_change_hypothesis": "take partial at +1R (x)"}}
                 for _ in range(2)]
    assert alphalab.generate_hypotheses(forensics, []) == []  # 2 votes < 3
    forensics.append({"forensics": {"single_change_hypothesis": "trail tighter after partial"}})
    assert "raise_rr_floor" in alphalab.generate_hypotheses(forensics, [])


def test_record_and_propose_only_writes_on_accept(tmp_path):
    db = TradeIntelDB(tmp_path / "i.sqlite")
    rejected = alphalab.HypothesisResult("raise_rr_floor", {"min_expected_rr": 0.3},
                                         accepted=False, evidence={"p": 0.5})
    assert alphalab.record_and_propose(db, rejected, tmp_path / "props") is None
    assert not (tmp_path / "props").exists()

    accepted = alphalab.HypothesisResult(
        "raise_conviction_gate", {"min_conviction": 5.0}, accepted=True,
        evidence={"base": {"sharpe": 0.6, "expectancy_r": 0.1, "max_dd_pct": 5.0, "n_trades": 40},
                  "candidate": {"sharpe": 1.1, "expectancy_r": 0.25, "max_dd_pct": 4.0, "n_trades": 31},
                  "bootstrap_p_not_better": 0.04})
    path = alphalab.record_and_propose(db, accepted, tmp_path / "props")
    assert path is not None and path.exists()
    text = path.read_text()
    assert "awaiting human review" in text and "Nothing has been\napplied" in text.replace("\r", "") or \
           "Nothing has been" in text
    ledger = db.hypotheses()
    assert {h["status"] for h in ledger} == {"accepted", "rejected"}
    db.close()


# --- paper tracker ----------------------------------------------------------------


def _snapshot(entry, stop, target, t):
    return {
        "symbol": "PAXGUSDT", "strategy": "trend_follow", "direction": 1,
        "signal_time": t.isoformat(), "conviction": 75.0,
        "context": {"regime": {"trend": "strong_trend", "vol": "normal_vol", "overlay": "none"},
                    "session": {"weekday": t.weekday(), "hour_utc": t.hour, "month": t.month}},
        "decision": {"entry": entry, "stop": stop, "target": target,
                     "components": {"htf": 0.7}, "reasons": ["test"], "expected_rr": 2.0},
    }


def test_paper_tracker_stop_out_writes_versions(tmp_path):
    db = TradeIntelDB(tmp_path / "p.sqlite")
    pt = PaperTracker(db)
    idx = pd.date_range("2026-06-01", periods=10, freq="1h", tz="UTC")
    close = np.array([100, 100.5, 101, 97.9, 96.5, 96, 96, 96, 96, 96], dtype=float)
    open_ = np.r_[close[0], close[:-1]]  # bars open at prior close: no gap through stop
    bars = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 0.5,
                         "low": np.minimum(open_, close) - 0.5,
                         "close": close, "volume": np.ones(10)}, index=idx)
    atr = pd.Series(2.0, index=idx)  # wide ATR: 3xATR trail stays behind the 98 stop

    snap = _snapshot(100.0, 98.0, 106.0, idx[0])
    tid = db.new_trade(snap, stage="signal")
    pt.open_trade(tid, snap, qty=1.0)
    closed = pt.update("PAXGUSDT", bars, atr)
    assert closed == [tid]

    hist = db.history(tid)
    assert [h.stage for h in hist] == ["signal", "exit", "forensics"]
    final = hist[-1].payload
    assert final["outcome"]["r_multiple"] == pytest.approx(-1.0, abs=0.05)
    assert final["outcome"]["exit_reason"] == "stop"
    assert "lifecycle" in final and "forensics" in final
    db.close()


def test_paper_tracker_state_roundtrip(tmp_path):
    db = TradeIntelDB(tmp_path / "p2.sqlite")
    pt = PaperTracker(db)
    t0 = pd.Timestamp("2026-06-01 00:00", tz="UTC")
    snap = _snapshot(100.0, 98.0, 106.0, t0)
    tid = db.new_trade(snap, stage="signal")
    pt.open_trade(tid, snap, qty=2.0)

    restored = PaperTracker.from_state(pt.to_state(), db)
    assert tid in restored.open
    assert restored.open[tid]["qty"] == 2.0
    db.close()


# --- replay ------------------------------------------------------------------------


def test_replay_frames_phases():
    bars = make_ohlcv(n=400, seed=8)
    entry_t = bars.index[300]
    payload = _snapshot(float(bars["close"].iloc[300]), float(bars["close"].iloc[300]) * 0.98,
                        float(bars["close"].iloc[300]) * 1.05, entry_t)
    payload["outcome"] = {"r_multiple": 1.0, "exit_time": bars.index[330].isoformat(),
                          "exit_price": 1.0, "exit_reason": "target_partial"}
    rep = build_replay(bars, payload | {"trade_id": "x"}, pre_bars=20, post_bars=10)
    phases = [f["phase"] for f in rep["frames"]]
    assert phases[0] == "pre" and "in_trade" in phases and phases[-1] == "post"
    in_trade = [f for f in rep["frames"] if f["phase"] == "in_trade"]
    assert all(f["excursion_r"] is not None for f in in_trade)
    assert rep["levels"]["entry"] == payload["decision"]["entry"]


# --- report / backfill ------------------------------------------------------------------


def test_monthly_report_contains_sections(tmp_path):
    db = TradeIntelDB(tmp_path / "r.sqlite")
    rng = np.random.default_rng(3)
    for r in rng.normal(0.2, 1.0, 45):
        payload = _trade(float(r), t="2026-06-15T10:00:00+00:00")
        tid = db.new_trade(payload, stage="exit")
        db.append_version(tid, payload | {"forensics": {}}, stage="forensics")
    text = monthly_report(db, "2026-06")
    for section in ("Month performance", "Strategy scorecard", "Factor attribution",
                    "Pattern discovery", "Confidence calibration", "Hypothesis ledger",
                    "Research backlog"):
        assert section in text
    assert "trades: 45" in text
    db.close()


def test_backfill_from_backtest(tmp_path):
    from alpha_engine.backtest.engine import Backtester
    from alpha_engine.router import Router
    from tests.test_backtest_engine import AlwaysLong

    df = make_ohlcv(n=3000, seed=13)
    data = {"PAXGUSDT": SymbolData(symbol="PAXGUSDT", df=df)}
    cfg = BacktestConfig(min_conviction=0.0, min_expected_rr=1.0,
                         max_signals_per_day=50, cooldown_hours=0.0)
    _, trades, _ = Backtester(cfg, router=Router(strategies=[AlwaysLong()], min_expected_rr=1.0)).run(data)
    assert trades
    db = TradeIntelDB(tmp_path / "b.sqlite")
    ids = backfill_trades(db, trades, data)
    assert len(ids) == len(trades)
    latest = db.latest(ids[0])
    assert latest.stage == "forensics"
    assert latest.payload["source"] == "backtest"
    assert "lifecycle" in latest.payload
    db.close()


# --- capital profile sizing -----------------------------------------------------------------


def test_notional_cap_binds():
    qty, diag = position_size(SizingInputs(
        equity=10_000, entry=100.0, stop=99.0, risk_per_trade_pct=1.0,
        instrument_annual_vol=0.10, annual_vol_target=0.12,
        max_notional_usd=2000.0, min_notional_usd=1000.0,
    ))
    # fixed-fractional wants 100 units = $10k notional; cap to $2k = 20 units
    assert qty == pytest.approx(20.0)
    assert diag["notional_usd"] == pytest.approx(2000.0)
    assert diag["below_notional_floor"] == 0.0


def test_notional_floor_flags_but_never_scales_up():
    qty, diag = position_size(SizingInputs(
        equity=1_000, entry=100.0, stop=90.0, risk_per_trade_pct=0.5,
        instrument_annual_vol=0.60, annual_vol_target=0.12,
        max_notional_usd=2000.0, min_notional_usd=1000.0,
    ))
    assert diag["notional_usd"] < 1000.0
    assert diag["below_notional_floor"] == 1.0
    # capital preservation: size stays small, is NOT bumped to the floor
    assert qty * 100.0 == pytest.approx(diag["notional_usd"])


def test_notional_cap_disabled_when_zero():
    qty, _ = position_size(SizingInputs(
        equity=10_000, entry=100.0, stop=99.0, risk_per_trade_pct=1.0,
        instrument_annual_vol=0.10, annual_vol_target=0.12,
        max_notional_usd=0.0, min_notional_usd=0.0,
    ))
    assert qty == pytest.approx(100.0)
