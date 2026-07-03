"""Intel DB: append-only guarantees, versioning, queryability, lifecycle math."""

import sqlite3

import numpy as np
import pandas as pd
import pytest

from alpha_engine.intel.db import TradeIntelDB
from alpha_engine.intel.lifecycle import compute_lifecycle


@pytest.fixture()
def db(tmp_path):
    d = TradeIntelDB(tmp_path / "intel.sqlite")
    yield d
    d.close()


def _payload(**kw):
    base = {
        "symbol": "PAXGUSDT", "strategy": "trend_follow", "direction": 1,
        "signal_time": "2026-06-01T10:00:00+00:00", "conviction": 74.0,
        "context": {"regime": {"trend": "strong_trend", "vol": "normal_vol"}},
        "decision": {"entry": 100.0, "stop": 98.0, "target": 106.0},
    }
    base.update(kw)
    return base


def test_uuid_and_versioning(db):
    tid = db.new_trade(_payload())
    assert len(tid) == 36
    v2 = db.append_version(tid, _payload(outcome={"r_multiple": 1.5}), stage="exit")
    assert v2 == 2
    hist = db.history(tid)
    assert [h.version for h in hist] == [1, 2]
    assert hist[0].payload.get("outcome") is None  # original snapshot untouched
    assert db.latest(tid).payload["outcome"]["r_multiple"] == 1.5


def test_append_only_enforced_at_sql_layer(db):
    tid = db.new_trade(_payload())
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db._conn.execute("UPDATE trade_versions SET conviction = 0 WHERE trade_id = ?", (tid,))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db._conn.execute("DELETE FROM trade_versions WHERE trade_id = ?", (tid,))


def test_unknown_trade_version_raises(db):
    with pytest.raises(KeyError):
        db.append_version("no-such-id", _payload(), stage="exit")


def test_latest_all_filters(db):
    a = db.new_trade(_payload(symbol="PAXGUSDT"))
    db.new_trade(_payload(symbol="WTIUSDT", strategy="funding_fade"))
    db.append_version(a, _payload(outcome={"r_multiple": 0.5}), stage="exit")
    assert len(db.latest_all()) == 2
    assert len(db.latest_all(symbol="WTIUSDT")) == 1
    assert len(db.latest_all(strategy="trend_follow")) == 1
    assert db.latest_all(stage="exit")[0].trade_id == a


def test_json_field_query(db):
    db.new_trade(_payload())
    db.new_trade(_payload(context={"regime": {"trend": "range", "vol": "low_vol"}}))
    hits = db.query_json("$.context.regime.trend", "=", "strong_trend")
    assert len(hits) == 1
    with pytest.raises(ValueError):
        db.query_json("$.x", "LIKE", "y")


def test_hypothesis_ledger(db):
    hid = db.record_hypothesis("raise_conviction_gate", {"min_conviction": 5}, "rejected",
                               {"p": 0.4})
    assert len(hid) == 36
    hyps = db.hypotheses(status="rejected")
    assert hyps[0]["description"] == "raise_conviction_gate"
    assert db.hypotheses(status="accepted") == []


# --- lifecycle ---------------------------------------------------------------


def _bars(path):
    idx = pd.date_range("2026-06-01", periods=len(path), freq="1h", tz="UTC")
    close = np.array(path, dtype=float)
    return pd.DataFrame({
        "open": close, "high": close + 0.5, "low": close - 0.5, "close": close,
        "volume": np.ones(len(path)),
    }, index=idx)


def test_lifecycle_known_values():
    # long from 100, risk 2: rallies to 104.5 high (bar2), dips to 98.5 low (bar1)
    bars = _bars([101, 99, 104, 102])
    lc = compute_lifecycle(bars, direction=1, entry=100.0, initial_risk=2.0, realized_r=1.0)
    assert lc.mfe == pytest.approx(4.5)  # high of bar2 = 104.5
    assert lc.mae == pytest.approx(1.5)  # low of bar1 = 98.5
    assert lc.mfe_r == pytest.approx(2.25)
    assert lc.mae_r == pytest.approx(0.75)
    assert lc.time_to_mfe_bars == 2
    assert lc.time_to_mae_bars == 1
    assert lc.time_to_first_profit_bars == 0  # first close 101 > entry
    assert lc.time_to_one_r_bars == 2  # first bar with fav >= 2.0
    assert lc.efficiency == pytest.approx(1.0 / 2.25)
    assert len(lc.profile_r) == 4


def test_lifecycle_short_direction():
    bars = _bars([99, 101, 96])
    lc = compute_lifecycle(bars, direction=-1, entry=100.0, initial_risk=2.0, realized_r=1.5)
    assert lc.mfe == pytest.approx(100 - 95.5)  # low of bar2
    assert lc.mae == pytest.approx(101.5 - 100)  # high of bar1


def test_lifecycle_rejects_bad_input():
    with pytest.raises(ValueError):
        compute_lifecycle(_bars([100]), 1, 100.0, 0.0, 1.0)
