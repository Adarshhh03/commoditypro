"""Live-engine state persistence and alert formatting (no network)."""

import pandas as pd

from alpha_engine.alerts.telegram import TelegramAlerter, format_signal
from alpha_engine.data.store import ParquetStore
from alpha_engine.ensemble import score_signal
from alpha_engine.strategies.base import Signal
from alpha_engine.testing import make_ohlcv


def test_parquet_store_roundtrip_and_upsert(tmp_path):
    store = ParquetStore(tmp_path)
    df = make_ohlcv(n=100, seed=6)
    store.save(df, "klines", "PAXGUSDT", "1h")
    loaded = store.load("klines", "PAXGUSDT", "1h")
    assert len(loaded) == 100
    assert store.last_timestamp("klines", "PAXGUSDT", "1h") == df.index[-1]

    # upsert overlapping + new rows -> dedup, keep latest
    more = make_ohlcv(n=150, seed=6)
    merged = store.upsert(more.iloc[50:], "klines", "PAXGUSDT", "1h")
    assert len(merged) == 150
    assert not merged.index.duplicated().any()


def test_alerter_disabled_without_credentials():
    a = TelegramAlerter("", "")
    assert not a.enabled


def test_alert_format_contains_required_fields():
    sig = Signal(
        time=pd.Timestamp("2024-06-03 10:00", tz="UTC"), symbol="NATGASUSDT",
        direction=1, entry=2.85, stop=2.75, target=3.10,
        strategy="trend_follow", strength=0.8,
        reasons=["strong trend", "pullback resumed"],
    )
    scored = score_signal(sig, "normal_vol", [], orderflow=0.4, macro_effective=0.3)
    text = format_signal(scored, qty=120.5, regime_label="strong_trend|normal_vol",
                         macro_score=0.3, display_name="Natural Gas")
    for needle in ("LONG", "NATGASUSDT", "2.85", "2.75", "3.1", "R:R",
                   "Conviction", "Regime", "120.5", "strong trend", "invalidation"):
        assert needle in text, f"missing {needle} in alert"
