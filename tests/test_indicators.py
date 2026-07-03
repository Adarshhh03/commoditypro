"""Indicator correctness: known values, causality, edge cases."""

import numpy as np
import pandas as pd
import pytest

from alpha_engine.features import indicators as ta
from alpha_engine.testing import make_ohlcv


@pytest.fixture(scope="module")
def df():
    return make_ohlcv(n=2000, seed=1)


def test_atr_positive_and_scaled(df):
    a = ta.atr(df)
    valid = a.dropna()
    assert (valid > 0).all()
    # ATR must be commensurate with typical bar range
    typical_range = (df["high"] - df["low"]).median()
    assert 0.2 * typical_range < valid.median() < 5 * typical_range


def test_rsi_bounds(df):
    r = ta.rsi(df["close"], 14).dropna()
    assert r.between(0, 100).all()
    # constant series -> no losses -> RSI saturates high
    flat = pd.Series(np.linspace(100, 110, 100))
    assert ta.rsi(flat, 14).dropna().iloc[-1] > 99


def test_adx_bounds(df):
    a = ta.adx(df).dropna()
    assert a.between(0, 100).all()


def test_kama_tracks_price(df):
    k = ta.kama(df["close"]).dropna()
    # KAMA stays within the price envelope over its span
    assert (k > df["close"].min() * 0.9).all()
    assert (k < df["close"].max() * 1.1).all()


def test_efficiency_ratio_extremes():
    # perfectly trending series -> ER ~ 1
    trend = pd.Series(np.arange(100, 200, dtype=float))
    assert ta.efficiency_ratio(trend, 20).dropna().iloc[-1] == pytest.approx(1.0)
    # perfect oscillation -> ER ~ 0
    osc = pd.Series([100.0, 101.0] * 50)
    assert ta.efficiency_ratio(osc, 20).dropna().iloc[-1] < 0.1


def test_donchian_is_shifted(df):
    """Channel at bar t must exclude bar t itself (no self-referencing breakouts)."""
    dc = ta.donchian(df, 55)
    breaks = df["close"] > dc["upper"]
    assert breaks.sum() > 0  # breakouts are representable at all


def test_causality_all_features(df):
    """Truncating the input must not change past feature values (no lookahead)."""
    full = ta.feature_frame(df)
    cut = ta.feature_frame(df.iloc[:-50])
    common = cut.index
    for col in ["atr", "adx", "rsi14", "kama", "er", "dc_upper", "bb_z", "rel_vol"]:
        a = full.loc[common, col].dropna()
        b = cut[col].dropna()
        joined = a.align(b, join="inner")
        assert np.allclose(joined[0], joined[1], equal_nan=True), f"lookahead in {col}"


def test_session_vwap_resets_daily(df):
    v = ta.session_vwap(df).dropna()
    # first bar of each day: vwap equals that bar's typical price
    first_bars = df.groupby(df.index.normalize()).head(1).index[1:]
    typical = (df["high"] + df["low"] + df["close"]) / 3
    assert np.allclose(v.loc[first_bars], typical.loc[first_bars])
