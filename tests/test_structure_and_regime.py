"""Structure detection and regime classification."""

import numpy as np
import pandas as pd

from alpha_engine.features.structure import failed_breakout, structure_state, swing_points
from alpha_engine.regime.classifier import Overlay, Trend, Vol, classify
from alpha_engine.testing import make_ohlcv


def test_swing_points_need_confirmation():
    df = make_ohlcv(n=500, seed=3)
    sw = swing_points(df)
    n_high = sw["swing_high"].notna().sum()
    n_low = sw["swing_low"].notna().sum()
    assert n_high > 5 and n_low > 5
    # last `right` bars can never contain confirmed swings
    assert sw["swing_high"].iloc[-5:].isna().all()


def test_structure_state_on_staircase():
    # monotonic rising staircase -> bullish structure eventually
    n = 400
    base = np.repeat(np.arange(n // 20), 20) * 2.0 + 100
    wiggle = np.tile(np.concatenate([np.linspace(0, 1, 10), np.linspace(1, 0, 10)]), n // 20)
    close = base + wiggle
    df = pd.DataFrame({
        "open": close, "high": close + 0.3, "low": close - 0.3, "close": close,
        "volume": np.ones(n) * 100, "taker_buy_volume": np.ones(n) * 50,
    }, index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"))
    state = structure_state(df)
    assert (state.iloc[-100:] >= 0).all()
    assert (state.iloc[-100:] == 1).any()


def test_failed_breakout_detection():
    n = 300
    close = np.full(n, 100.0)
    high = close + 1
    low = close - 1
    # bar 200 spikes above the range high, bar 201 closes back inside
    high[200] = 108.0
    close[200] = 104.0
    close[201] = 100.5
    df = pd.DataFrame({
        "open": np.r_[close[0], close[:-1]], "high": high, "low": low, "close": close,
        "volume": np.ones(n), "taker_buy_volume": np.ones(n) / 2,
    }, index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"))
    fb = failed_breakout(df, channel_period=55, confirm_bars=3)
    assert fb.iloc[201] == -1.0  # bearish sweep flagged after failure


def test_regime_classification_labels(ohlcv):
    regimes = classify(ohlcv)
    assert set(regimes["trend"].unique()) <= {t.value for t in Trend}
    assert set(regimes["vol"].unique()) <= {v.value for v in Vol}
    assert set(regimes["overlay"].unique()) <= {o.value for o in Overlay}
    # synthetic data alternates regimes; classifier must not be degenerate
    assert regimes["trend"].nunique() >= 2
    assert regimes["vol"].nunique() >= 2


def test_regime_causality(ohlcv):
    full = classify(ohlcv)
    cut = classify(ohlcv.iloc[:-100])
    common = cut.index[500:]  # skip warm-up
    assert (full.loc[common, "trend"] == cut.loc[common, "trend"]).mean() > 0.999
