"""Order-flow features and the ML meta-filter's containment guarantees."""

import numpy as np
import pandas as pd
import pytest

from alpha_engine.features.orderflow import (
    cvd,
    delta_divergence,
    funding_zscore,
    oi_features,
    orderflow_score,
    volume_delta,
)
from alpha_engine.ml.meta_filter import (
    MetaFilter,
    compare_to_baseline,
    featurize,
    purged_walkforward_auc,
)
from alpha_engine.testing import make_ohlcv


@pytest.fixture(scope="module")
def klines():
    return make_ohlcv(n=3000, seed=9)


def test_volume_delta_identity(klines):
    d = volume_delta(klines)
    sells = klines["volume"] - klines["taker_buy_volume"]
    assert np.allclose(d, klines["taker_buy_volume"] - sells)


def test_cvd_monotone_when_buyers_dominate():
    df = make_ohlcv(n=100, seed=2)
    df["taker_buy_volume"] = df["volume"] * 0.9
    assert cvd(df).is_monotonic_increasing


def test_delta_divergence_values(klines):
    dd = delta_divergence(klines)
    assert set(np.unique(dd)) <= {-1.0, 0.0, 1.0}


def test_oi_confirmation_sign(klines):
    idx = klines.index
    oi = pd.DataFrame({"open_interest": np.linspace(1000, 2000, len(idx))}, index=idx)
    f = oi_features(oi, klines["close"])
    # rising OI: confirmation sign must equal the sign of the price change
    px = klines["close"].pct_change(24)
    valid = f["oi_confirm"].notna() & (px != 0) & px.notna()
    assert (f.loc[valid, "oi_confirm"] == np.sign(px[valid])).mean() > 0.95


def test_funding_zscore_flags_extremes(klines):
    times = pd.date_range(end=klines.index[-1], periods=400, freq="8h", tz="UTC")
    rates = np.full(400, 0.0001)
    rates[-5:] = 0.003  # extreme positive funding at the end
    funding = pd.DataFrame({"funding_time": times, "funding_rate": rates})
    z = funding_zscore(funding, klines.index)
    assert z.iloc[-1] > 2.0


def test_orderflow_score_bounded(klines):
    s = orderflow_score(klines, direction=1)
    valid = s.dropna()
    assert valid.between(-1, 1).all()


def test_orderflow_missing_feeds_neutral(klines):
    """Without OI/funding/LS data the score must shrink toward 0, not fake it."""
    s = orderflow_score(klines, direction=1).dropna()
    assert s.abs().mean() < 0.6


# --- ML meta-filter -----------------------------------------------------------


def test_meta_filter_pass_through_when_unfit():
    mf = MetaFilter()
    x = featurize({"strategy": 0.8, "htf": 0.7}, rr=2.0, strategy="trend_follow")
    veto, p = mf.veto(x)
    assert not veto and p == 1.0  # unfit filter can never block trades


def test_meta_filter_refuses_small_sample():
    mf = MetaFilter(min_train_samples=100)
    X = np.random.default_rng(0).random((40, len(featurize({}, 1.0, "x"))))
    y = np.random.default_rng(0).integers(0, 2, 40)
    assert mf.fit(X, y) is False
    assert mf.model is None


def test_meta_filter_learns_planted_signal():
    rng = np.random.default_rng(3)
    n = 600
    X = rng.random((n, 11))
    y = (X[:, 1] + 0.3 * rng.standard_normal(n) > 0.5).astype(int)  # htf drives wins
    mf = MetaFilter()
    assert mf.fit(X, y)
    hi = featurize({"htf": 0.95}, rr=2.0, strategy="trend_follow")
    lo = featurize({"htf": 0.05}, rr=2.0, strategy="trend_follow")
    assert mf.p_win(hi) > mf.p_win(lo)


def test_purged_auc_random_labels_near_half():
    rng = np.random.default_rng(4)
    X = rng.random((600, 11))
    y = rng.integers(0, 2, 600)
    auc = purged_walkforward_auc(X, y)
    assert 0.35 < auc < 0.65  # no discrimination on noise


def test_baseline_comparison_rejects_weak_model():
    assert compare_to_baseline(0.52) is False
    assert compare_to_baseline(float("nan")) is False
    assert compare_to_baseline(0.6) is True
