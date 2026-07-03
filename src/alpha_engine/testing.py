"""Deterministic synthetic market generator — FOR MACHINERY TESTS ONLY.

Used by the test suite and the validation harness to verify correctness
properties (no lookahead, conservative fills, risk limits, walk-forward
plumbing) on data with KNOWN structure. Synthetic results are never
performance claims; profitability validation must run on real Binance
history via scripts/download_data.py + scripts/run_validation.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_ohlcv(
    n: int = 5000,
    seed: int = 42,
    regime_len: int = 600,
    start: str = "2023-01-01",
    freq: str = "1h",
    s0: float = 100.0,
) -> pd.DataFrame:
    """Regime-switching series: alternating trend / range / high-vol blocks
    with volume that co-moves with |returns| and plausible taker imbalance."""
    rng = np.random.default_rng(seed)
    drift = np.zeros(n)
    vol = np.full(n, 0.004)
    k = 0
    while k < n:
        mode = rng.integers(0, 3)
        span = slice(k, min(k + regime_len, n))
        if mode == 0:  # trend
            drift[span] = rng.choice([-1, 1]) * 0.0006
            vol[span] = 0.004
        elif mode == 1:  # range
            drift[span] = 0.0
            vol[span] = 0.0025
        else:  # turbulence
            drift[span] = rng.choice([-1, 1]) * 0.0002
            vol[span] = 0.010
        k += regime_len
    rets = drift + vol * rng.standard_normal(n)
    close = s0 * np.exp(np.cumsum(rets))
    open_ = np.empty(n)
    open_[0] = s0
    open_[1:] = close[:-1]
    span_hl = np.abs(rng.standard_normal(n)) * vol * close
    high = np.maximum(open_, close) + span_hl
    low = np.minimum(open_, close) - span_hl
    base_vol = 1000 * (1 + 50 * np.abs(rets))
    volume = base_vol * rng.lognormal(0, 0.3, n)
    buy_frac = np.clip(0.5 + 20 * rets + 0.05 * rng.standard_normal(n), 0.05, 0.95)
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {
            "open": open_, "high": high, "low": low, "close": close,
            "volume": volume, "taker_buy_volume": volume * buy_frac,
            "trades": (volume / 10).astype(int),
        },
        index=idx,
    )


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "open": df["open"].resample(rule).first(),
        "high": df["high"].resample(rule).max(),
        "low": df["low"].resample(rule).min(),
        "close": df["close"].resample(rule).last(),
        "volume": df["volume"].resample(rule).sum(),
        "taker_buy_volume": df["taker_buy_volume"].resample(rule).sum(),
        "trades": df["trades"].resample(rule).sum(),
    })
    return out.dropna()
