"""Core technical features.

All functions are pure, vectorized, and causal: the value at index t uses
only data up to and including bar t. The backtest engine additionally
shifts signals by one bar before execution, so no fill can ever depend on
information from its own bar.

Only indicators that survived the feature-redundancy analysis in
docs/RESEARCH.md are kept. Highly collinear variants (e.g. multiple
oscillators measuring the same short-horizon reversal) were dropped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Volatility
# --------------------------------------------------------------------------


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder-smoothed average true range."""
    return true_range(df).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def realized_vol(close: pd.Series, period: int = 20, periods_per_year: int = 24 * 365) -> pd.Series:
    """Annualized close-to-close realized volatility."""
    rets = np.log(close / close.shift(1))
    return rets.rolling(period).std() * np.sqrt(periods_per_year)


def vol_percentile(close: pd.Series, period: int = 20, lookback: int = 252 * 24) -> pd.Series:
    """Rolling percentile rank of realized vol within its own history [0, 1]."""
    rv = realized_vol(close, period)
    return rv.rolling(lookback, min_periods=lookback // 4).rank(pct=True)


# --------------------------------------------------------------------------
# Trend
# --------------------------------------------------------------------------


def ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, min_periods=period, adjust=False).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average directional index (Wilder)."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr_s = true_range(df).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / tr_s
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / tr_s
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def kama(close: pd.Series, er_period: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    """Kaufman adaptive moving average: fast in trends, slow in chop."""
    change = (close - close.shift(er_period)).abs()
    volatility = close.diff().abs().rolling(er_period).sum()
    er = (change / volatility.replace(0, np.nan)).fillna(0.0)
    sc = (er * (2 / (fast + 1) - 2 / (slow + 1)) + 2 / (slow + 1)) ** 2

    values = np.full(len(close), np.nan)
    c = close.to_numpy(dtype=float)
    s = sc.to_numpy(dtype=float)
    start = er_period
    if len(close) <= start:
        return pd.Series(values, index=close.index)
    values[start] = c[start]
    for i in range(start + 1, len(c)):
        values[i] = values[i - 1] + s[i] * (c[i] - values[i - 1])
    return pd.Series(values, index=close.index)


def efficiency_ratio(close: pd.Series, period: int = 20) -> pd.Series:
    """Kaufman efficiency ratio in [0, 1]; ~1 = clean trend, ~0 = noise.

    Doubles as a cheap Hurst-style trendiness proxy without the estimation
    noise of rolling-window Hurst exponents on short samples.
    """
    change = (close - close.shift(period)).abs()
    path = close.diff().abs().rolling(period).sum()
    return (change / path.replace(0, np.nan)).clip(0, 1)


def donchian(df: pd.DataFrame, period: int = 55) -> pd.DataFrame:
    """Rolling channel of *prior* bars (shifted so bar t sees only t-1 back)."""
    upper = df["high"].rolling(period).max().shift(1)
    lower = df["low"].rolling(period).min().shift(1)
    return pd.DataFrame({"upper": upper, "lower": lower, "mid": (upper + lower) / 2})


def tsmom_signal(close: pd.Series, lookback: int) -> pd.Series:
    """Time-series momentum sign over `lookback` bars (Moskowitz/Ooi/Pedersen)."""
    return np.sign(close.pct_change(lookback)).fillna(0.0)


# --------------------------------------------------------------------------
# Mean reversion / bands
# --------------------------------------------------------------------------


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.mask(loss.eq(0) & gain.gt(0), 100.0)  # pure gains
    out = out.mask(loss.eq(0) & gain.eq(0), 50.0)  # no movement
    return out.where(gain.notna(), np.nan)


def bollinger(close: pd.Series, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    return pd.DataFrame(
        {
            "mid": mid,
            "upper": mid + num_std * std,
            "lower": mid - num_std * std,
            "bandwidth": (2 * num_std * std) / mid,
            "zscore": (close - mid) / std.replace(0, np.nan),
        }
    )


def keltner(df: pd.DataFrame, period: int = 20, atr_mult: float = 1.5) -> pd.DataFrame:
    mid = ema(df["close"], period)
    rng = atr(df, period)
    return pd.DataFrame({"mid": mid, "upper": mid + atr_mult * rng, "lower": mid - atr_mult * rng})


def compression(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Squeeze flag: Bollinger bands inside Keltner channel (TTM squeeze).

    Compression precedes expansion; used by the regime engine and the
    breakout strategy as a precondition, not as a directional signal.
    """
    bb = bollinger(df["close"], period)
    kc = keltner(df, period)
    return (bb["upper"] < kc["upper"]) & (bb["lower"] > kc["lower"])


# --------------------------------------------------------------------------
# Volume / VWAP
# --------------------------------------------------------------------------


def relative_volume(volume: pd.Series, period: int = 20) -> pd.Series:
    return volume / volume.rolling(period).mean().replace(0, np.nan)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """VWAP anchored to each UTC day (24/7 market convention)."""
    typical = (df["high"] + df["low"] + df["close"]) / 3
    pv = typical * df["volume"]
    day = df.index.normalize() if isinstance(df.index, pd.DatetimeIndex) else pd.Series(0, index=df.index)
    cum_pv = pv.groupby(day).cumsum()
    cum_v = df["volume"].groupby(day).cumsum()
    return cum_pv / cum_v.replace(0, np.nan)


def anchored_vwap(df: pd.DataFrame, anchor: pd.Timestamp) -> pd.Series:
    sub = df.loc[df.index >= anchor]
    typical = (sub["high"] + sub["low"] + sub["close"]) / 3
    out = (typical * sub["volume"]).cumsum() / sub["volume"].cumsum().replace(0, np.nan)
    return out.reindex(df.index)


# --------------------------------------------------------------------------
# Composite feature frame
# --------------------------------------------------------------------------


def feature_frame(df: pd.DataFrame, periods_per_year: int = 24 * 365) -> pd.DataFrame:
    """Compute the non-redundant feature set used by strategies and regimes."""
    out = pd.DataFrame(index=df.index)
    out["atr"] = atr(df)
    out["atr_pct"] = out["atr"] / df["close"]
    out["adx"] = adx(df)
    out["rsi2"] = rsi(df["close"], 2)
    out["rsi14"] = rsi(df["close"], 14)
    out["kama"] = kama(df["close"])
    out["er"] = efficiency_ratio(df["close"])
    out["ema_fast"] = ema(df["close"], 20)
    out["ema_slow"] = ema(df["close"], 100)
    out["rv"] = realized_vol(df["close"], 20, periods_per_year)
    out["vol_pctile"] = vol_percentile(df["close"], 20)
    bb = bollinger(df["close"])
    out["bb_z"] = bb["zscore"]
    out["bb_bw"] = bb["bandwidth"]
    out["squeeze"] = compression(df).astype(float)
    out["rel_vol"] = relative_volume(df["volume"])
    dc = donchian(df)
    out["dc_upper"] = dc["upper"]
    out["dc_lower"] = dc["lower"]
    out["mom_fast"] = df["close"].pct_change(24)
    out["mom_slow"] = df["close"].pct_change(24 * 10)
    return out
