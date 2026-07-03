"""Order-flow features from Binance USDT-M futures public data.

Inputs are plain DataFrames so the same code runs in backtests (from the
parquet cache) and live (from the REST/WS clients in data/binance.py):

* klines with taker-buy volume  -> volume delta, CVD, delta divergence
* open interest history          -> OI delta, OI/price divergence
* funding rate history           -> funding z-score (crowding / carry)
* top-trader long/short ratio    -> positioning extreme flag
* forced liquidations (live WS)  -> liquidation cascade flag

Each feature is causal; z-scores use only trailing windows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _zscore(s: pd.Series, window: int) -> pd.Series:
    mean = s.rolling(window, min_periods=window // 2).mean()
    std = s.rolling(window, min_periods=window // 2).std()
    return (s - mean) / std.replace(0, np.nan)


def volume_delta(klines: pd.DataFrame) -> pd.Series:
    """Taker-buy minus taker-sell volume per bar (aggressor imbalance)."""
    if "taker_buy_volume" not in klines:
        raise KeyError("klines must include taker_buy_volume")
    return 2 * klines["taker_buy_volume"] - klines["volume"]


def cvd(klines: pd.DataFrame, window: int | None = None) -> pd.Series:
    """Cumulative volume delta; optionally rolling to avoid unbounded drift."""
    delta = volume_delta(klines)
    return delta.rolling(window).sum() if window else delta.cumsum()


def delta_divergence(klines: pd.DataFrame, window: int = 24) -> pd.Series:
    """+1 bullish divergence (price down, CVD up), -1 bearish, 0 none."""
    price_chg = klines["close"].pct_change(window)
    cvd_chg = cvd(klines, window)
    cvd_z = _zscore(cvd_chg, window * 10)
    out = np.zeros(len(klines))
    out[(price_chg < 0) & (cvd_z > 1.0)] = 1.0
    out[(price_chg > 0) & (cvd_z < -1.0)] = -1.0
    return pd.Series(out, index=klines.index)


def oi_features(oi: pd.DataFrame, close: pd.Series, window: int = 24) -> pd.DataFrame:
    """Open-interest change and its interaction with price direction.

    Rising OI with rising price = new longs (trend confirmation);
    falling OI with rising price = short covering (weaker continuation).
    """
    oi_aligned = oi["open_interest"].reindex(close.index).ffill()
    oi_chg = oi_aligned.pct_change(window)
    px_chg = close.pct_change(window)
    conf = np.sign(oi_chg) * np.sign(px_chg)  # +1 = flow confirms move
    return pd.DataFrame(
        {"oi_delta": oi_chg, "oi_z": _zscore(oi_aligned, window * 10), "oi_confirm": conf},
        index=close.index,
    )


def funding_zscore(funding: pd.DataFrame, index: pd.Index, window: int = 90) -> pd.Series:
    """Z-score of the funding rate over ~30 days of 8h prints.

    Extreme positive funding = crowded longs (fade/carry-short edge);
    extreme negative = crowded shorts. Documented in perp-futures carry
    literature (see RESEARCH.md).
    """
    f = funding.set_index("funding_time")["funding_rate"] if "funding_time" in funding else funding["funding_rate"]
    z = _zscore(f, window)
    return z.reindex(index, method="ffill")


def long_short_extreme(ls_ratio: pd.DataFrame, index: pd.Index, window: int = 120) -> pd.Series:
    """Positioning z-score of top-trader long/short account ratio."""
    r = ls_ratio.set_index("timestamp")["long_short_ratio"] if "timestamp" in ls_ratio else ls_ratio["long_short_ratio"]
    return _zscore(np.log(r), window).reindex(index, method="ffill")


def liquidation_cascade(liqs: pd.DataFrame, index: pd.Index, window_bars: int = 4, z_thresh: float = 3.0) -> pd.Series:
    """Flag bars whose liquidation notional is a >z_thresh sigma event.

    Cascades mark forced-flow exhaustion; used by the regime engine
    (panic/capitulation) and as a mean-reversion precondition.
    Sign: +1 = short liquidations dominate (up-cascade), -1 = long.
    """
    if liqs.empty:
        return pd.Series(0.0, index=index)
    liqs = liqs.copy()
    liqs["signed"] = np.where(liqs["side"] == "SELL", -liqs["notional"], liqs["notional"])
    per_bar = liqs.set_index("timestamp")["signed"].resample(_infer_freq(index)).sum().reindex(index).fillna(0.0)
    magnitude = per_bar.abs().rolling(window_bars).sum()
    z = _zscore(magnitude, 24 * 14)
    out = np.where(z > z_thresh, np.sign(per_bar.rolling(window_bars).sum()), 0.0)
    return pd.Series(out, index=index)


def _infer_freq(index: pd.Index) -> str:
    if isinstance(index, pd.DatetimeIndex) and len(index) > 2:
        delta = index[1] - index[0]
        return pd.tseries.frequencies.to_offset(delta).freqstr
    return "1h"


def orderflow_score(
    klines: pd.DataFrame,
    oi: pd.DataFrame | None = None,
    funding: pd.DataFrame | None = None,
    ls_ratio: pd.DataFrame | None = None,
    direction: int = 1,
) -> pd.Series:
    """Composite order-flow alignment score in [-1, 1] for a given direction.

    Components are equal-weighted among those available; missing feeds
    shrink the score toward 0 rather than fabricating alignment.
    """
    parts: list[pd.Series] = []
    dd = delta_divergence(klines)
    delta_z = _zscore(volume_delta(klines).rolling(6).sum(), 24 * 10)
    parts.append((direction * delta_z).clip(-1, 1).fillna(0.0) * 0.5 + (direction * dd) * 0.5)
    if oi is not None and not oi.empty:
        oif = oi_features(oi, klines["close"])
        parts.append(oif["oi_confirm"].fillna(0.0) * np.sign(direction * klines["close"].pct_change(24)).fillna(0.0))
    if funding is not None and not funding.empty:
        fz = funding_zscore(funding, klines.index)
        # crowded positioning against our direction is a tailwind
        parts.append((-direction * fz / 2).clip(-1, 1).fillna(0.0))
    if ls_ratio is not None and not ls_ratio.empty:
        lz = long_short_extreme(ls_ratio, klines.index)
        parts.append((-direction * lz / 2).clip(-1, 1).fillna(0.0))
    return sum(parts) / len(parts)
