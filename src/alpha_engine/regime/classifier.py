"""Market regime engine.

Two orthogonal axes are classified per bar, per instrument:

* trend axis   : STRONG_TREND / WEAK_TREND / RANGE  (ADX + efficiency ratio)
* volatility axis: LOW / NORMAL / HIGH / EXTREME     (realized-vol percentile)

plus event overlays that supersede the base label when active:

* COMPRESSION   : TTM squeeze on (bandwidth inside Keltner)
* EXPANSION     : squeeze released within last few bars
* PANIC         : extreme-vol down move with cascade-scale range
* CAPITULATION  : panic + failed-breakout reversal flag (forced-flow flush)
* NEWS_DRIVEN   : bar overlaps a scheduled inventory event window
* ACCUMULATION / DISTRIBUTION : range regime with persistent signed volume delta
* RISK_ON / RISK_OFF          : cross-asset overlay from macro engine

Every strategy declares the regimes it is allowed to trade in
(strategies/*.py). The router only activates a strategy when the current
regime is in its allowed set — this is the mechanism that keeps trade
frequency low and expectancy high.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from ..features import indicators as ta
from ..features.orderflow import volume_delta
from ..instruments import Instrument


class Trend(str, Enum):
    STRONG_TREND = "strong_trend"
    WEAK_TREND = "weak_trend"
    RANGE = "range"


class Vol(str, Enum):
    LOW = "low_vol"
    NORMAL = "normal_vol"
    HIGH = "high_vol"
    EXTREME = "extreme_vol"


class Overlay(str, Enum):
    NONE = "none"
    COMPRESSION = "compression"
    EXPANSION = "expansion"
    PANIC = "panic"
    CAPITULATION = "capitulation"
    NEWS_DRIVEN = "news_driven"
    ACCUMULATION = "accumulation"
    DISTRIBUTION = "distribution"


@dataclass(frozen=True)
class Regime:
    trend: Trend
    vol: Vol
    overlay: Overlay = Overlay.NONE
    trend_direction: int = 0  # +1 up, -1 down, 0 none

    @property
    def label(self) -> str:
        parts = [self.trend.value, self.vol.value]
        if self.overlay is not Overlay.NONE:
            parts.append(self.overlay.value)
        return "|".join(parts)


def classify(
    df: pd.DataFrame,
    features: pd.DataFrame | None = None,
    instrument: Instrument | None = None,
) -> pd.DataFrame:
    """Vectorized per-bar regime classification.

    Returns a frame with columns: trend, vol, overlay, trend_direction.
    """
    f = features if features is not None else ta.feature_frame(df)

    # --- trend axis -------------------------------------------------------
    adx = f["adx"]
    er = f["er"]
    trend = np.where(
        (adx >= 25) & (er >= 0.3),
        Trend.STRONG_TREND.value,
        np.where((adx >= 18) | (er >= 0.2), Trend.WEAK_TREND.value, Trend.RANGE.value),
    )
    direction = np.sign((f["ema_fast"] - f["ema_slow"]).to_numpy())
    direction = np.where(np.isnan(direction), 0, direction).astype(int)

    # --- volatility axis ----------------------------------------------------
    vp = f["vol_pctile"]
    vol = np.select(
        [vp <= 0.2, vp <= 0.8, vp <= 0.95],
        [Vol.LOW.value, Vol.NORMAL.value, Vol.HIGH.value],
        default=Vol.EXTREME.value,
    )
    vol = np.where(vp.isna(), Vol.NORMAL.value, vol)

    # --- overlays ------------------------------------------------------------
    overlay = np.full(len(df), Overlay.NONE.value, dtype=object)

    squeeze = f["squeeze"].astype(bool)
    released = (~squeeze) & squeeze.shift(1, fill_value=False)
    expansion = released.rolling(5, min_periods=1).max().astype(bool)
    overlay[expansion.to_numpy()] = Overlay.EXPANSION.value
    overlay[squeeze.to_numpy()] = Overlay.COMPRESSION.value

    # accumulation/distribution: range + persistent one-sided aggressor flow
    if "taker_buy_volume" in df:
        delta = volume_delta(df).rolling(48, min_periods=24).sum()
        delta_z = (delta - delta.rolling(480, min_periods=120).mean()) / delta.rolling(
            480, min_periods=120
        ).std().replace(0, np.nan)
        in_range = trend == Trend.RANGE.value
        overlay[np.asarray(in_range) & (delta_z > 1.5).to_numpy()] = Overlay.ACCUMULATION.value
        overlay[np.asarray(in_range) & (delta_z < -1.5).to_numpy()] = Overlay.DISTRIBUTION.value

    # panic / capitulation: extreme vol + outsized down bar(s)
    ret3 = df["close"].pct_change(3)
    atr_pct = f["atr_pct"]
    panic = (vol == Vol.EXTREME.value) & (ret3 < -4 * atr_pct).to_numpy()
    overlay[panic] = Overlay.PANIC.value
    rebound = (df["close"] > df["open"]) & (ta.rsi(df["close"], 2) < 25).shift(1, fill_value=False)
    overlay[panic & rebound.to_numpy()] = Overlay.CAPITULATION.value

    # scheduled inventory events (EIA reports) — news-driven window +/- 1h
    if instrument is not None and instrument.inventory_events and isinstance(df.index, pd.DatetimeIndex):
        for weekday, hour in instrument.inventory_events:
            mask = (df.index.weekday == weekday) & (df.index.hour >= hour - 1) & (df.index.hour <= hour + 1)
            overlay[np.asarray(mask)] = Overlay.NEWS_DRIVEN.value

    return pd.DataFrame(
        {"trend": trend, "vol": vol, "overlay": overlay, "trend_direction": direction},
        index=df.index,
    )


def regime_at(regimes: pd.DataFrame, i: int) -> Regime:
    row = regimes.iloc[i]
    return Regime(
        trend=Trend(row["trend"]),
        vol=Vol(row["vol"]),
        overlay=Overlay(row["overlay"]),
        trend_direction=int(row["trend_direction"]),
    )
