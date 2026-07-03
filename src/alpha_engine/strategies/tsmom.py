"""Time-series momentum / trend continuation.

Evidence base (docs/RESEARCH.md): time-series momentum is the most robust
documented commodity anomaly (Moskowitz, Ooi & Pedersen 2012; Miffre &
Rallis 2007 for commodity futures specifically; a century of evidence in
Hurst, Ooi & Pedersen 2017). We trade pullback-continuation inside an
established trend rather than fresh 52-week breakouts, which cuts entry
slippage and improves the R:R of each trade at the cost of missing some
trend births — the right trade-off for a 1-2 trades/day mandate.

Entry: strong-trend regime, multi-horizon momentum agreement, price pulls
back to the adaptive mean (KAMA ± 0.5 ATR) and closes back in the trend
direction. Stop: 2 ATR beyond the pullback extreme. Target: 3 ATR
(vol-scaled measured move).
"""

from __future__ import annotations

import pandas as pd

from .base import Signal, Strategy


class TrendFollow(Strategy):
    name = "trend_follow"
    allowed_trend = {"strong_trend"}
    allowed_vol = {"low_vol", "normal_vol", "high_vol"}
    blocked_overlays = {"news_driven", "panic", "capitulation"}

    def __init__(self, atr_stop_mult: float = 2.0, atr_target_mult: float = 3.5,
                 pullback_atr: float = 0.5, **params: float):
        super().__init__(**params)
        self.atr_stop_mult = atr_stop_mult
        self.atr_target_mult = atr_target_mult
        self.pullback_atr = pullback_atr

    def generate(self, symbol, df, features, regimes, i, context=None):
        if i < 1:
            return None
        r = regimes.iloc[i]
        if not self.regime_ok(r["trend"], r["vol"], r["overlay"]):
            return None
        direction = int(r["trend_direction"])
        if direction == 0:
            return None

        f = features.iloc[i]
        f_prev = features.iloc[i - 1]
        bar = df.iloc[i]
        atr = f["atr"]
        if not (atr > 0):
            return None

        # multi-horizon momentum must agree with the trend direction
        if not (f["mom_fast"] * direction > 0 and f["mom_slow"] * direction > 0):
            return None

        # pullback to adaptive mean then resumption close
        kama = f["kama"]
        if pd.isna(kama):
            return None
        if direction > 0:
            touched = df["low"].iloc[i - 1] <= f_prev["kama"] + self.pullback_atr * atr
            resumed = bar["close"] > bar["open"] and bar["close"] > kama
            extreme = min(df["low"].iloc[i - 1], bar["low"])
        else:
            touched = df["high"].iloc[i - 1] >= f_prev["kama"] - self.pullback_atr * atr
            resumed = bar["close"] < bar["open"] and bar["close"] < kama
            extreme = max(df["high"].iloc[i - 1], bar["high"])
        if not (touched and resumed):
            return None

        entry = float(bar["close"])
        stop = float(extreme - direction * self.atr_stop_mult * atr)
        target = float(entry + direction * self.atr_target_mult * atr)

        # strength: trend quality (ER) blended with ADX headroom
        strength = float(min(1.0, 0.6 * f["er"] / 0.5 + 0.4 * min(f["adx"], 50) / 50))
        return Signal(
            time=df.index[i], symbol=symbol, direction=direction, entry=entry,
            stop=stop, target=target, strategy=self.name, strength=strength,
            reasons=[
                f"strong trend ({'up' if direction > 0 else 'down'}), ADX {f['adx']:.0f}, ER {f['er']:.2f}",
                "pullback to KAMA resumed with momentum agreement (24h & 10d)",
            ],
        )
