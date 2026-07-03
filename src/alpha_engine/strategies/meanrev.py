"""Short-horizon panic reversion.

Evidence base: short-term reversal after liquidity shocks is well
documented (Nagel 2012 "Evaporating Liquidity"; short-horizon reversal in
futures after volatility spikes). In crypto-listed commodity proxies the
effect is amplified by leverage cascades: forced liquidations overshoot
fair value and revert. We only fade moves that show *exhaustion*, never
ongoing panics: capitulation overlay or a failed-breakout sweep plus deeply
oversold/overbought 2-period RSI in a non-trending regime.

Entry: capitulation/sweep + RSI(2) extreme, close confirming reversal.
Stop: beyond the exhaustion extreme. Target: reversion to the 20-bar mean.
"""

from __future__ import annotations

import pandas as pd

from ..features.structure import failed_breakout
from .base import Signal, Strategy


class PanicReversion(Strategy):
    name = "panic_reversion"
    allowed_trend = {"range", "weak_trend"}
    allowed_vol = {"normal_vol", "high_vol", "extreme_vol"}
    blocked_overlays = {"news_driven", "panic"}  # capitulation yes, ongoing panic no

    def __init__(self, rsi_low: float = 5.0, rsi_high: float = 95.0, atr_stop_mult: float = 1.5,
                 **params: float):
        super().__init__(**params)
        self.rsi_low = rsi_low
        self.rsi_high = rsi_high
        self.atr_stop_mult = atr_stop_mult

    def generate(self, symbol, df, features, regimes, i, context=None):
        r = regimes.iloc[i]
        if not self.regime_ok(r["trend"], r["vol"], r["overlay"]):
            return None

        f = features.iloc[i]
        bar = df.iloc[i]
        atr = f["atr"]
        if not (atr > 0):
            return None

        context = context or {}
        sweeps: pd.Series | None = context.get("failed_breakout")
        if sweeps is None:
            sweeps = failed_breakout(df.iloc[: i + 1]).iloc[-1:]
            sweep = float(sweeps.iloc[-1])
        else:
            sweep = float(sweeps.iloc[i])

        capitulation = r["overlay"] == "capitulation"
        mean = f["ema_fast"]
        if pd.isna(mean):
            return None

        direction = 0
        trigger = ""
        if (f["rsi2"] <= self.rsi_low) and (capitulation or sweep > 0) and bar["close"] > bar["open"]:
            direction = 1
            trigger = "capitulation flush" if capitulation else "failed breakdown (liquidity sweep)"
            extreme = float(df["low"].iloc[max(0, i - 3): i + 1].min())
        elif (f["rsi2"] >= self.rsi_high) and sweep < 0 and bar["close"] < bar["open"]:
            direction = -1
            trigger = "failed breakout (liquidity sweep)"
            extreme = float(df["high"].iloc[max(0, i - 3): i + 1].max())
        if direction == 0:
            return None

        entry = float(bar["close"])
        stop = float(extreme - direction * self.atr_stop_mult * atr * 0.5)
        target = float(mean)
        risk = abs(entry - stop)
        if risk <= 0 or (direction * (target - entry)) / risk < 1.0:
            return None

        # strength: depth of the RSI extreme + confirmation body size
        depth = (self.rsi_low - f["rsi2"]) / self.rsi_low if direction > 0 else (
            (f["rsi2"] - self.rsi_high) / (100 - self.rsi_high)
        )
        body = abs(bar["close"] - bar["open"]) / atr
        strength = float(min(1.0, 0.6 * max(depth, 0) + 0.4 * min(body, 1.0)))
        return Signal(
            time=df.index[i], symbol=symbol, direction=direction, entry=entry,
            stop=stop, target=target, strategy=self.name, strength=strength,
            reasons=[f"{trigger} with RSI(2) {f['rsi2']:.0f}", "reversal bar confirmed against exhaustion extreme"],
        )
