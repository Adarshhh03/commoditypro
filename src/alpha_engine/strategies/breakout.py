"""Volatility-compression breakout.

Evidence base: range compression precedes expansion (volatility clustering,
Engle 1982); Donchian-style breakout systems carry a documented premium in
commodities but suffer many false starts. Conditioning the breakout on a
preceding TTM squeeze and above-average participation (relative volume)
filters the low-energy breaks that mean-revert. Failed-breakout logic is
handled by the exit engine (structure stop), not by hoping.

Entry: squeeze released within the last 5 bars (EXPANSION overlay), close
beyond the 55-bar Donchian channel with relative volume >= 1.5.
Stop: channel mid. Target: channel width projected from the break
(measured move).
"""

from __future__ import annotations

from .base import Signal, Strategy


class CompressionBreakout(Strategy):
    name = "compression_breakout"
    allowed_trend = set()  # any trend state; the squeeze is the precondition
    allowed_vol = {"low_vol", "normal_vol"}
    blocked_overlays = {"news_driven", "panic", "capitulation", "compression"}

    def __init__(self, min_rel_vol: float = 1.5, **params: float):
        super().__init__(**params)
        self.min_rel_vol = min_rel_vol

    def generate(self, symbol, df, features, regimes, i, context=None):
        r = regimes.iloc[i]
        if not self.regime_ok(r["trend"], r["vol"], r["overlay"]):
            return None
        if r["overlay"] != "expansion":
            return None

        f = features.iloc[i]
        bar = df.iloc[i]
        upper, lower = f["dc_upper"], f["dc_lower"]
        if not (upper > lower):
            return None
        if not (f["rel_vol"] >= self.min_rel_vol):
            return None

        width = upper - lower
        if bar["close"] > upper:
            direction = 1
            entry = float(bar["close"])
            stop = float((upper + lower) / 2)
            target = float(upper + width)
        elif bar["close"] < lower:
            direction = -1
            entry = float(bar["close"])
            stop = float((upper + lower) / 2)
            target = float(lower - width)
        else:
            return None

        risk = abs(entry - stop)
        if risk <= 0 or abs(target - entry) / risk < 1.2:
            return None

        # strength: participation + squeeze depth (narrower bands = more energy)
        bw = f["bb_bw"]
        strength = float(min(1.0, 0.5 * min(f["rel_vol"] / 3, 1.0) + 0.5 * (1 - min(bw / 0.1, 1.0))))
        return Signal(
            time=df.index[i], symbol=symbol, direction=direction, entry=entry,
            stop=stop, target=target, strategy=self.name, strength=strength,
            reasons=[
                "squeeze release breakout of 55-bar channel",
                f"relative volume {f['rel_vol']:.1f}x confirms participation",
            ],
        )
