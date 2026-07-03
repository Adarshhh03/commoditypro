"""Funding-rate positioning fade (perp carry).

Evidence base: perpetual funding is paid by the crowded side; extreme
funding predicts short-horizon reversal of the crowded direction and pays
carry while positioned against it (documented in the perp-futures basis /
crypto-carry literature, see docs/RESEARCH.md). On commodity proxies the
funding tail events are rarer but sharper — this module trades only
multi-sigma extremes and requires the fade to not fight a strong trend.

Entry: funding z-score beyond ±2.5 while trend regime is not strong
against the fade. Stop: 2 ATR. Target: 2.5 ATR (carry accrues meanwhile).
"""

from __future__ import annotations

import pandas as pd

from ..features.orderflow import funding_zscore
from .base import Signal, Strategy


class FundingFade(Strategy):
    name = "funding_fade"
    allowed_trend = {"range", "weak_trend"}
    allowed_vol = {"low_vol", "normal_vol", "high_vol"}
    blocked_overlays = {"news_driven", "panic"}

    def __init__(self, z_threshold: float = 2.5, atr_stop_mult: float = 2.0,
                 atr_target_mult: float = 2.5, **params: float):
        super().__init__(**params)
        self.z_threshold = z_threshold
        self.atr_stop_mult = atr_stop_mult
        self.atr_target_mult = atr_target_mult

    def generate(self, symbol, df, features, regimes, i, context=None):
        context = context or {}
        funding: pd.DataFrame | None = context.get("funding")
        if funding is None or funding.empty:
            return None
        r = regimes.iloc[i]
        if not self.regime_ok(r["trend"], r["vol"], r["overlay"]):
            return None

        fz_series: pd.Series = context.get("funding_z")  # cached by router
        if fz_series is None:
            fz_series = funding_zscore(funding, df.index)
        fz = float(fz_series.iloc[i]) if pd.notna(fz_series.iloc[i]) else 0.0
        if abs(fz) < self.z_threshold:
            return None

        direction = -1 if fz > 0 else 1  # fade the crowded side
        # never fade into a strong trend in the crowded direction
        if int(r["trend_direction"]) == -direction and r["trend"] != "range":
            return None

        f = features.iloc[i]
        bar = df.iloc[i]
        atr = f["atr"]
        if not (atr > 0):
            return None
        entry = float(bar["close"])
        stop = float(entry - direction * self.atr_stop_mult * atr)
        target = float(entry + direction * self.atr_target_mult * atr)

        strength = float(min(1.0, (abs(fz) - self.z_threshold) / 2 + 0.5))
        return Signal(
            time=df.index[i], symbol=symbol, direction=direction, entry=entry,
            stop=stop, target=target, strategy=self.name, strength=strength,
            reasons=[
                f"funding z-score {fz:+.1f} — {'longs' if fz > 0 else 'shorts'} crowded; fading with carry tailwind",
            ],
        )
