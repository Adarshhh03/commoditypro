"""Conviction ensemble and signal gating.

This is the quality throttle. A strategy candidate only becomes an
actionable signal when independent evidence lines up:

    conviction = 100 * Σ w_k * score_k        (scores in [0, 1] or [-1, 1])

with components: strategy edge, higher-timeframe alignment, order-flow
alignment, macro alignment (score × coverage), seasonal tilt, and a
volatility-acceptability term. Gates then enforce minimum conviction,
minimum expected R:R, a daily signal budget, and per-symbol cooldown.

Weights are fixed ex-ante from the research ranking of evidence strength
(trend/HTF > orderflow > macro > seasonal) — they are deliberately NOT
fit to backtest P&L, which would be curve fitting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .strategies.base import Signal

WEIGHTS = {
    "strategy": 0.35,
    "htf": 0.25,
    "orderflow": 0.15,
    "macro": 0.15,
    "seasonal": 0.05,
    "volatility": 0.05,
}


@dataclass
class ScoredSignal:
    signal: Signal
    conviction: float
    components: dict[str, float]
    vetoed: bool = False
    veto_reasons: list[str] = field(default_factory=list)


def htf_alignment(direction: int, htf_regimes: list[pd.Series]) -> float:
    """Fraction of higher timeframes whose trend agrees with the signal.

    Each element is the latest regime row (trend, trend_direction) of one
    higher timeframe. Disagreement of a strong HTF trend is a veto upstream.
    """
    if not htf_regimes:
        return 0.5  # neutral when no context available
    agree = 0.0
    for row in htf_regimes:
        d = int(row["trend_direction"])
        if d == direction:
            agree += 1.0 if row["trend"] == "strong_trend" else 0.75
        elif d == 0:
            agree += 0.5
    return agree / len(htf_regimes)


def vol_acceptability(vol_regime: str, strategy: str) -> float:
    """Reward normal vol; penalize extremes except for panic-reversion."""
    table = {
        "low_vol": 0.7, "normal_vol": 1.0, "high_vol": 0.6, "extreme_vol": 0.2,
    }
    if strategy == "panic_reversion":
        table = {"low_vol": 0.3, "normal_vol": 0.7, "high_vol": 1.0, "extreme_vol": 0.8}
    return table.get(vol_regime, 0.5)


def score_signal(
    sig: Signal,
    vol_regime: str,
    htf_regimes: list[pd.Series],
    orderflow: float = 0.0,
    macro_effective: float = 0.0,
    seasonal: int = 0,
    min_expected_rr: float = 1.8,
) -> ScoredSignal:
    d = sig.direction
    comp = {
        "strategy": float(np.clip(sig.strength, 0, 1)),
        "htf": htf_alignment(d, htf_regimes),
        "orderflow": float(np.clip((d * orderflow + 1) / 2, 0, 1)),
        "macro": float(np.clip((d * macro_effective + 1) / 2, 0, 1)),
        "seasonal": float(np.clip((d * seasonal + 1) / 2, 0, 1)),
        "volatility": vol_acceptability(vol_regime, sig.strategy),
    }
    conviction = 100 * sum(WEIGHTS[k] * v for k, v in comp.items())

    vetoes: list[str] = []
    # hard vetoes — no amount of other evidence overrides these
    for row in htf_regimes:
        if row["trend"] == "strong_trend" and int(row["trend_direction"]) == -d:
            vetoes.append("strong higher-timeframe trend against the signal")
            break
    if sig.rr < min_expected_rr and sig.strategy != "panic_reversion":
        vetoes.append(f"expected R:R {sig.rr:.2f} below minimum {min_expected_rr}")
    if sig.rr < 1.0:
        vetoes.append("expected R:R below 1.0")
    if d * macro_effective < -0.4:
        vetoes.append("macro environment strongly opposed")

    return ScoredSignal(
        signal=sig, conviction=conviction, components=comp,
        vetoed=bool(vetoes), veto_reasons=vetoes,
    )


@dataclass
class SignalBudget:
    """Daily signal budget + per-symbol cooldown (state is persisted live)."""

    max_per_day: int = 2
    cooldown_hours: float = 12.0
    _day: str = ""
    _count: int = 0
    _last_by_symbol: dict[str, pd.Timestamp] = field(default_factory=dict)

    def allow(self, sig: Signal) -> tuple[bool, str]:
        day = sig.time.strftime("%Y-%m-%d")
        if day != self._day:
            self._day = day
            self._count = 0
        if self._count >= self.max_per_day:
            return False, "daily signal budget exhausted"
        last = self._last_by_symbol.get(sig.symbol)
        if last is not None and (sig.time - last) < pd.Timedelta(hours=self.cooldown_hours):
            return False, f"{sig.symbol} in cooldown"
        return True, ""

    def commit(self, sig: Signal) -> None:
        self._count += 1
        self._last_by_symbol[sig.symbol] = sig.time

    def to_state(self) -> dict:
        return {
            "day": self._day, "count": self._count,
            "last_by_symbol": {k: v.isoformat() for k, v in self._last_by_symbol.items()},
        }

    @classmethod
    def from_state(cls, state: dict, **kwargs) -> "SignalBudget":
        obj = cls(**kwargs)
        obj._day = state.get("day", "")
        obj._count = int(state.get("count", 0))
        obj._last_by_symbol = {
            k: pd.Timestamp(v) for k, v in state.get("last_by_symbol", {}).items()
        }
        return obj


def select_best(scored: list[ScoredSignal], min_conviction: float) -> ScoredSignal | None:
    """Among concurrent candidates pick the single highest conviction one."""
    eligible = [s for s in scored if not s.vetoed and s.conviction >= min_conviction]
    if not eligible:
        return None
    return max(eligible, key=lambda s: s.conviction)
