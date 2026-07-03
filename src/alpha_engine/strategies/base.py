"""Strategy contract.

A strategy produces *candidate* signals from bar data + features. It never
sizes positions, never sends alerts, and never sees macro/orderflow scores;
those belong to the ensemble and risk layers. Candidates carry the
strategy's own edge estimate so the ensemble can weigh them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Signal:
    time: pd.Timestamp
    symbol: str
    direction: int  # +1 long, -1 short
    entry: float  # reference price (next-bar market entry assumed)
    stop: float
    target: float
    strategy: str
    strength: float  # strategy-local edge score in [0, 1]
    reasons: list[str] = field(default_factory=list)

    @property
    def risk(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def rr(self) -> float:
        return abs(self.target - self.entry) / self.risk if self.risk > 0 else 0.0


class Strategy(ABC):
    """Subclasses declare the regimes they may trade in; the router enforces it."""

    name: str = "base"
    allowed_trend: set[str] = set()
    allowed_vol: set[str] = {"low_vol", "normal_vol", "high_vol"}
    blocked_overlays: set[str] = {"news_driven"}

    def __init__(self, **params: float):
        self.params = params

    def regime_ok(self, trend: str, vol: str, overlay: str) -> bool:
        if self.allowed_trend and trend not in self.allowed_trend:
            return False
        if vol not in self.allowed_vol:
            return False
        if overlay in self.blocked_overlays:
            return False
        return True

    @abstractmethod
    def generate(
        self,
        symbol: str,
        df: pd.DataFrame,
        features: pd.DataFrame,
        regimes: pd.DataFrame,
        i: int,
        context: dict | None = None,
    ) -> Signal | None:
        """Evaluate bar i (using data up to and including i). Return a
        candidate signal to be executed at bar i+1's open, or None."""
