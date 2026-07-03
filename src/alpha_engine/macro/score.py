"""Macro scoring engine.

Converts a small set of *documented* macro drivers into a per-instrument
score in [-1, +1] (positive = macro tailwind for longs).

Driver selection follows the research summarized in docs/RESEARCH.md:

* gold/silver : 10y real yield level+trend (TIPS, FRED DFII10) and the broad
  dollar (DTWEXBGS). The real-yield/gold relationship is the single most
  robust macro anchor for precious metals.
* crude       : EIA crude inventory surprises (weekly stocks vs 5y seasonal
  norm), dollar, and a global risk proxy.
* natgas      : EIA storage surprise vs 5y seasonal norm and degree-day
  anomalies (weather feed optional).

The engine never fabricates a view: any driver whose data is missing or
stale contributes 0 and reduces the score's `coverage`. Signal gating uses
score * coverage, so a thin macro picture cannot manufacture conviction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..instruments import Instrument

STALE_AFTER_DAYS = 10.0


@dataclass
class MacroInputs:
    """Latest observations of each macro series (None = unavailable)."""

    real_yield_10y: pd.Series | None = None  # FRED DFII10, daily, %
    dollar_index: pd.Series | None = None  # FRED DTWEXBGS, daily
    risk_proxy: pd.Series | None = None  # e.g. equity index or BTC (risk-on proxy)
    energy_inventory_surprise: dict[str, float] = field(default_factory=dict)
    # commodity -> latest surprise in standard deviations vs 5y seasonal norm
    degree_day_anomaly: float | None = None  # HDD+CDD anomaly z-score (natgas)


def _trend_score(series: pd.Series | None, invert: bool, now: pd.Timestamp, span: int = 20) -> float | None:
    """Score a macro series by level-vs-trend: z of last value against its
    own 6-month distribution, blended with 20-day momentum sign."""
    if series is None or len(series.dropna()) < 60:
        return None
    s = series.dropna()
    if isinstance(s.index, pd.DatetimeIndex) and (now - s.index[-1]).days > STALE_AFTER_DAYS:
        return None  # stale data must not drive positioning
    window = s.iloc[-126:]
    z = (window.iloc[-1] - window.mean()) / (window.std() or np.nan)
    mom = np.sign(s.iloc[-1] - s.ewm(span=span).mean().iloc[-1])
    raw = float(np.clip(0.6 * np.tanh(z) + 0.4 * mom, -1, 1))
    return -raw if invert else raw


@dataclass
class MacroScore:
    score: float  # [-1, 1], sign = tailwind direction for longs
    coverage: float  # [0, 1], fraction of drivers with live data
    components: dict[str, float]

    @property
    def effective(self) -> float:
        return self.score * self.coverage


def score_instrument(instrument: Instrument, inputs: MacroInputs, now: pd.Timestamp) -> MacroScore:
    betas = instrument.macro_betas
    components: dict[str, float] = {}
    total_weight = 0.0
    live_weight = 0.0
    acc = 0.0

    def add(name: str, weight: float, value: float | None) -> None:
        nonlocal total_weight, live_weight, acc
        total_weight += abs(weight)
        if value is None:
            return
        live_weight += abs(weight)
        contribution = float(np.clip(weight * value, -abs(weight), abs(weight)))
        components[name] = contribution
        acc += contribution

    if "real_yield" in betas:
        # rising real yields are a headwind where beta < 0 → invert=False and
        # let the beta sign do the work
        add("real_yield", betas["real_yield"], _trend_score(inputs.real_yield_10y, invert=False, now=now))
    if "dollar" in betas:
        add("dollar", betas["dollar"], _trend_score(inputs.dollar_index, invert=False, now=now))
    if "risk_on" in betas:
        add("risk_on", betas["risk_on"], _trend_score(inputs.risk_proxy, invert=False, now=now))
    if "energy_inventory" in betas:
        surprise = inputs.energy_inventory_surprise.get(instrument.commodity.value)
        val = float(np.clip(surprise / 2, -1, 1)) if surprise is not None else None
        add("inventory_surprise", betas["energy_inventory"], val)
    if instrument.commodity.value == "natgas" and inputs.degree_day_anomaly is not None:
        # colder/hotter than normal (positive anomaly) is bullish demand
        add("degree_days", 0.5, float(np.clip(inputs.degree_day_anomaly / 2, -1, 1)))

    if total_weight == 0:
        return MacroScore(0.0, 0.0, {})
    norm = acc / live_weight if live_weight > 0 else 0.0
    return MacroScore(
        score=float(np.clip(norm, -1, 1)),
        coverage=live_weight / total_weight,
        components=components,
    )


def seasonal_bias(instrument: Instrument, when: pd.Timestamp) -> int:
    """+1/-1/0 monthly seasonal tilt. Used only as a mild score adjustment,
    never as a standalone entry (seasonals decay and are regime-dependent)."""
    m = when.month
    if m in instrument.seasonal_long_months:
        return 1
    if m in instrument.seasonal_short_months:
        return -1
    return 0
