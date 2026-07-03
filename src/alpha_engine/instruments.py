"""Instrument metadata for the traded universe.

Binance lists commodity proxies as USDT-margined contracts (or tokenized
spot such as PAXG). Each instrument carries the macro/seasonal drivers the
research (docs/RESEARCH.md) found to be economically meaningful, so the
macro engine can weight the right series per market.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Commodity(str, Enum):
    NATGAS = "natgas"
    CRUDE = "crude"
    GOLD = "gold"
    SILVER = "silver"


@dataclass(frozen=True)
class Instrument:
    symbol: str
    commodity: Commodity
    display: str
    tick_size: float
    # Macro sensitivities: sign of the historically documented relationship
    # between the driver and the commodity price. Used by macro/score.py.
    macro_betas: dict[str, float] = field(default_factory=dict)
    # Months (1-12) with documented positive seasonal pressure (see RESEARCH.md).
    seasonal_long_months: tuple[int, ...] = ()
    seasonal_short_months: tuple[int, ...] = ()
    # Scheduled inventory events (UTC weekday, hour) that spike volatility.
    inventory_events: tuple[tuple[int, int], ...] = ()


INSTRUMENTS: dict[str, Instrument] = {
    "NATGASUSDT": Instrument(
        symbol="NATGASUSDT",
        commodity=Commodity.NATGAS,
        display="Natural Gas",
        tick_size=0.001,
        macro_betas={"dollar": -0.3, "real_yield": -0.1, "energy_inventory": -1.0},
        # Injection-season weakness / pre-winter strength documented in EIA data.
        seasonal_long_months=(9, 10, 11),
        seasonal_short_months=(3, 4),
        # EIA weekly storage report: Thursday 14:30 UTC (15:30 DST-adjusted approx).
        inventory_events=((3, 14),),
    ),
    "WTIUSDT": Instrument(
        symbol="WTIUSDT",
        commodity=Commodity.CRUDE,
        display="WTI Crude",
        tick_size=0.01,
        macro_betas={"dollar": -0.5, "real_yield": -0.2, "energy_inventory": -1.0, "risk_on": 0.4},
        seasonal_long_months=(2, 3, 4),  # pre-driving-season builds
        seasonal_short_months=(9, 10),
        # EIA petroleum status report: Wednesday 14:30 UTC.
        inventory_events=((2, 14),),
    ),
    "PAXGUSDT": Instrument(
        symbol="PAXGUSDT",
        commodity=Commodity.GOLD,
        display="Gold (PAXG)",
        tick_size=0.01,
        macro_betas={"dollar": -0.8, "real_yield": -1.0, "risk_on": -0.3},
        seasonal_long_months=(1, 8, 9),  # documented Aug/Sep and January strength
        seasonal_short_months=(),
    ),
    "XAGUSDT": Instrument(
        symbol="XAGUSDT",
        commodity=Commodity.SILVER,
        display="Silver",
        tick_size=0.001,
        macro_betas={"dollar": -0.7, "real_yield": -0.8, "risk_on": 0.3},
        seasonal_long_months=(1, 7),
        seasonal_short_months=(),
    ),
}


def get_instrument(symbol: str) -> Instrument:
    if symbol in INSTRUMENTS:
        return INSTRUMENTS[symbol]
    raise KeyError(f"Unknown instrument {symbol}; add it to instruments.INSTRUMENTS")
