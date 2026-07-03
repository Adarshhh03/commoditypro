"""Trade lifecycle analytics: excursion profiles from bar data.

Computed strictly from bars between entry and exit (inclusive), so the
same function serves backtest post-processing and live paper tracking:

* MFE / MAE in price, R and % terms
* time to first profit, time to MFE/MAE, time to ±1R
* per-bar drawdown/profit profile (for replay and forensics)
* efficiency: captured R / MFE R (how much of the available move we kept)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class Lifecycle:
    bars_held: int
    mfe: float  # max favorable excursion, price units
    mae: float  # max adverse excursion, price units (>= 0)
    mfe_r: float
    mae_r: float
    time_to_mfe_bars: int
    time_to_mae_bars: int
    time_to_first_profit_bars: int | None
    time_to_one_r_bars: int | None
    efficiency: float  # realized R / MFE R, in [0, inf); NaN if MFE == 0
    profile_r: list[float]  # per-bar close-to-entry excursion in R

    def to_dict(self) -> dict:
        return asdict(self)


def compute_lifecycle(
    bars: pd.DataFrame,
    direction: int,
    entry: float,
    initial_risk: float,
    realized_r: float,
) -> Lifecycle:
    """`bars` are the completed bars from entry bar through exit bar."""
    if initial_risk <= 0 or bars.empty:
        raise ValueError("initial_risk must be > 0 and bars non-empty")
    d = direction
    fav = (bars["high"] - entry) * d if d > 0 else (entry - bars["low"])
    adv = (entry - bars["low"]) if d > 0 else (bars["high"] - entry)
    fav = fav.clip(lower=0.0)
    adv = adv.clip(lower=0.0)

    mfe = float(fav.max())
    mae = float(adv.max())
    mfe_i = int(np.argmax(fav.to_numpy()))
    mae_i = int(np.argmax(adv.to_numpy()))

    close_exc_r = ((bars["close"] - entry) * d / initial_risk).astype(float)
    first_profit = next((k for k, v in enumerate(close_exc_r) if v > 0), None)
    one_r_hit = next((k for k, v in enumerate(fav.to_numpy()) if v >= initial_risk), None)

    mfe_r = mfe / initial_risk
    return Lifecycle(
        bars_held=len(bars),
        mfe=mfe, mae=mae,
        mfe_r=mfe_r, mae_r=mae / initial_risk,
        time_to_mfe_bars=mfe_i, time_to_mae_bars=mae_i,
        time_to_first_profit_bars=first_profit,
        time_to_one_r_bars=one_r_hit,
        efficiency=float(realized_r / mfe_r) if mfe_r > 0 else float("nan"),
        profile_r=[round(float(v), 4) for v in close_exc_r],
    )


def enrich_trades(trades, data_by_symbol) -> dict[str, Lifecycle]:
    """Compute lifecycles for a list of backtest TradeRecords.

    Returns {f"{symbol}|{entry_time.isoformat()}": Lifecycle}. Initial risk
    per unit is inferred from pnl and r_multiple when available, falling
    back to the recorded entry/exit prices.
    """
    out: dict[str, Lifecycle] = {}
    for t in trades:
        df = data_by_symbol[t.symbol].df
        window = df.loc[(df.index >= t.entry_time) & (df.index <= t.exit_time)]
        if window.empty:
            continue
        if t.r_multiple != 0 and t.pnl != 0 and t.qty > 0:
            risk_amount = abs(t.pnl / t.r_multiple)
            unit_risk = risk_amount / t.qty
        else:
            unit_risk = abs(t.entry - t.exit) or (t.entry * 0.01)
        try:
            lc = compute_lifecycle(window, t.direction, t.entry, unit_risk, t.r_multiple)
        except ValueError:
            continue
        out[f"{t.symbol}|{t.entry_time.isoformat()}"] = lc
    return out
