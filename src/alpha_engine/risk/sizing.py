"""Position sizing.

Base size = fixed-fractional risk (risk_per_trade_pct of equity at the
stop distance), then scaled down by:

* volatility targeting: shrink when instrument vol runs above the
  portfolio's annual vol target (Moreira & Muir 2017 show vol-managed
  sizing raises Sharpe);
* a capped Kelly overlay from the strategy's rolling live edge, never
  exceeding `kelly_cap` of full Kelly and never scaling *up* beyond the
  fixed-fractional base (Kelly estimates are noisy; we only let it cut).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SizingInputs:
    equity: float
    entry: float
    stop: float
    risk_per_trade_pct: float
    instrument_annual_vol: float  # realized, e.g. 0.45 = 45%
    annual_vol_target: float  # e.g. 0.12
    win_rate: float | None = None  # rolling strategy stats, if >= 30 trades
    avg_win_r: float | None = None
    avg_loss_r: float | None = None
    kelly_cap: float = 0.25
    # capital profile: hard notional band per trade. Preservation first —
    # the cap always binds; the floor only warns (we never size UP to it).
    max_notional_usd: float = 2000.0
    min_notional_usd: float = 1000.0


def kelly_fraction(win_rate: float, avg_win_r: float, avg_loss_r: float) -> float:
    """Kelly f* for asymmetric payoffs; returns 0 when edge <= 0."""
    if avg_loss_r <= 0 or avg_win_r <= 0:
        return 0.0
    b = avg_win_r / avg_loss_r
    f = win_rate - (1 - win_rate) / b
    return max(0.0, f)


def position_size(inp: SizingInputs) -> tuple[float, dict[str, float]]:
    """Return (quantity, diagnostics). Quantity in base units of the symbol."""
    risk_amount = inp.equity * inp.risk_per_trade_pct / 100
    stop_dist = abs(inp.entry - inp.stop)
    if stop_dist <= 0 or inp.entry <= 0:
        return 0.0, {"reason_zero": 1.0}
    base_qty = risk_amount / stop_dist

    # volatility targeting multiplier (cap at 1: never lever up on quiet vol)
    vol_mult = 1.0
    if inp.instrument_annual_vol > 0:
        vol_mult = min(1.0, inp.annual_vol_target / inp.instrument_annual_vol)

    # Kelly overlay: only applied when we have a meaningful sample
    kelly_mult = 1.0
    if inp.win_rate is not None and inp.avg_win_r and inp.avg_loss_r:
        f_star = kelly_fraction(inp.win_rate, inp.avg_win_r, inp.avg_loss_r)
        f_used = min(f_star * inp.kelly_cap, inp.risk_per_trade_pct / 100)
        # scale relative to the fixed-fractional risk; only allowed to cut
        kelly_mult = float(np.clip(f_used / (inp.risk_per_trade_pct / 100), 0.0, 1.0))

    qty = base_qty * vol_mult * kelly_mult

    # notional band: cap is a hard limit; a sub-floor size is allowed
    # (capital preservation beats hitting a notional target) but flagged.
    notional_mult = 1.0
    notional = qty * inp.entry
    if inp.max_notional_usd > 0 and notional > inp.max_notional_usd:
        notional_mult = inp.max_notional_usd / notional
        qty *= notional_mult
        notional = qty * inp.entry
    below_floor = float(inp.min_notional_usd > 0 and notional < inp.min_notional_usd)

    return qty, {
        "risk_amount": risk_amount, "base_qty": base_qty,
        "vol_mult": vol_mult, "kelly_mult": kelly_mult,
        "notional_mult": notional_mult, "notional_usd": notional,
        "below_notional_floor": below_floor,
    }
