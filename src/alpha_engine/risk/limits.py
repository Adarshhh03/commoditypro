"""Portfolio risk limits and circuit breakers.

Stateful guardrails checked before any new position:

* daily / weekly / monthly loss limits (percent of starting equity of the
  period) — breach halts new entries until the period rolls;
* max-drawdown circuit breaker — halts until manual reset;
* total open risk cap (sum of per-position risk to stop);
* correlated-exposure cap: gold/silver count as one bucket, natgas/crude
  as another — at most `max_correlated` positions per bucket;
* loss-streak cooldown: after N consecutive losers, no entries for H hours.

The same object runs in backtests and live (state serializable).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ..instruments import Commodity, get_instrument

CORRELATION_BUCKETS: dict[Commodity, str] = {
    Commodity.GOLD: "metals",
    Commodity.SILVER: "metals",
    Commodity.NATGAS: "energy",
    Commodity.CRUDE: "energy",
}


@dataclass
class RiskConfig:
    max_daily_loss_pct: float = 2.0
    max_weekly_loss_pct: float = 4.0
    max_monthly_loss_pct: float = 8.0
    max_drawdown_halt_pct: float = 12.0
    max_portfolio_risk_pct: float = 2.0
    max_correlated_positions: int = 2
    loss_streak_cooldown_after: int = 3
    loss_streak_cooldown_hours: float = 24.0


@dataclass
class RiskManager:
    config: RiskConfig
    equity: float
    peak_equity: float = field(init=False)
    day_start_equity: float = field(init=False)
    week_start_equity: float = field(init=False)
    month_start_equity: float = field(init=False)
    _period_day: str = ""
    _period_week: str = ""
    _period_month: str = ""
    consecutive_losses: int = 0
    cooldown_until: pd.Timestamp | None = None
    halted: bool = False
    halt_reason: str = ""

    def __post_init__(self):
        self.peak_equity = self.equity
        self.day_start_equity = self.equity
        self.week_start_equity = self.equity
        self.month_start_equity = self.equity

    # -- lifecycle -----------------------------------------------------------

    def on_time(self, now: pd.Timestamp) -> None:
        """Roll loss-limit periods."""
        day = now.strftime("%Y-%m-%d")
        week = f"{now.isocalendar().year}-W{now.isocalendar().week}"
        month = now.strftime("%Y-%m")
        if day != self._period_day:
            self._period_day = day
            self.day_start_equity = self.equity
        if week != self._period_week:
            self._period_week = week
            self.week_start_equity = self.equity
        if month != self._period_month:
            self._period_month = month
            self.month_start_equity = self.equity

    def on_trade_closed(self, pnl: float, now: pd.Timestamp) -> None:
        self.equity += pnl
        self.peak_equity = max(self.peak_equity, self.equity)
        if pnl < 0:
            self.consecutive_losses += 1
            if self.consecutive_losses >= self.config.loss_streak_cooldown_after:
                self.cooldown_until = now + pd.Timedelta(hours=self.config.loss_streak_cooldown_hours)
        else:
            self.consecutive_losses = 0
        dd_pct = 100 * (self.peak_equity - self.equity) / self.peak_equity
        if dd_pct >= self.config.max_drawdown_halt_pct:
            self.halted = True
            self.halt_reason = f"max drawdown circuit breaker ({dd_pct:.1f}%)"

    # -- pre-trade gate -----------------------------------------------------

    def can_open(
        self,
        symbol: str,
        risk_amount: float,
        open_positions: list,  # objects with .symbol and risk amount attrs
        open_risk_amounts: list[float],
        now: pd.Timestamp,
    ) -> tuple[bool, str]:
        self.on_time(now)
        if self.halted:
            return False, self.halt_reason
        if self.cooldown_until is not None and now < self.cooldown_until:
            return False, f"loss-streak cooldown until {self.cooldown_until}"

        c = self.config
        checks = [
            (self.day_start_equity, c.max_daily_loss_pct, "daily"),
            (self.week_start_equity, c.max_weekly_loss_pct, "weekly"),
            (self.month_start_equity, c.max_monthly_loss_pct, "monthly"),
        ]
        for start, limit, label in checks:
            loss_pct = 100 * (start - self.equity) / start if start > 0 else 0.0
            if loss_pct >= limit:
                return False, f"{label} loss limit hit ({loss_pct:.1f}% >= {limit}%)"

        total_open_risk = sum(open_risk_amounts) + risk_amount
        if 100 * total_open_risk / self.equity > c.max_portfolio_risk_pct:
            return False, "portfolio open-risk cap exceeded"

        bucket = CORRELATION_BUCKETS[get_instrument(symbol).commodity]
        same_bucket = sum(
            1 for p in open_positions
            if CORRELATION_BUCKETS[get_instrument(p.symbol).commodity] == bucket
        )
        if same_bucket >= c.max_correlated_positions:
            return False, f"correlation cap: already {same_bucket} open in {bucket}"

        return True, ""

    # -- persistence ---------------------------------------------------------

    def to_state(self) -> dict:
        return {
            "equity": self.equity, "peak_equity": self.peak_equity,
            "day_start_equity": self.day_start_equity,
            "week_start_equity": self.week_start_equity,
            "month_start_equity": self.month_start_equity,
            "period_day": self._period_day, "period_week": self._period_week,
            "period_month": self._period_month,
            "consecutive_losses": self.consecutive_losses,
            "cooldown_until": self.cooldown_until.isoformat() if self.cooldown_until is not None else None,
            "halted": self.halted, "halt_reason": self.halt_reason,
        }

    @classmethod
    def from_state(cls, state: dict, config: RiskConfig) -> "RiskManager":
        obj = cls(config=config, equity=float(state["equity"]))
        obj.peak_equity = float(state["peak_equity"])
        obj.day_start_equity = float(state["day_start_equity"])
        obj.week_start_equity = float(state["week_start_equity"])
        obj.month_start_equity = float(state["month_start_equity"])
        obj._period_day = state.get("period_day", "")
        obj._period_week = state.get("period_week", "")
        obj._period_month = state.get("period_month", "")
        obj.consecutive_losses = int(state.get("consecutive_losses", 0))
        cu = state.get("cooldown_until")
        obj.cooldown_until = pd.Timestamp(cu) if cu else None
        obj.halted = bool(state.get("halted", False))
        obj.halt_reason = state.get("halt_reason", "")
        return obj
