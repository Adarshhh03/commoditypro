"""Performance metrics with confidence intervals.

All ratios are computed from the equity curve at bar frequency and from
the closed-trade list; nothing is annualized from cherry-picked windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class TradeRecord:
    symbol: str
    strategy: str
    direction: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry: float
    exit: float
    qty: float
    pnl: float
    r_multiple: float
    exit_kind: str
    conviction: float = 0.0


@dataclass
class Report:
    net_return_pct: float
    sharpe: float
    sortino: float
    calmar: float
    profit_factor: float
    win_rate: float
    expectancy_r: float
    avg_r: float
    max_drawdown_pct: float
    recovery_factor: float
    exposure_pct: float
    max_losing_streak: int
    n_trades: int
    avg_duration_hours: float
    monthly_returns: pd.Series = field(repr=False, default_factory=pd.Series)
    annual_returns: pd.Series = field(repr=False, default_factory=pd.Series)
    sharpe_ci: tuple[float, float] = (float("nan"), float("nan"))

    def summary(self) -> str:
        lines = [
            f"trades={self.n_trades}  net={self.net_return_pct:+.1f}%  sharpe={self.sharpe:.2f} "
            f"(95% CI {self.sharpe_ci[0]:.2f}..{self.sharpe_ci[1]:.2f})",
            f"sortino={self.sortino:.2f}  calmar={self.calmar:.2f}  PF={self.profit_factor:.2f}  "
            f"win%={100 * self.win_rate:.1f}  expectancy={self.expectancy_r:+.2f}R",
            f"maxDD={self.max_drawdown_pct:.1f}%  recovery={self.recovery_factor:.2f}  "
            f"exposure={self.exposure_pct:.1f}%  worst streak={self.max_losing_streak}",
        ]
        return "\n".join(lines)


def drawdown_series(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return (equity - peak) / peak


def max_losing_streak(pnls: list[float]) -> int:
    streak = best = 0
    for p in pnls:
        streak = streak + 1 if p < 0 else 0
        best = max(best, streak)
    return best


def sharpe_ratio(returns: pd.Series, periods_per_year: float) -> float:
    r = returns.dropna()
    if len(r) < 2 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(periods_per_year))


def sharpe_confidence_interval(returns: pd.Series, periods_per_year: float, alpha: float = 0.05) -> tuple[float, float]:
    """Lo (2002) asymptotic CI for the Sharpe ratio (iid approximation)."""
    r = returns.dropna()
    n = len(r)
    if n < 30 or r.std() == 0:
        return (float("nan"), float("nan"))
    sr_period = float(r.mean() / r.std())
    se = np.sqrt((1 + 0.5 * sr_period**2) / n)
    from scipy.stats import norm

    z = norm.ppf(1 - alpha / 2)
    lo = (sr_period - z * se) * np.sqrt(periods_per_year)
    hi = (sr_period + z * se) * np.sqrt(periods_per_year)
    return (float(lo), float(hi))


def build_report(
    equity: pd.Series,
    trades: list[TradeRecord],
    periods_per_year: float = 24 * 365,
    bars_in_market: int | None = None,
) -> Report:
    if len(equity) < 2:
        raise ValueError("equity curve too short")
    returns = equity.pct_change().dropna()
    net = 100 * (equity.iloc[-1] / equity.iloc[0] - 1)

    dd = drawdown_series(equity)
    max_dd = float(-dd.min() * 100)

    downside = returns[returns < 0]
    sortino = (
        float(returns.mean() / downside.std() * np.sqrt(periods_per_year))
        if len(downside) > 1 and downside.std() > 0
        else 0.0
    )
    years = len(returns) / periods_per_year
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if years > 0 else 0.0
    calmar = float(100 * cagr / max_dd) if max_dd > 0 else 0.0

    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    pf = sum(wins) / abs(sum(losses)) if losses else (float("inf") if wins else 0.0)
    win_rate = len(wins) / len(pnls) if pnls else 0.0
    rs = [t.r_multiple for t in trades]
    expectancy = float(np.mean(rs)) if rs else 0.0

    durations = [
        (t.exit_time - t.entry_time).total_seconds() / 3600 for t in trades
    ]

    if isinstance(equity.index, pd.DatetimeIndex):
        monthly = equity.resample("ME").last().pct_change().dropna()
        annual = equity.resample("YE").last().pct_change().dropna()
    else:
        monthly = pd.Series(dtype=float)
        annual = pd.Series(dtype=float)

    exposure = 100 * bars_in_market / len(equity) if bars_in_market is not None else float("nan")

    return Report(
        net_return_pct=float(net),
        sharpe=sharpe_ratio(returns, periods_per_year),
        sortino=sortino,
        calmar=calmar,
        profit_factor=float(pf),
        win_rate=float(win_rate),
        expectancy_r=expectancy,
        avg_r=expectancy,
        max_drawdown_pct=max_dd,
        recovery_factor=float(net / max_dd) if max_dd > 0 else 0.0,
        exposure_pct=float(exposure),
        max_losing_streak=max_losing_streak(pnls),
        n_trades=len(trades),
        avg_duration_hours=float(np.mean(durations)) if durations else 0.0,
        monthly_returns=monthly,
        annual_returns=annual,
        sharpe_ci=sharpe_confidence_interval(returns, periods_per_year),
    )
