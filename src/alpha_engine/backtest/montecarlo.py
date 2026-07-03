"""Monte Carlo robustness testing.

Two complementary procedures:

* trade-order bootstrap: resample the closed-trade R-multiples with
  replacement to estimate the distribution of terminal equity, max
  drawdown and losing streaks — answers "how bad can THIS strategy's
  sequencing risk get";
* stationary block bootstrap of bar returns (Politis & Romano 1994) for
  Sharpe confidence intervals that respect autocorrelation.

Acceptance gates used by scripts/run_validation.py:
  p5 terminal equity > 0 return, p95 drawdown within tolerance, and the
  block-bootstrap Sharpe 5th percentile above the configured floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import TradeRecord, max_losing_streak


@dataclass
class MonteCarloResult:
    p5_return_pct: float
    p50_return_pct: float
    p95_drawdown_pct: float
    p95_losing_streak: float
    ruin_probability: float  # P(equity path ever loses > ruin_dd_pct)
    n_sims: int

    def summary(self) -> str:
        return (
            f"MC({self.n_sims}): p5 return {self.p5_return_pct:+.1f}%, median {self.p50_return_pct:+.1f}%, "
            f"p95 maxDD {self.p95_drawdown_pct:.1f}%, p95 streak {self.p95_losing_streak:.0f}, "
            f"P(ruin) {100 * self.ruin_probability:.1f}%"
        )


def trade_bootstrap(
    trades: list[TradeRecord],
    risk_per_trade_pct: float = 0.75,
    n_sims: int = 5000,
    ruin_dd_pct: float = 25.0,
    seed: int = 7,
) -> MonteCarloResult:
    if len(trades) < 10:
        raise ValueError("need at least 10 trades for a meaningful bootstrap")
    rng = np.random.default_rng(seed)
    r = np.array([t.r_multiple for t in trades])
    n = len(r)
    f = risk_per_trade_pct / 100

    terminal = np.empty(n_sims)
    max_dd = np.empty(n_sims)
    streaks = np.empty(n_sims)
    ruined = 0
    for s in range(n_sims):
        sample = rng.choice(r, size=n, replace=True)
        equity = np.cumprod(1 + f * sample)
        peak = np.maximum.accumulate(equity)
        dd = (peak - equity) / peak
        terminal[s] = equity[-1] - 1
        max_dd[s] = dd.max()
        streaks[s] = max_losing_streak(list(sample))
        if dd.max() >= ruin_dd_pct / 100:
            ruined += 1

    return MonteCarloResult(
        p5_return_pct=float(np.percentile(terminal, 5) * 100),
        p50_return_pct=float(np.percentile(terminal, 50) * 100),
        p95_drawdown_pct=float(np.percentile(max_dd, 95) * 100),
        p95_losing_streak=float(np.percentile(streaks, 95)),
        ruin_probability=ruined / n_sims,
        n_sims=n_sims,
    )


def block_bootstrap_sharpe(
    returns: pd.Series,
    periods_per_year: float,
    n_sims: int = 2000,
    mean_block: int = 24,
    seed: int = 7,
) -> tuple[float, float, float]:
    """Stationary block bootstrap; returns (p5, p50, p95) annualized Sharpe."""
    r = returns.dropna().to_numpy()
    n = len(r)
    if n < 100:
        raise ValueError("need at least 100 return observations")
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    sharpes = np.empty(n_sims)
    for s in range(n_sims):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        for t in range(1, n):
            if rng.random() < p:
                idx[t] = rng.integers(n)
            else:
                idx[t] = (idx[t - 1] + 1) % n
        sample = r[idx]
        sd = sample.std()
        sharpes[s] = sample.mean() / sd * np.sqrt(periods_per_year) if sd > 0 else 0.0
    return (
        float(np.percentile(sharpes, 5)),
        float(np.percentile(sharpes, 50)),
        float(np.percentile(sharpes, 95)),
    )
