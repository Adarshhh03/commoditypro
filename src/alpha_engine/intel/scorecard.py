"""Strategy scorecard, regime performance matrix, and the governor.

The scorecard maintains rolling per-strategy statistics from closed
trades in the intel DB. The governor applies ONE automatic action —
suspending a strategy whose live expectancy is statistically negative —
because that is a risk control (like the drawdown breaker), not a logic
change. It can never enable anything new, never alters parameters, and
suspension is reversible and fully logged.

Suspension rule: with n >= min_trades closed trades in the rolling
window, suspend when the one-sided 95% upper confidence bound of the
mean R-multiple is below zero (i.e. we are statistically confident the
strategy is losing). Re-evaluated on every update; a suspended strategy
that drifts back above the bound is automatically reinstated (with the
event logged).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class StrategyStats:
    strategy: str
    n: int
    win_rate: float
    profit_factor: float
    expectancy_r: float
    expectancy_ci95: tuple[float, float]
    avg_win_r: float
    avg_loss_r: float
    avg_mae_r: float
    avg_mfe_r: float
    avg_bars_held: float
    suspended: bool


def _trade_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for p in records:
        outcome = p.get("outcome") or {}
        if "r_multiple" not in outcome:
            continue
        lc = p.get("lifecycle") or {}
        rows.append({
            "strategy": p.get("strategy"),
            "symbol": p.get("symbol"),
            "signal_time": p.get("signal_time"),
            "r": float(outcome["r_multiple"]),
            "win": float(outcome["r_multiple"]) > 0,
            "mae_r": lc.get("mae_r"),
            "mfe_r": lc.get("mfe_r"),
            "bars_held": lc.get("bars_held"),
            "trend": ((p.get("context") or {}).get("regime") or {}).get("trend"),
            "vol": ((p.get("context") or {}).get("regime") or {}).get("vol"),
            "overlay": ((p.get("context") or {}).get("regime") or {}).get("overlay"),
            "month": (p.get("context") or {}).get("session", {}).get("month"),
        })
    return pd.DataFrame(rows)


def strategy_stats(records: list[dict], window: int = 100, min_trades: int = 30) -> list[StrategyStats]:
    df = _trade_frame(records)
    out: list[StrategyStats] = []
    if df.empty:
        return out
    for strat, grp in df.groupby("strategy"):
        g = grp.sort_values("signal_time").tail(window)
        r = g["r"].to_numpy()
        n = len(r)
        wins = r[r > 0]
        losses = r[r <= 0]
        pf = wins.sum() / abs(losses.sum()) if losses.sum() < 0 else (float("inf") if len(wins) else 0.0)
        mean = float(r.mean())
        if n >= 2 and r.std(ddof=1) > 0:
            se = r.std(ddof=1) / np.sqrt(n)
            t95 = stats.t.ppf(0.975, n - 1)
            ci = (mean - t95 * se, mean + t95 * se)
            upper_one_sided = mean + stats.t.ppf(0.95, n - 1) * se
        else:
            ci = (float("nan"), float("nan"))
            upper_one_sided = float("nan")
        suspended = bool(n >= min_trades and upper_one_sided == upper_one_sided and upper_one_sided < 0)
        out.append(StrategyStats(
            strategy=str(strat), n=n,
            win_rate=float((r > 0).mean()),
            profit_factor=float(pf),
            expectancy_r=mean,
            expectancy_ci95=(float(ci[0]), float(ci[1])),
            avg_win_r=float(wins.mean()) if len(wins) else 0.0,
            avg_loss_r=float(losses.mean()) if len(losses) else 0.0,
            avg_mae_r=float(g["mae_r"].dropna().mean()) if g["mae_r"].notna().any() else float("nan"),
            avg_mfe_r=float(g["mfe_r"].dropna().mean()) if g["mfe_r"].notna().any() else float("nan"),
            avg_bars_held=float(g["bars_held"].dropna().mean()) if g["bars_held"].notna().any() else float("nan"),
            suspended=suspended,
        ))
    return out


def regime_matrix(records: list[dict], axis: str = "trend", min_cell: int = 5) -> pd.DataFrame:
    """Expectancy and sample size per (strategy × regime-axis value)."""
    df = _trade_frame(records)
    if df.empty or axis not in df:
        return pd.DataFrame()
    rows = []
    for (strat, cell), grp in df.groupby(["strategy", axis]):
        if len(grp) < min_cell:
            continue
        rows.append({
            "strategy": strat, axis: cell, "n": len(grp),
            "expectancy_r": float(grp["r"].mean()),
            "win_rate": float(grp["win"].mean()),
        })
    return pd.DataFrame(rows)


@dataclass
class Governor:
    """Suspension state derived from the scorecard; persisted with engine state."""

    window: int = 100
    min_trades: int = 30
    suspended: dict[str, str] = field(default_factory=dict)  # strategy -> reason
    events: list[dict] = field(default_factory=list)

    def refresh(self, records: list[dict], now_iso: str) -> None:
        for s in strategy_stats(records, self.window, self.min_trades):
            if s.suspended and s.strategy not in self.suspended:
                reason = (f"expectancy {s.expectancy_r:+.2f}R, 95% upper bound "
                          f"{s.expectancy_ci95[1]:+.2f}R < 0 over last {s.n} trades")
                self.suspended[s.strategy] = reason
                self.events.append({"at": now_iso, "action": "suspend",
                                    "strategy": s.strategy, "reason": reason})
            elif not s.suspended and s.strategy in self.suspended:
                self.events.append({"at": now_iso, "action": "reinstate",
                                    "strategy": s.strategy,
                                    "reason": "expectancy no longer statistically negative"})
                del self.suspended[s.strategy]

    def allows(self, strategy: str) -> bool:
        return strategy not in self.suspended

    def to_state(self) -> dict:
        return {"suspended": dict(self.suspended), "events": list(self.events[-200:])}

    @classmethod
    def from_state(cls, state: dict, **kwargs) -> "Governor":
        g = cls(**kwargs)
        g.suspended = dict(state.get("suspended", {}))
        g.events = list(state.get("events", []))
        return g
