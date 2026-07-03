"""Monthly research report generator.

Produces an institutional-style markdown report straight from the
Trade Intelligence DB: performance, scorecard, regime matrix, factor
attribution, pattern findings, calibration, hypothesis ledger, and the
research backlog. Numbers come only from stored trades — the report
cannot cite anything the database cannot back."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from .attribution import factor_attribution, redundancy_matrix
from .db import TradeIntelDB
from .forensics import calibration_table
from .patterns import discover
from .scorecard import regime_matrix, strategy_stats


def monthly_report(db: TradeIntelDB, month: str | None = None) -> str:
    """`month` as 'YYYY-MM' (default: current UTC month). Attribution and
    patterns use the full history; monthly P&L uses the month's trades."""
    now = datetime.now(timezone.utc)
    month = month or now.strftime("%Y-%m")
    all_records = [v.payload for v in db.latest_all()]
    closed = [p for p in all_records if (p.get("outcome") or {}).get("r_multiple") is not None]
    month_trades = [p for p in closed if str(p.get("signal_time", "")).startswith(month)]

    lines = [
        f"# Research Report — {month}",
        f"_Generated {now.isoformat(timespec='seconds')} from {len(closed)} closed trades "
        f"({len(month_trades)} this month, {len(all_records)} total records)._",
        "",
        "## 1. Month performance",
    ]
    if month_trades:
        rs = np.array([p["outcome"]["r_multiple"] for p in month_trades])
        pnls = np.array([p["outcome"].get("net_pnl", 0.0) for p in month_trades])
        lines += [
            f"- trades: {len(rs)}  |  win rate: {100 * (rs > 0).mean():.0f}%  |  "
            f"expectancy: {rs.mean():+.2f}R  |  total R: {rs.sum():+.1f}  |  net PnL: {pnls.sum():+.2f}",
            f"- best {rs.max():+.2f}R / worst {rs.min():+.2f}R  |  "
            f"losing streak: {_max_streak(rs)}",
        ]
    else:
        lines.append("- no closed trades this month")

    lines += ["", "## 2. Strategy scorecard (rolling window)"]
    stats = strategy_stats(closed)
    if stats:
        lines.append("| strategy | n | win% | PF | expectancy R (95% CI) | avg MAE | avg MFE | status |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for s in stats:
            lines.append(
                f"| {s.strategy} | {s.n} | {100 * s.win_rate:.0f} | {s.profit_factor:.2f} | "
                f"{s.expectancy_r:+.2f} ({s.expectancy_ci95[0]:+.2f}..{s.expectancy_ci95[1]:+.2f}) | "
                f"{s.avg_mae_r:.2f}R | {s.avg_mfe_r:.2f}R | "
                f"{'SUSPENDED' if s.suspended else 'active'} |"
            )
    else:
        lines.append("_insufficient closed trades for scorecard_")

    lines += ["", "## 3. Regime performance"]
    for axis in ("trend", "vol"):
        m = regime_matrix(closed, axis)
        if not m.empty:
            lines.append(f"**by {axis}:**")
            for _, row in m.iterrows():
                lines.append(f"- {row['strategy']} in {row[axis]}: {row['expectancy_r']:+.2f}R "
                             f"(n={row['n']}, win {100 * row['win_rate']:.0f}%)")

    lines += ["", "## 4. Factor attribution"]
    factors = factor_attribution(closed)
    if factors:
        lines.append("| component | n | IC | p | rolling IC | stability | decay | verdict |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for f in factors:
            lines.append(f"| {f.component} | {f.n} | {f.ic:+.2f} | {f.ic_p:.3f} | "
                         f"{f.rolling_ic_mean:+.2f} | {f.stability:.2f} | {f.decay:+.2f} | {f.verdict} |")
        dead = [f.component for f in factors if f.verdict == "dead"]
        if dead:
            lines.append(f"\n_Removal candidates (pending alpha-lab confirmation): {', '.join(dead)}_")
        for a, b, rho in redundancy_matrix(closed):
            lines.append(f"- redundancy: {a} vs {b} (ρ={rho:+.2f}) — consider consolidating")
    else:
        lines.append("_insufficient sample for attribution (need ≥30 closed trades)_")

    lines += ["", "## 5. Pattern discovery (FDR-controlled, q ≤ 0.10)"]
    findings = discover(closed)
    if findings:
        lines += [f"- {f.describe()}" for f in findings[:15]]
    else:
        lines.append("_no statistically significant patterns at current sample size_")

    lines += ["", "## 6. Confidence calibration"]
    cal = calibration_table(closed)
    if not cal.empty:
        lines.append(f"Brier score: {cal.attrs['brier']:.3f}")
        lines.append("| conviction bin | n | implied | realized | gap |")
        lines.append("|---|---|---|---|---|")
        for _, row in cal.iterrows():
            lines.append(f"| {row['bin']} | {row['n']} | {row['implied']:.2f} | "
                         f"{row['realized']:.2f} | {row['gap']:+.2f} |")
    else:
        lines.append("_insufficient sample for calibration_")

    lines += ["", "## 7. Hypothesis ledger"]
    hyps = db.hypotheses()
    if hyps:
        for h in hyps[-20:]:
            lines.append(f"- [{h['status'].upper()}] {h['description']} — {h['created_at'][:10]}")
    else:
        lines.append("_no hypotheses evaluated yet_")

    lines += [
        "", "## 8. Research backlog",
        "- accumulate ≥30 closed trades per strategy for scorecard significance",
        "- re-run factor attribution monthly; escalate 'dead' verdicts to the alpha lab",
        "- reconcile modeled vs realized slippage from execution records",
        "- review calibration gap; recalibrate conviction mapping if |gap| > 0.15 in any bin",
    ]
    return "\n".join(lines)


def _max_streak(rs: np.ndarray) -> int:
    streak = best = 0
    for r in rs:
        streak = streak + 1 if r <= 0 else 0
        best = max(best, streak)
    return best
