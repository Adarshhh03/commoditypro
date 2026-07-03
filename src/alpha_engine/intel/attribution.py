"""Factor attribution: which decision components actually predict outcomes.

For every closed trade we stored the ensemble component scores that
argued for the trade (strategy edge, HTF alignment, order flow, macro,
seasonal, volatility). This module measures whether each component has
carried real information:

* IC          — Spearman rank correlation between component score and
                realized R-multiple, with p-value
* rolling IC  — IC over a moving window of trades (decay visibility)
* stability   — sign-consistency of the rolling IC
* decay       — recent-half IC minus older-half IC
* redundancy  — |pairwise correlation| between components > 0.8

Removal of a dead factor is a *proposal* for the alpha lab, not an
automatic edit: the report flags components whose IC confidence interval
has straddled zero across the full sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

COMPONENTS = ["strategy", "htf", "orderflow", "macro", "seasonal", "volatility"]


@dataclass
class FactorReport:
    component: str
    n: int
    ic: float
    ic_p: float
    rolling_ic_mean: float
    stability: float  # fraction of rolling windows with same sign as full IC
    decay: float  # recent-half IC minus older-half IC
    verdict: str  # "informative" | "weak" | "dead"


def component_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for p in records:
        outcome = p.get("outcome") or {}
        if "r_multiple" not in outcome:
            continue
        comp = (p.get("decision") or {}).get("components") or {}
        row = {"r": float(outcome["r_multiple"]), "signal_time": p.get("signal_time")}
        for c in COMPONENTS:
            row[c] = comp.get(c)
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values("signal_time").reset_index(drop=True) if not df.empty else df


def factor_attribution(records: list[dict], window: int = 40, min_trades: int = 30) -> list[FactorReport]:
    df = component_frame(records)
    out: list[FactorReport] = []
    if len(df) < min_trades:
        return out
    for c in COMPONENTS:
        col = df[c].astype(float)
        valid = col.notna()
        if valid.sum() < min_trades or col[valid].nunique() < 3:
            continue
        x = col[valid].to_numpy()
        y = df.loc[valid, "r"].to_numpy()
        ic, p = stats.spearmanr(x, y)

        rolling = []
        for start in range(0, len(x) - window + 1, max(window // 4, 1)):
            xs, ys = x[start:start + window], y[start:start + window]
            if len(np.unique(xs)) < 3:
                continue
            r_ic, _ = stats.spearmanr(xs, ys)
            if r_ic == r_ic:
                rolling.append(r_ic)
        rolling_arr = np.array(rolling) if rolling else np.array([np.nan])
        stability = float(np.mean(np.sign(rolling_arr) == np.sign(ic))) if rolling else float("nan")

        half = len(x) // 2
        ic_old, _ = stats.spearmanr(x[:half], y[:half]) if half >= 10 else (np.nan, np.nan)
        ic_new, _ = stats.spearmanr(x[half:], y[half:]) if half >= 10 else (np.nan, np.nan)
        decay = float(ic_new - ic_old) if ic_old == ic_old and ic_new == ic_new else float("nan")

        if p < 0.05 and abs(ic) >= 0.1:
            verdict = "informative"
        elif p < 0.20:
            verdict = "weak"
        else:
            verdict = "dead"
        out.append(FactorReport(
            component=c, n=int(valid.sum()), ic=float(ic), ic_p=float(p),
            rolling_ic_mean=float(np.nanmean(rolling_arr)), stability=stability,
            decay=decay, verdict=verdict,
        ))
    return out


def redundancy_matrix(records: list[dict], threshold: float = 0.8) -> list[tuple[str, str, float]]:
    """Component pairs so correlated they measure the same thing."""
    df = component_frame(records)
    if len(df) < 30:
        return []
    corr = df[COMPONENTS].astype(float).corr(method="spearman")
    pairs = []
    for i, a in enumerate(COMPONENTS):
        for b in COMPONENTS[i + 1:]:
            v = corr.loc[a, b]
            if v == v and abs(v) >= threshold:
                pairs.append((a, b, float(v)))
    return pairs
