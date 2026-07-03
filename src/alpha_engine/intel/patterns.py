"""Pattern discovery with false-discovery control.

Searches closed trades for feature conditions under which expectancy
differs significantly from the rest of the book. Nothing is hardcoded:
numeric payload features are discretized into terciles, categorical ones
used as-is, and every (feature, bucket) cell is tested. Because this is
a massive multiple-comparison exercise, raw p-values are corrected with
Benjamini–Hochberg FDR; only findings surviving at q <= 0.10 with a
minimum sample per cell are reported.

Findings are RESEARCH LEADS, not filters. Promotion to production goes
through the alpha lab's walk-forward gauntlet like any other hypothesis
(see alphalab.py) — this module never touches live logic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_PATHS = {
    "adx": ("context", "features", "adx"),
    "er": ("context", "features", "er"),
    "vol_pctile": ("context", "features", "vol_pctile"),
    "rel_vol": ("context", "features", "rel_vol"),
    "atr_pct": ("context", "features", "atr_pct"),
    "bb_bw": ("context", "features", "bb_bw"),
    "funding_z": ("context", "orderflow", "funding_z"),
    "macro_effective": ("context", "macro", "effective"),
    "conviction": ("conviction",),
    "expected_rr": ("decision", "expected_rr"),
}

CATEGORICAL_PATHS = {
    "trend_regime": ("context", "regime", "trend"),
    "vol_regime": ("context", "regime", "vol"),
    "overlay": ("context", "regime", "overlay"),
    "strategy": ("strategy",),
    "symbol": ("symbol",),
    "weekday": ("context", "session", "weekday"),
    "month": ("context", "session", "month"),
    "direction": ("direction",),
}


@dataclass
class PatternFinding:
    feature: str
    bucket: str
    n_in: int
    n_out: int
    expectancy_in: float
    expectancy_out: float
    delta_r: float
    p_value: float
    q_value: float

    def describe(self) -> str:
        side = "outperforms" if self.delta_r > 0 else "underperforms"
        return (f"{self.feature}={self.bucket}: expectancy {self.expectancy_in:+.2f}R vs "
                f"{self.expectancy_out:+.2f}R elsewhere ({side} by {abs(self.delta_r):.2f}R, "
                f"n={self.n_in}, q={self.q_value:.3f})")


def _dig(payload: dict, path: tuple) -> object:
    cur: object = payload
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def build_pattern_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for p in records:
        outcome = p.get("outcome") or {}
        if "r_multiple" not in outcome:
            continue
        row: dict = {"r": float(outcome["r_multiple"])}
        for name, path in NUMERIC_PATHS.items():
            v = _dig(p, path)
            row[name] = float(v) if isinstance(v, (int, float)) else np.nan
        for name, path in CATEGORICAL_PATHS.items():
            v = _dig(p, path)
            row[name] = str(v) if v is not None else None
        rows.append(row)
    return pd.DataFrame(rows)


def discover(
    records: list[dict],
    min_cell: int = 20,
    q_threshold: float = 0.10,
) -> list[PatternFinding]:
    df = build_pattern_frame(records)
    if len(df) < 2 * min_cell:
        return []

    candidates: list[tuple[str, str, np.ndarray, np.ndarray]] = []

    for name in NUMERIC_PATHS:
        col = df[name].dropna()
        if col.nunique() < 5 or len(col) < 3 * min_cell:
            continue
        terciles = pd.qcut(df[name], 3, labels=["low", "mid", "high"], duplicates="drop")
        for bucket in terciles.dtype.categories:
            mask = (terciles == bucket).to_numpy()
            candidates.append((name, str(bucket), df.loc[mask, "r"].to_numpy(),
                               df.loc[~mask & df[name].notna().to_numpy(), "r"].to_numpy()))

    for name in CATEGORICAL_PATHS:
        col = df[name]
        for bucket in col.dropna().unique():
            mask = (col == bucket).to_numpy()
            candidates.append((name, str(bucket), df.loc[mask, "r"].to_numpy(),
                               df.loc[~mask, "r"].to_numpy()))

    tested: list[tuple[str, str, np.ndarray, np.ndarray, float]] = []
    for feature, bucket, r_in, r_out in candidates:
        if len(r_in) < min_cell or len(r_out) < min_cell:
            continue
        if np.std(r_in) == 0 and np.std(r_out) == 0:
            continue
        _, p = stats.ttest_ind(r_in, r_out, equal_var=False)
        if p == p:
            tested.append((feature, bucket, r_in, r_out, float(p)))

    if not tested:
        return []

    # Benjamini–Hochberg
    order = np.argsort([t[4] for t in tested])
    m = len(tested)
    q_values = np.empty(m)
    prev = 1.0
    for rank_pos in range(m - 1, -1, -1):
        idx = order[rank_pos]
        q = tested[idx][4] * m / (rank_pos + 1)
        prev = min(prev, q)
        q_values[idx] = prev

    findings = []
    for (feature, bucket, r_in, r_out, p), q in zip(tested, q_values, strict=True):
        if q > q_threshold:
            continue
        findings.append(PatternFinding(
            feature=feature, bucket=bucket, n_in=len(r_in), n_out=len(r_out),
            expectancy_in=float(np.mean(r_in)), expectancy_out=float(np.mean(r_out)),
            delta_r=float(np.mean(r_in) - np.mean(r_out)), p_value=p, q_value=float(q),
        ))
    findings.sort(key=lambda f: f.q_value)
    return findings
