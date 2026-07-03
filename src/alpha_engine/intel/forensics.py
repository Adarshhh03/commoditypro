"""Post-trade forensics and confidence calibration.

Generates a structured forensic record for every closed trade. Two rules
keep this honest:

1. Historical decisions are never edited — forensics is a new VERSION in
   the intel DB, the original signal snapshot stays immutable.
2. Counterfactuals (optimal stop/target, earlier exit, delayed entry)
   are computed from the trade's own excursion path and labeled
   HINDSIGHT DIAGNOSTICS. They exist to seed alpha-lab hypotheses that
   must then survive walk-forward on data *before* each trade — the
   diagnostics themselves never feed back into live parameters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def forensic_report(payload: dict) -> dict:
    """Build the forensics block from a trade's latest payload (must
    contain decision, lifecycle and outcome sections)."""
    outcome = payload.get("outcome") or {}
    lc = payload.get("lifecycle") or {}
    decision = payload.get("decision") or {}
    components = decision.get("components") or {}
    r = float(outcome.get("r_multiple", 0.0))
    won = r > 0

    ranked = sorted(components.items(), key=lambda kv: kv[1], reverse=True)
    best_factors = [k for k, v in ranked[:2]]
    worst_factors = [k for k, v in ranked[-2:]]

    mfe_r = lc.get("mfe_r")
    mae_r = lc.get("mae_r")
    profile = lc.get("profile_r") or []

    diagnostics: dict = {"hindsight": True}
    if mfe_r is not None and mae_r is not None:
        diagnostics["peak_available_r"] = mfe_r
        diagnostics["worst_heat_r"] = mae_r
        diagnostics["capture_efficiency"] = lc.get("efficiency")
        # optimal exit on close within the holding window
        if profile:
            best_close = float(np.max(profile))
            best_bar = int(np.argmax(profile))
            diagnostics["optimal_close_exit_r"] = best_close
            diagnostics["optimal_close_exit_bar"] = best_bar
            diagnostics["earlier_exit_would_improve"] = bool(best_close > r + 0.25)
        # a stop tighter than MAE would have survived; wider was unnecessary
        if won and mae_r is not None:
            diagnostics["minimum_survivable_stop_r"] = round(float(mae_r) + 0.05, 3)
        if not won and mfe_r is not None:
            diagnostics["profit_was_available_r"] = mfe_r
            diagnostics["delayed_entry_hypothesis"] = bool(mae_r and mae_r > 0.5 and mfe_r < 0.5)

    single_change = _single_change_suggestion(r, lc)

    why = {
        "taken_because": decision.get("reasons", []),
        "won_because" if won else "lost_because": _outcome_narrative(won, lc, components),
        "best_contributing_factors": best_factors,
        "worst_contributing_factors": worst_factors,
    }

    return {
        "outcome_r": r,
        "won": won,
        "why": why,
        "expected_vs_actual": {
            "expected_rr": decision.get("expected_rr"),
            "realized_r": r,
            "prediction_error_r": (
                round(r - float(decision["expected_rr"]), 3)
                if won and decision.get("expected_rr") is not None else None
            ),
        },
        "hindsight_diagnostics": diagnostics,
        "single_change_hypothesis": single_change,
    }


def _outcome_narrative(won: bool, lc: dict, components: dict) -> list[str]:
    notes = []
    mfe_r, mae_r = lc.get("mfe_r"), lc.get("mae_r")
    if won:
        if mae_r is not None and mae_r < 0.3:
            notes.append("trade worked almost immediately (MAE < 0.3R) — entry timing was good")
        elif mae_r is not None and mae_r > 0.8:
            notes.append(f"won after sitting through {mae_r:.1f}R heat — sizing luck, not timing")
    else:
        if mfe_r is not None and mfe_r > 1.0:
            notes.append(f"had {mfe_r:.1f}R open profit before reversing — exit management failure candidate")
        elif mfe_r is not None and mfe_r < 0.2:
            notes.append("never worked (MFE < 0.2R) — thesis was wrong at entry")
    weakest = min(components.items(), key=lambda kv: kv[1])[0] if components else None
    if weakest and not won:
        notes.append(f"weakest evidence at entry was '{weakest}' — check its rolling IC")
    return notes


def _single_change_suggestion(r: float, lc: dict) -> str:
    mfe_r, mae_r = lc.get("mfe_r"), lc.get("mae_r")
    if r <= 0 and mfe_r is not None and mfe_r >= 1.0:
        return "take partial at +1R (loser had >=1R open profit)"
    if r <= 0 and mae_r is not None and mfe_r is not None and mae_r > 0.5 and mfe_r < 0.3:
        return "require one more confirming bar before entry (immediate heat, no follow-through)"
    if r > 0 and lc.get("efficiency") is not None and lc["efficiency"] < 0.4:
        return "trail tighter after partial (captured <40% of available move)"
    return "none — trade behaved within design parameters"


# ---------------------------------------------------------------- calibration


def calibration_table(records: list[dict], bins: int = 5) -> pd.DataFrame:
    """Reliability table: binned conviction vs realized win rate + Brier score.

    Conviction/100 is treated as the engine's implied win probability;
    calibration drift here is a first-class health metric.
    """
    rows = []
    for p in records:
        outcome = p.get("outcome") or {}
        if "r_multiple" not in outcome or p.get("conviction") is None:
            continue
        rows.append({"p": float(p["conviction"]) / 100.0,
                     "won": 1.0 if float(outcome["r_multiple"]) > 0 else 0.0})
    df = pd.DataFrame(rows)
    if len(df) < 10:
        return pd.DataFrame()
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    out = df.groupby("bin", observed=True).agg(
        n=("won", "size"), implied=("p", "mean"), realized=("won", "mean")
    ).reset_index()
    out["gap"] = out["realized"] - out["implied"]
    out.attrs["brier"] = float(((df["p"] - df["won"]) ** 2).mean())
    return out
