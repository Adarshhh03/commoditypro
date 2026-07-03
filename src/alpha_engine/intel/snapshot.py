"""Signal snapshot builder.

Serializes everything the engine actually measured at decision time into
the payload stored in the Trade Intelligence DB. Only real, computed
values are logged — a field the engine did not measure is absent, never
imputed. The payload is intentionally nested by domain so json_extract
queries stay readable ($.context.regime.trend, $.decision.components.htf …).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..ensemble import ScoredSignal
from ..macro.score import MacroScore
from ..router import SymbolData

_FEATURE_FIELDS = [
    "atr", "atr_pct", "adx", "rsi2", "rsi14", "kama", "er", "ema_fast", "ema_slow",
    "rv", "vol_pctile", "bb_z", "bb_bw", "squeeze", "rel_vol", "dc_upper", "dc_lower",
    "mom_fast", "mom_slow",
]


def _clean(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def build_signal_snapshot(
    data: SymbolData,
    i: int,
    scored: ScoredSignal,
    macro: MacroScore | None,
    sizing: dict[str, float] | None = None,
    account: dict[str, float] | None = None,
    execution: dict[str, float] | None = None,
) -> dict[str, Any]:
    sig = scored.signal
    bar_time = data.df.index[i]
    features = {k: _clean(data.features[k].iloc[i]) for k in _FEATURE_FIELDS if k in data.features}
    regime_row = data.regimes.iloc[i]

    htf_state = {}
    for tf, frame in data.htf.items():
        closed = frame.loc[frame.index <= bar_time]
        if not closed.empty:
            row = closed.iloc[-1]
            htf_state[tf] = {
                "trend": row["trend"], "vol": row["vol"],
                "direction": int(row["trend_direction"]), "overlay": row["overlay"],
            }

    orderflow: dict[str, Any] = {}
    fz = data.context.get("funding_z")
    if fz is not None and len(fz) > i:
        orderflow["funding_z"] = _clean(fz.iloc[i])
    fb = data.context.get("failed_breakout")
    if fb is not None and len(fb) > i:
        orderflow["failed_breakout"] = _clean(fb.iloc[i])
    oi = data.context.get("oi")
    if oi is not None and not oi.empty:
        aligned = oi["open_interest"].reindex(data.df.index[: i + 1]).ffill()
        orderflow["open_interest"] = _clean(aligned.iloc[-1])
        if len(aligned) > 24:
            orderflow["oi_delta_24"] = _clean(aligned.pct_change(24).iloc[-1])

    payload: dict[str, Any] = {
        # -- identity / hot columns ---------------------------------------
        "symbol": sig.symbol,
        "strategy": sig.strategy,
        "direction": sig.direction,
        "signal_time": bar_time.isoformat(),
        "conviction": float(scored.conviction),
        # -- market context -------------------------------------------------
        "context": {
            "exchange": "binance-usdtm",
            "session": {"weekday": int(bar_time.weekday()), "hour_utc": int(bar_time.hour),
                        "month": int(bar_time.month)},
            "regime": {
                "trend": regime_row["trend"], "vol": regime_row["vol"],
                "overlay": regime_row["overlay"],
                "trend_direction": int(regime_row["trend_direction"]),
            },
            "htf": htf_state,
            "features": features,
            "orderflow": orderflow,
            "macro": {
                "score": macro.score if macro else None,
                "coverage": macro.coverage if macro else 0.0,
                "effective": macro.effective if macro else 0.0,
                "components": dict(macro.components) if macro else {},
            },
        },
        # -- decision ----------------------------------------------------------
        "decision": {
            "components": {k: float(v) for k, v in scored.components.items()},
            "vetoed": scored.vetoed,
            "veto_reasons": list(scored.veto_reasons),
            "reasons": list(sig.reasons),
            "entry": sig.entry, "stop": sig.stop, "target": sig.target,
            "expected_rr": sig.rr,
            "strategy_strength": sig.strength,
        },
        # -- risk / execution (filled by caller when known) ---------------------
        "risk": dict(account or {}),
        "sizing": dict(sizing or {}),
        "execution": dict(execution or {}),
    }
    return payload
