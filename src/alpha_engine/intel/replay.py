"""Trade replay: frame-by-frame reconstruction of a trade's life.

Builds a JSON-serializable frame sequence from cached bars around a
trade: pre-entry context, in-trade evolution (price vs stop/target,
excursion in R, regime and key features per bar), and post-exit
aftermath. Consumed by the dashboard's replay player and by researchers
directly.
"""

from __future__ import annotations

import pandas as pd

from ..features import indicators as ta
from ..regime.classifier import classify


def build_replay(
    bars: pd.DataFrame,
    payload: dict,
    pre_bars: int = 48,
    post_bars: int = 24,
) -> dict:
    """`bars` is the full signal-timeframe frame for the symbol; `payload`
    the trade's latest intel-DB version (needs decision + outcome data)."""
    entry_time = pd.Timestamp(payload["signal_time"])
    exit_time = pd.Timestamp(payload["outcome"]["exit_time"]) if payload.get("outcome") else None
    d = int(payload["direction"])
    entry = float(payload["decision"]["entry"])
    stop = float(payload["decision"]["stop"])
    target = float(payload["decision"]["target"])
    risk = abs(entry - stop)

    idx = bars.index
    e_pos = idx.searchsorted(entry_time)
    x_pos = idx.searchsorted(exit_time) if exit_time is not None else min(e_pos + 72, len(idx) - 1)
    lo = max(0, e_pos - pre_bars)
    hi = min(len(idx), x_pos + post_bars + 1)
    window = bars.iloc[lo:hi]

    features = ta.feature_frame(bars).iloc[lo:hi]
    regimes = classify(bars).iloc[lo:hi]

    frames = []
    for k, (t, bar) in enumerate(window.iterrows()):
        pos = lo + k
        phase = "pre" if pos < e_pos else ("post" if pos > x_pos else "in_trade")
        exc_r = ((bar["close"] - entry) * d / risk) if risk > 0 and phase != "pre" else None
        frames.append({
            "t": t.isoformat(),
            "phase": phase,
            "o": float(bar["open"]), "h": float(bar["high"]),
            "l": float(bar["low"]), "c": float(bar["close"]),
            "v": float(bar["volume"]),
            "excursion_r": round(exc_r, 3) if exc_r is not None else None,
            "regime": {
                "trend": regimes.iloc[k]["trend"], "vol": regimes.iloc[k]["vol"],
                "overlay": regimes.iloc[k]["overlay"],
            },
            "features": {
                "atr": _f(features.iloc[k]["atr"]),
                "adx": _f(features.iloc[k]["adx"]),
                "rsi14": _f(features.iloc[k]["rsi14"]),
                "er": _f(features.iloc[k]["er"]),
                "rel_vol": _f(features.iloc[k]["rel_vol"]),
            },
        })

    return {
        "trade_id": payload.get("trade_id"),
        "symbol": payload["symbol"],
        "direction": d,
        "levels": {"entry": entry, "stop": stop, "target": target},
        "entry_time": entry_time.isoformat(),
        "exit_time": exit_time.isoformat() if exit_time is not None else None,
        "outcome": payload.get("outcome"),
        "decision": {
            "reasons": payload["decision"].get("reasons", []),
            "components": payload["decision"].get("components", {}),
            "conviction": payload.get("conviction"),
        },
        "frames": frames,
    }


def _f(v) -> float | None:
    try:
        f = float(v)
        return None if f != f else round(f, 5)
    except (TypeError, ValueError):
        return None
