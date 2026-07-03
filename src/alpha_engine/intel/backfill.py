"""Backfill: convert backtest output into intel-DB research samples.

Lets the research loop (patterns, attribution, scorecard, alpha lab)
run on walk-forward OOS trades before live samples accumulate. Backfilled
records are tagged source="backtest" so live analysis can separate them —
OOS backtest trades are evidence, but live trades are the ground truth.
"""

from __future__ import annotations

import pandas as pd

from ..backtest.metrics import TradeRecord
from ..router import SymbolData
from .db import TradeIntelDB
from .forensics import forensic_report
from .lifecycle import enrich_trades


def backfill_trades(
    db: TradeIntelDB,
    trades: list[TradeRecord],
    data: dict[str, SymbolData],
    source: str = "backtest",
) -> list[str]:
    lifecycles = enrich_trades(trades, data)
    ids: list[str] = []
    for t in trades:
        d = data[t.symbol]
        # snapshot context from the decision bar (the bar before entry fill)
        try:
            i = max(0, d.df.index.get_loc(t.entry_time) - 1)
        except KeyError:
            i = int(d.df.index.searchsorted(t.entry_time)) - 1
            if i < 0:
                continue
        regime_row = d.regimes.iloc[i]
        features = d.features.iloc[i]
        payload = {
            "source": source,
            "symbol": t.symbol,
            "strategy": t.strategy,
            "direction": t.direction,
            "signal_time": d.df.index[i].isoformat(),
            "conviction": float(t.conviction),
            "context": {
                "session": {"weekday": int(d.df.index[i].weekday()),
                            "hour_utc": int(d.df.index[i].hour),
                            "month": int(d.df.index[i].month)},
                "regime": {"trend": regime_row["trend"], "vol": regime_row["vol"],
                           "overlay": regime_row["overlay"],
                           "trend_direction": int(regime_row["trend_direction"])},
                "features": {
                    k: (None if pd.isna(features[k]) else float(features[k]))
                    for k in ("adx", "er", "vol_pctile", "rel_vol", "atr_pct", "bb_bw")
                    if k in features
                },
                "macro": {"effective": 0.0, "coverage": 0.0, "components": {}},
                "orderflow": {},
            },
            "decision": {
                "entry": t.entry, "expected_rr": None,
                "components": {}, "reasons": [], "vetoed": False, "veto_reasons": [],
            },
            "outcome": {
                "r_multiple": t.r_multiple,
                "win": t.pnl > 0,
                "exit_time": t.exit_time.isoformat(),
                "exit_price": t.exit,
                "exit_reason": t.exit_kind,
                "net_pnl": t.pnl,
            },
        }
        key = f"{t.symbol}|{t.entry_time.isoformat()}"
        if key in lifecycles:
            payload["lifecycle"] = lifecycles[key].to_dict()
        trade_id = db.new_trade(payload, stage="exit")
        payload["forensics"] = forensic_report(payload)
        db.append_version(trade_id, payload, stage="forensics")
        ids.append(trade_id)
    return ids
