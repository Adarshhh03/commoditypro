"""Paper tracker: closes the live feedback loop without an execution venue.

The live engine emits alerts, not orders. To learn from every signal we
track each alerted trade as a paper position governed by the SAME exit
engine used in backtests, updated from completed bars each cycle. When a
paper position closes, the tracker writes lifecycle, outcome and
forensics versions to the intel DB — turning every alert into a research
sample with real market follow-through.

State is JSON-persisted so restarts never lose an open paper trade.
"""

from __future__ import annotations

import logging

import pandas as pd

from ..exits import ExitEngine, Position
from .db import TradeIntelDB
from .forensics import forensic_report
from .lifecycle import compute_lifecycle

log = logging.getLogger(__name__)


class PaperTracker:
    def __init__(self, db: TradeIntelDB, exit_engine: ExitEngine | None = None):
        self.db = db
        self.exits = exit_engine or ExitEngine()
        self.open: dict[str, dict] = {}  # trade_id -> position state

    # ------------------------------------------------------------ lifecycle

    def open_trade(self, trade_id: str, payload: dict, qty: float) -> None:
        dec = payload["decision"]
        self.open[trade_id] = {
            "symbol": payload["symbol"],
            "direction": int(payload["direction"]),
            "entry": float(dec["entry"]),
            "stop": float(dec["stop"]),
            "target": float(dec["target"]),
            "qty": float(qty),
            "opened_at": payload["signal_time"],
            "strategy": payload["strategy"],
            "last_bar": payload["signal_time"],
            "pos": None,  # rebuilt lazily from state
            "realized_r": 0.0,
        }

    def _position(self, st: dict) -> Position:
        if st["pos"] is None:
            st["pos"] = Position(
                symbol=st["symbol"], direction=st["direction"], entry=st["entry"],
                stop=st["stop"], target=st["target"], qty=st["qty"],
                opened_at=pd.Timestamp(st["opened_at"]), strategy=st["strategy"],
            )
        return st["pos"]

    def update(self, symbol: str, bars: pd.DataFrame, atr: pd.Series) -> list[str]:
        """Feed completed bars; returns trade_ids closed this update."""
        closed: list[str] = []
        for trade_id, st in list(self.open.items()):
            if st["symbol"] != symbol:
                continue
            pos = self._position(st)
            new_bars = bars.loc[bars.index > pd.Timestamp(st["last_bar"])]
            for t, bar in new_bars.iterrows():
                a = float(atr.loc[t]) if t in atr.index and pd.notna(atr.loc[t]) else 0.0
                events = self.exits.on_bar(pos, bar, a, t)
                st["last_bar"] = t.isoformat()
                done = False
                for ev in events:
                    r_piece = (pos.direction * (ev.price - pos.entry) * ev.qty) / (
                        pos.initial_risk * st["qty"]
                    ) if pos.initial_risk > 0 else 0.0
                    st["realized_r"] += r_piece
                    if ev.closes_position:
                        self._finalize(trade_id, st, bars, t, ev.price, ev.kind)
                        closed.append(trade_id)
                        done = True
                        break
                if done:
                    break
        for tid in closed:
            self.open.pop(tid, None)
        return closed

    def _finalize(self, trade_id: str, st: dict, bars: pd.DataFrame,
                  exit_time: pd.Timestamp, exit_price: float, exit_kind: str) -> None:
        latest = self.db.latest(trade_id)
        if latest is None:
            log.warning("paper close for unknown trade %s", trade_id)
            return
        payload = dict(latest.payload)
        entry_time = pd.Timestamp(st["opened_at"])
        window = bars.loc[(bars.index >= entry_time) & (bars.index <= exit_time)]
        pos = self._position(st)
        r = float(st["realized_r"])
        payload["outcome"] = {
            "r_multiple": r,
            "win": r > 0,
            "exit_time": exit_time.isoformat(),
            "exit_price": float(exit_price),
            "exit_reason": exit_kind,
            "net_pnl": float(r * pos.initial_risk * st["qty"]),
        }
        if not window.empty and pos.initial_risk > 0:
            payload["lifecycle"] = compute_lifecycle(
                window, st["direction"], st["entry"], pos.initial_risk, r
            ).to_dict()
        self.db.append_version(trade_id, payload, stage="exit")
        payload["forensics"] = forensic_report(payload)
        self.db.append_version(trade_id, payload, stage="forensics")
        log.info("paper trade %s closed: %s %+0.2fR (%s)", trade_id[:8], st["symbol"], r, exit_kind)

    # ------------------------------------------------------------- state

    def to_state(self) -> dict:
        out = {}
        for tid, st in self.open.items():
            pos = st.get("pos")
            out[tid] = {k: v for k, v in st.items() if k != "pos"}
            if pos is not None:
                out[tid]["pos_state"] = {
                    "stop": pos.stop, "qty": pos.qty, "extreme": pos.extreme,
                    "partial_done": pos.partial_done, "breakeven_done": pos.breakeven_done,
                    "bars_held": pos.bars_held,
                }
        return out

    @classmethod
    def from_state(cls, state: dict, db: TradeIntelDB, exit_engine: ExitEngine | None = None) -> "PaperTracker":
        pt = cls(db, exit_engine)
        for tid, st in state.items():
            pos_state = st.pop("pos_state", None)
            st["pos"] = None
            pt.open[tid] = st
            if pos_state:
                pos = pt._position(st)
                pos.stop = pos_state["stop"]
                pos.qty = pos_state["qty"]
                pos.extreme = pos_state["extreme"]
                pos.partial_done = pos_state["partial_done"]
                pos.breakeven_done = pos_state["breakeven_done"]
                pos.bars_held = pos_state["bars_held"]
        return pt
