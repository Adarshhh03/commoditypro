"""Exit engine.

Applied bar-by-bar to open positions, in priority order:

1. hard stop (initial: strategy stop; may only tighten, never widen)
2. profit target (partial: half off at target, trail the rest)
3. breakeven move once +1R is reached
4. chandelier trail (3 ATR from the favorable extreme) after partial
5. time stop: exit if neither stop nor +1R within `max_hold_bars`

All rules are deterministic and use only completed-bar information.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Position:
    symbol: str
    direction: int
    entry: float
    stop: float
    target: float
    qty: float
    opened_at: pd.Timestamp
    strategy: str
    initial_risk: float = field(init=False)
    partial_done: bool = False
    breakeven_done: bool = False
    extreme: float = field(init=False)
    bars_held: int = 0

    def __post_init__(self):
        self.initial_risk = abs(self.entry - self.stop)
        self.extreme = self.entry


@dataclass
class ExitEvent:
    time: pd.Timestamp
    price: float
    qty: float
    kind: str  # "stop" | "target_partial" | "trail" | "time"
    closes_position: bool


class ExitEngine:
    def __init__(self, trail_atr_mult: float = 3.0, max_hold_bars: int = 72,
                 partial_fraction: float = 0.5):
        self.trail_atr_mult = trail_atr_mult
        self.max_hold_bars = max_hold_bars
        self.partial_fraction = partial_fraction

    def on_bar(self, pos: Position, bar: pd.Series, atr: float, time: pd.Timestamp) -> list[ExitEvent]:
        """Process one completed bar. Intrabar priority is conservative:
        if both stop and target are inside the bar's range, the stop is
        assumed to fill first (worst case)."""
        events: list[ExitEvent] = []
        d = pos.direction
        pos.bars_held += 1
        high, low = float(bar["high"]), float(bar["low"])

        # 1. stop first (conservative ordering)
        stop_hit = low <= pos.stop if d > 0 else high >= pos.stop
        if stop_hit:
            # gap-through handling: fill at the worse of stop or bar open
            open_px = float(bar["open"])
            gapped = open_px < pos.stop if d > 0 else open_px > pos.stop
            fill = open_px if gapped else pos.stop
            events.append(ExitEvent(time, fill, pos.qty, "stop", closes_position=True))
            return events

        # 2. partial target
        if not pos.partial_done:
            target_hit = high >= pos.target if d > 0 else low <= pos.target
            if target_hit:
                part_qty = pos.qty * self.partial_fraction
                pos.qty -= part_qty
                pos.partial_done = True
                pos.stop = pos.entry  # runner protected at breakeven
                pos.breakeven_done = True
                events.append(ExitEvent(time, pos.target, part_qty, "target_partial", closes_position=False))

        # 3. breakeven once +1R traded
        if not pos.breakeven_done:
            one_r = pos.entry + d * pos.initial_risk
            reached = high >= one_r if d > 0 else low <= one_r
            if reached:
                pos.stop = pos.entry if d > 0 else pos.entry
                pos.breakeven_done = True

        # 4. chandelier trail from the favorable extreme (tighten-only)
        pos.extreme = max(pos.extreme, high) if d > 0 else min(pos.extreme, low)
        trail = pos.extreme - d * self.trail_atr_mult * atr
        if d > 0:
            pos.stop = max(pos.stop, trail)
        else:
            pos.stop = min(pos.stop, trail)

        # 5. time stop
        if pos.bars_held >= self.max_hold_bars and not pos.partial_done:
            events.append(ExitEvent(time, float(bar["close"]), pos.qty, "time", closes_position=True))
            return events

        return events
