"""Event-driven backtest engine.

Execution model (deliberately pessimistic):

* signals are generated on bar close at t, filled at the OPEN of t+1
  plus slippage (bps, adverse) plus taker fee;
* if both stop and target lie inside one bar, the stop fills first;
* stops that gap through fill at the bar open (worse price), not at the
  stop level;
* exits pay slippage and fees too;
* the risk manager and signal budget run exactly as in live.

The engine never reads bar t+1 (or later) when deciding at t — enforced
by tests/test_backtest_engine.py (lookahead canary).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from ..ensemble import ScoredSignal, SignalBudget
from ..exits import ExitEngine, Position
from ..macro.score import MacroScore
from ..risk.limits import RiskConfig, RiskManager
from ..risk.sizing import SizingInputs, position_size
from ..router import Router, SymbolData
from .metrics import Report, TradeRecord, build_report

log = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    initial_equity: float = 10_000.0
    taker_fee_bps: float = 5.0
    slippage_bps: float = 3.0
    risk_per_trade_pct: float = 0.75
    annual_vol_target: float = 0.12
    min_conviction: float = 70.0
    min_expected_rr: float = 1.8
    max_signals_per_day: int = 2
    cooldown_hours: float = 12.0
    risk: RiskConfig = field(default_factory=RiskConfig)
    periods_per_year: int = 24 * 365


@dataclass
class _OpenTrade:
    position: Position
    scored: ScoredSignal
    entry_fee: float
    risk_amount: float
    realized: float = 0.0


class Backtester:
    def __init__(self, config: BacktestConfig, router: Router | None = None,
                 exit_engine: ExitEngine | None = None):
        self.config = config
        self.router = router or Router(min_expected_rr=config.min_expected_rr)
        self.exits = exit_engine or ExitEngine()

    def run(
        self,
        data: dict[str, SymbolData],
        macro_by_time: dict[str, dict[pd.Timestamp, MacroScore]] | None = None,
    ) -> tuple[Report, list[TradeRecord], pd.Series]:
        cfg = self.config
        fee = cfg.taker_fee_bps / 10_000
        slip = cfg.slippage_bps / 10_000

        # unified clock across symbols
        all_times = sorted(set().union(*[set(d.df.index) for d in data.values()]))
        index_pos = {sym: {t: i for i, t in enumerate(d.df.index)} for sym, d in data.items()}

        risk_mgr = RiskManager(config=cfg.risk, equity=cfg.initial_equity)
        budget = SignalBudget(max_per_day=cfg.max_signals_per_day, cooldown_hours=cfg.cooldown_hours)
        open_trades: dict[str, _OpenTrade] = {}
        pending: dict[str, ScoredSignal] = {}  # fills at next bar open
        trades: list[TradeRecord] = []
        equity_points: list[tuple[pd.Timestamp, float]] = []
        bars_in_market = 0

        for t in all_times:
            # ---- 1. fill pending entries at this bar's open -----------------
            for sym, scored in list(pending.items()):
                d = data[sym]
                i = index_pos[sym].get(t)
                if i is None:
                    continue
                del pending[sym]
                sig = scored.signal
                open_px = float(d.df["open"].iloc[i]) * (1 + sig.direction * slip)
                stop_dist = abs(open_px - sig.stop)
                if stop_dist <= 0:
                    continue
                rv = d.features["rv"].iloc[max(0, i - 1)]
                qty, diag = position_size(SizingInputs(
                    equity=risk_mgr.equity, entry=open_px, stop=sig.stop,
                    risk_per_trade_pct=cfg.risk_per_trade_pct,
                    instrument_annual_vol=float(rv) if pd.notna(rv) else 0.0,
                    annual_vol_target=cfg.annual_vol_target,
                ))
                if qty <= 0:
                    continue
                risk_amount = qty * stop_dist
                ok, reason = risk_mgr.can_open(
                    sym, risk_amount,
                    [ot.position for ot in open_trades.values()],
                    [ot.risk_amount for ot in open_trades.values()], t,
                )
                if not ok:
                    log.debug("blocked %s at %s: %s", sym, t, reason)
                    continue
                entry_fee = qty * open_px * fee
                pos = Position(
                    symbol=sym, direction=sig.direction, entry=open_px,
                    stop=sig.stop, target=sig.target, qty=qty,
                    opened_at=t, strategy=sig.strategy,
                )
                open_trades[sym] = _OpenTrade(pos, scored, entry_fee, risk_amount)
                budget.commit(sig)

            # ---- 2. process exits on this completed bar ---------------------
            for sym, ot in list(open_trades.items()):
                d = data[sym]
                i = index_pos[sym].get(t)
                if i is None:
                    continue
                bar = d.df.iloc[i]
                atr = float(d.features["atr"].iloc[i]) if pd.notna(d.features["atr"].iloc[i]) else 0.0
                pos = ot.position
                initial_qty = pos.qty
                events = self.exits.on_bar(pos, bar, atr, t)
                for ev in events:
                    fill = ev.price * (1 - pos.direction * slip)
                    gross = pos.direction * (fill - pos.entry) * ev.qty
                    fees = ev.qty * fill * fee + ot.entry_fee * (ev.qty / max(initial_qty, 1e-12))
                    pnl = gross - fees
                    ot.realized += pnl
                    if ev.closes_position:
                        total_pnl = ot.realized
                        r_mult = total_pnl / ot.risk_amount if ot.risk_amount > 0 else 0.0
                        trades.append(TradeRecord(
                            symbol=sym, strategy=pos.strategy, direction=pos.direction,
                            entry_time=pos.opened_at, exit_time=t, entry=pos.entry,
                            exit=fill, qty=ev.qty, pnl=total_pnl, r_multiple=r_mult,
                            exit_kind=ev.kind, conviction=ot.scored.conviction,
                        ))
                        risk_mgr.on_trade_closed(total_pnl, t)
                        del open_trades[sym]
                        break
                    else:
                        risk_mgr.on_trade_closed(pnl, t)  # partial realizes P&L

            # ---- 3. generate new signals on bar close ------------------------
            for sym, d in data.items():
                i = index_pos[sym].get(t)
                if i is None or sym in open_trades or sym in pending:
                    continue
                macro = None
                if macro_by_time and sym in macro_by_time:
                    macro = macro_by_time[sym].get(t)
                scored = self.router.evaluate(d, i, macro)
                if scored is None or scored.vetoed or scored.conviction < cfg.min_conviction:
                    continue
                allowed, _ = budget.allow(scored.signal)
                if not allowed:
                    continue
                pending[sym] = scored

            # ---- 4. mark equity ------------------------------------------------
            unrealized = 0.0
            for sym, ot in open_trades.items():
                i = index_pos[sym].get(t)
                if i is None:
                    continue
                close = float(data[sym].df["close"].iloc[i])
                unrealized += ot.position.direction * (close - ot.position.entry) * ot.position.qty
                unrealized += ot.realized  # partial P&L already in equity via risk_mgr
            # equity = realized (risk_mgr.equity) + unrealized on open qty
            mtm = risk_mgr.equity + sum(
                ot.position.direction
                * (float(data[s].df["close"].iloc[index_pos[s][t]]) - ot.position.entry)
                * ot.position.qty
                for s, ot in open_trades.items() if t in index_pos[s]
            )
            equity_points.append((t, mtm))
            if open_trades:
                bars_in_market += 1

        equity = pd.Series(
            [e for _, e in equity_points],
            index=pd.DatetimeIndex([t for t, _ in equity_points]),
            name="equity",
        )
        report = build_report(equity, trades, cfg.periods_per_year, bars_in_market)
        return report, trades, equity
