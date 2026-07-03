"""Live signal engine.

Async loop per closed signal-timeframe bar:

1. refresh klines (signal + context timeframes), order-flow feeds, and —
   on a slower cadence — macro series;
2. rebuild features/regimes causally and evaluate the router;
3. pass survivors through budget + risk manager, size them, alert.

Operational properties: exponential-backoff reconnection lives in the
data client; the engine additionally wraps each cycle so a feed failure
degrades that cycle instead of killing the process. State (budget, risk
manager, last alert ids) is persisted to disk after every mutation and
reloaded on start, so restarts are idempotent. A heartbeat file + status
dict are exposed for the dashboard and container healthchecks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import signal as os_signal
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..alerts.telegram import TelegramAlerter, format_signal
from ..config import Settings
from ..data.binance import BinanceFutures
from ..data.eia import fetch_inventory_surprises
from ..data.fred import fetch_macro_series
from ..data.store import ParquetStore
from ..ensemble import SignalBudget
from ..instruments import get_instrument
from ..intel.db import TradeIntelDB
from ..intel.paper import PaperTracker
from ..intel.scorecard import Governor
from ..intel.snapshot import build_signal_snapshot
from ..macro.score import MacroInputs, score_instrument
from ..risk.limits import RiskConfig, RiskManager
from ..risk.sizing import SizingInputs, position_size
from ..router import Router, SymbolData

log = logging.getLogger(__name__)

MACRO_REFRESH_S = 6 * 3600
LOOKBACK_BARS = 24 * 120  # 120 days of 1h bars for feature warm-up


class LiveEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = ParquetStore(settings.data_dir)
        self.client = BinanceFutures(settings)
        self.router = Router(min_expected_rr=settings.min_expected_rr)
        self.alerter = TelegramAlerter(settings.telegram_bot_token, settings.telegram_chat_id)
        self.state_path = Path(settings.state_dir) / "engine_state.json"
        self.heartbeat_path = Path(settings.state_dir) / "heartbeat"
        self.status: dict = {"started_at": None, "last_cycle": None, "errors": 0, "signals_sent": 0,
                             "regimes": {}, "last_error": ""}
        self._macro_inputs = MacroInputs()
        self._macro_refreshed: float = 0.0
        self._stop = asyncio.Event()
        self.intel = TradeIntelDB(settings.intel_db_path)
        self._load_state()

    # ------------------------------------------------------------------ state

    def _load_state(self) -> None:
        risk_cfg = RiskConfig(
            max_daily_loss_pct=self.settings.max_daily_loss_pct,
            max_weekly_loss_pct=self.settings.max_weekly_loss_pct,
            max_monthly_loss_pct=self.settings.max_monthly_loss_pct,
            max_drawdown_halt_pct=self.settings.max_drawdown_halt_pct,
            max_portfolio_risk_pct=self.settings.max_portfolio_risk_pct,
            max_correlated_positions=self.settings.max_correlated_positions,
            loss_streak_cooldown_after=self.settings.loss_streak_cooldown_after,
            loss_streak_cooldown_hours=self.settings.loss_streak_cooldown_hours,
        )
        if self.state_path.exists():
            raw = json.loads(self.state_path.read_text())
            self.budget = SignalBudget.from_state(
                raw.get("budget", {}),
                max_per_day=self.settings.max_signals_per_day,
                cooldown_hours=self.settings.per_symbol_cooldown_hours,
            )
            self.risk = RiskManager.from_state(raw["risk"], risk_cfg) if "risk" in raw else RiskManager(
                config=risk_cfg, equity=self.settings.account_equity
            )
            self.paper = PaperTracker.from_state(raw.get("paper", {}), self.intel)
            self.governor = Governor.from_state(
                raw.get("governor", {}),
                window=self.settings.governor_window,
                min_trades=self.settings.governor_min_trades,
            )
            log.info("restored state from %s", self.state_path)
        else:
            self.budget = SignalBudget(
                max_per_day=self.settings.max_signals_per_day,
                cooldown_hours=self.settings.per_symbol_cooldown_hours,
            )
            self.risk = RiskManager(config=risk_cfg, equity=self.settings.account_equity)
            self.paper = PaperTracker(self.intel)
            self.governor = Governor(
                window=self.settings.governor_window,
                min_trades=self.settings.governor_min_trades,
            )

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps({
            "budget": self.budget.to_state(), "risk": self.risk.to_state(),
            "paper": self.paper.to_state(), "governor": self.governor.to_state(),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }, default=str))

    # ------------------------------------------------------------------ data

    async def _refresh_symbol(self, symbol: str) -> SymbolData | None:
        s = self.settings
        tf = s.signal_timeframe
        last = self.store.last_timestamp("klines", symbol, tf)
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        start_ms = int(last.timestamp() * 1000) if last is not None else now_ms - LOOKBACK_BARS * 3_600_000
        fresh = await self.client.klines_range(symbol, tf, start_ms, now_ms)
        df = self.store.upsert(fresh, "klines", symbol, tf) if not fresh.empty else self.store.load(
            "klines", symbol, tf
        )
        if df.empty or len(df) < 300:
            log.warning("%s: insufficient kline history (%d bars)", symbol, len(df))
            return None
        df = df.iloc[:-1]  # drop the still-forming bar; decide on closed bars only

        context: dict = {}
        try:
            context["funding"] = await self.client.funding_history(symbol)
            context["oi"] = await self.client.open_interest_hist(symbol)
            context["ls_ratio"] = await self.client.top_long_short_ratio(symbol)
        except Exception as exc:  # noqa: BLE001 — orderflow is optional per cycle
            log.warning("%s: orderflow feeds unavailable this cycle: %s", symbol, exc)

        data = SymbolData(symbol=symbol, df=df.tail(LOOKBACK_BARS), context=context)
        for htf in s.context_timeframes:
            hlast = self.store.last_timestamp("klines", symbol, htf)
            hstart = int(hlast.timestamp() * 1000) if hlast is not None else now_ms - 400 * 86_400_000
            hfresh = await self.client.klines_range(symbol, htf, hstart, now_ms)
            hdf = self.store.upsert(hfresh, "klines", symbol, htf) if not hfresh.empty else self.store.load(
                "klines", symbol, htf
            )
            if not hdf.empty:
                data.attach_htf(htf, hdf.iloc[:-1])
        return data

    async def _refresh_macro(self) -> None:
        loop_time = asyncio.get_event_loop().time()
        if loop_time - self._macro_refreshed < MACRO_REFRESH_S and self._macro_refreshed > 0:
            return
        s = self.settings
        try:
            series = await fetch_macro_series(s.fred_api_key)
            self._macro_inputs.real_yield_10y = series.get("real_yield_10y")
            self._macro_inputs.dollar_index = series.get("dollar_index")
            self._macro_inputs.energy_inventory_surprise = await fetch_inventory_surprises(s.eia_api_key)
            self._macro_refreshed = loop_time
            log.info("macro refreshed: fred=%d series, inventory=%s",
                     len(series), self._macro_inputs.energy_inventory_surprise)
        except Exception as exc:  # noqa: BLE001
            log.warning("macro refresh failed (will retry next cadence): %s", exc)

    # ------------------------------------------------------------------ cycle

    async def cycle(self) -> None:
        await self._refresh_macro()
        now = pd.Timestamp.now(tz="UTC")
        for symbol in self.settings.symbols:
            try:
                data = await self._refresh_symbol(symbol)
            except Exception as exc:  # noqa: BLE001
                self.status["errors"] += 1
                self.status["last_error"] = f"{symbol}: {exc}"
                log.error("%s: data refresh failed: %s", symbol, exc)
                continue
            if data is None:
                continue

            i = len(data.df) - 1
            regime_row = data.regimes.iloc[i]
            self.status["regimes"][symbol] = {
                "trend": regime_row["trend"], "vol": regime_row["vol"],
                "overlay": regime_row["overlay"], "as_of": str(data.df.index[i]),
            }

            # advance open paper trades with the newly completed bars
            closed = self.paper.update(symbol, data.df, data.features["atr"])
            if closed:
                self._on_paper_closes(now)

            macro = score_instrument(get_instrument(symbol), self._macro_inputs, now)
            scored = self.router.evaluate(data, i, macro)
            if scored is None or scored.vetoed:
                continue
            if not self.governor.allows(scored.signal.strategy):
                log.warning("%s signal from suspended strategy %s dropped (%s)",
                            symbol, scored.signal.strategy,
                            self.governor.suspended.get(scored.signal.strategy, ""))
                continue
            if scored.conviction < self.settings.min_conviction:
                log.info("%s candidate below conviction gate (%.0f < %.0f)",
                         symbol, scored.conviction, self.settings.min_conviction)
                continue
            allowed, why = self.budget.allow(scored.signal)
            if not allowed:
                log.info("%s signal suppressed: %s", symbol, why)
                continue

            sig = scored.signal
            rv = data.features["rv"].iloc[i]
            qty, sizing_diag = position_size(SizingInputs(
                equity=self.risk.equity, entry=sig.entry, stop=sig.stop,
                risk_per_trade_pct=self.settings.risk_per_trade_pct,
                instrument_annual_vol=float(rv) if pd.notna(rv) else 0.0,
                annual_vol_target=self.settings.annual_vol_target_pct / 100,
                kelly_cap=self.settings.kelly_cap,
                max_notional_usd=self.settings.max_notional_usd,
                min_notional_usd=self.settings.min_notional_usd,
            ))
            risk_amount = qty * abs(sig.entry - sig.stop)
            ok, reason = self.risk.can_open(symbol, risk_amount, [], [], now)
            if not ok:
                log.warning("%s signal blocked by risk manager: %s", symbol, reason)
                continue

            text = format_signal(
                scored, qty,
                regime_label=f"{regime_row['trend']}|{regime_row['vol']}"
                             + (f"|{regime_row['overlay']}" if regime_row["overlay"] != "none" else ""),
                macro_score=macro.effective,
                display_name=get_instrument(symbol).display,
            )
            sent = await self.alerter.send(text)
            self.budget.commit(sig)

            # every alert becomes a research sample: full snapshot + paper tracking
            snapshot = build_signal_snapshot(
                data, i, scored, macro,
                sizing=sizing_diag,
                account={"equity": self.risk.equity, "risk_amount": risk_amount,
                         "risk_pct": self.settings.risk_per_trade_pct},
                execution={"alert_sent": bool(sent),
                           "assumed_slippage_bps": self.settings.slippage_bps,
                           "assumed_fee_bps": self.settings.taker_fee_bps},
            )
            trade_id = self.intel.new_trade(snapshot, stage="signal")
            self.paper.open_trade(trade_id, snapshot, qty)

            self.status["signals_sent"] += int(sent)
            self._save_state()
            log.info("signal sent: %s %s conviction=%.0f trade_id=%s",
                     "LONG" if sig.direction > 0 else "SHORT", symbol,
                     scored.conviction, trade_id[:8])

        self.status["last_cycle"] = datetime.now(timezone.utc).isoformat()
        self.status["open_paper_trades"] = len(self.paper.open)
        self.status["suspended_strategies"] = dict(self.governor.suspended)
        self._heartbeat()

    def _on_paper_closes(self, now: pd.Timestamp) -> None:
        """After paper closes: refresh the governor from the intel DB and
        persist. Suspension is a risk control; it never adds logic."""
        records = [v.payload for v in self.intel.latest_all(stage="forensics")]
        self.governor.refresh(records, now.isoformat())
        self._save_state()

    def _heartbeat(self) -> None:
        self.heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
        self.heartbeat_path.write_text(datetime.now(timezone.utc).isoformat())
        (Path(self.settings.state_dir) / "status.json").write_text(json.dumps(self.status))

    # ------------------------------------------------------------------ loop

    async def run_forever(self) -> None:
        self.status["started_at"] = datetime.now(timezone.utc).isoformat()
        loop = asyncio.get_event_loop()
        for signame in ("SIGINT", "SIGTERM"):
            try:
                loop.add_signal_handler(getattr(os_signal, signame), self._stop.set)
            except NotImplementedError:
                pass
        log.info("live engine started: symbols=%s tf=%s", self.settings.symbols,
                 self.settings.signal_timeframe)
        while not self._stop.is_set():
            try:
                await self.cycle()
            except Exception as exc:  # noqa: BLE001 — engine must survive any cycle error
                self.status["errors"] += 1
                self.status["last_error"] = str(exc)
                log.exception("cycle failed: %s", exc)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.settings.poll_interval_s)
            except asyncio.TimeoutError:
                pass
        await self.client.aclose()
        self._save_state()
        log.info("live engine stopped cleanly")
