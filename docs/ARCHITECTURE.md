# Architecture

## Data flow

```
Binance fapi ──klines/funding/OI/LS──▶ ParquetStore ──▶ SymbolData
FRED / EIA  ──daily/weekly───────────▶ MacroInputs  ──▶ MacroScore (per instrument)
                                          │
SymbolData ──▶ feature_frame ──▶ regime classify ──▶ strategies (regime-gated)
                                          │                │ candidates
                                          ▼                ▼
                              Router.evaluate ──▶ ensemble.score_signal
                                                      │  conviction + vetoes
                                                      ▼
                                    SignalBudget ─▶ RiskManager ─▶ sizing
                                                      │
                                       backtest: engine.py fills @ next open
                                       live:     Telegram alert + state save
```

The **same Router** object drives backtests and the live engine — the code
path that was validated is the code path that alerts.

## Causality discipline

* every indicator uses trailing windows only; Donchian channels are
  shifted one bar so a breakout can never reference its own bar;
* swing points carry a `confirmed_at` bar; structure state is built from
  swings *already confirmed* at evaluation time;
* higher-timeframe context uses only HTF bars whose **close time**
  (`stamp + timeframe`) is ≤ the current signal bar — a forming 4h/1d bar
  is never consulted;
* the live engine drops the still-forming signal bar (`df.iloc[:-1]`);
* the backtester fills at the *next* bar's open with adverse slippage.

Enforced by tests: truncation-invariance canaries at the feature, regime,
and whole-backtest level (`test_no_lookahead_truncation_invariance`).

## Live engine operational model

* one async process; each cycle wraps every feed call so a failing feed
  degrades that cycle (score shrinks to neutral) instead of crashing;
* REST client: exponential backoff, 429/418 handling, minimum call gap;
* state (`SignalBudget`, `RiskManager`) is JSON-persisted after every
  mutation; restart-safe and idempotent — a container bounce cannot double
  the daily budget or forget a cooldown;
* heartbeat file + `status.json` consumed by the dashboard's `/health`
  (503 when stale ⇒ container healthcheck restarts the engine);
* logs are structured JSON for ingestion.

The dashboard is a separate process/container sharing the state volume:
a dashboard crash cannot affect signal generation.

## Failure-mode inventory

| Failure | Behavior |
|---|---|
| Binance REST down | retries w/ backoff; cycle skipped; heartbeat stalls → healthcheck restart |
| Orderflow endpoints down | orderflow score → neutral, conviction drops (harder to alert, never easier) |
| FRED/EIA missing or stale | macro coverage → 0, macro contribution → 0 |
| Telegram down | 3 retries w/ backoff; alert logged; engine continues |
| Process killed mid-cycle | state restored on boot; budget/cooldowns intact |
| Drawdown breach | RiskManager halts all new signals until manual state reset |

## Extension points

* new instrument: add to `instruments.INSTRUMENTS` with macro betas +
  seasonal months; everything else is generic;
* new strategy: subclass `Strategy`, declare allowed regimes, return
  `Signal` candidates; the ensemble/veto/budget/risk pipeline applies
  unchanged — a new strategy cannot bypass the quality gates;
* new macro driver: extend `MacroInputs` + `score_instrument`; the
  coverage mechanism automatically handles its absence.
