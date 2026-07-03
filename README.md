# Commodity Alpha Engine

Institutional-grade signal engine for Binance commodity-proxy perpetuals —
Natural Gas (`NATGASUSDT`), WTI Crude (`WTIUSDT`), Gold (`PAXGUSDT`), Silver
(`XAGUSDT`) — built for **quality over quantity**: at most 1–2 high-conviction
Telegram alerts per day across the whole book, sized and risk-managed like a
macro fund desk, with a validation battery that must pass before anything is
deployed.

## Design principles

1. **Few trades, high expectancy.** A hard daily signal budget (default 2),
   per-symbol cooldowns, a conviction gate (default 70/100), and hard vetoes
   (opposing higher-timeframe trend, opposed macro, sub-par R:R) mean the
   engine's default output is *silence*.
2. **Every module is evidence-backed.** Strategy selection and macro drivers
   follow the literature review in [`docs/RESEARCH.md`](docs/RESEARCH.md).
   Concepts that could not be defined precisely enough to test (order blocks,
   most ICT constructs) are excluded; the one testable analog we kept —
   failed-breakout / liquidity-sweep reversal — is implemented as a measurable
   event.
3. **No fake alignment.** Missing data (no FRED key, no EIA key, an order-flow
   feed down) shrinks the corresponding score toward zero and lowers
   conviction. The engine can never manufacture confidence out of absent data.
4. **Pessimistic execution model.** Next-bar-open fills, adverse slippage,
   taker fees, stop-before-target intrabar priority, gap-through stops filled
   at the open. Backtests are designed to under-promise.
5. **Validation is a gate, not a report.** `scripts/run_validation.py` runs
   anchored walk-forward (with purge gaps), trade bootstrap, and block
   bootstrap, and **refuses** configurations that fail its acceptance gates.

## What this is / is not

* It **produces signals and Telegram alerts**; it does not place orders.
* It has been **machinery-verified** (71 unit/integration tests, including
  lookahead canaries and conservative-fill proofs) on deterministic synthetic
  data. **Profitability has not been claimed**: run the validation battery on
  real downloaded Binance history and deploy only if it prints `ACCEPTED`.
  See [`docs/VALIDATION.md`](docs/VALIDATION.md) for the exact procedure.

## Quick start

```bash
pip install -e ".[dashboard,dev]"
cp .env.example .env          # fill in tokens; nothing is hardcoded

# 1. download real history (needs network access to Binance)
python scripts/download_data.py --days 730

# 2. validate — this decides if the config is deployable
python scripts/run_validation.py            # exit 0 = ACCEPTED, 1 = REJECTED

# 3. inspect a plain backtest
python scripts/run_backtest.py [--long-only|--short-only]

# 4. run live (only after step 2 accepts)
python scripts/run_live.py
uvicorn alpha_engine.dashboard.app:app --port 8080   # ops dashboard
```

Or with Docker:

```bash
docker compose up -d          # engine + dashboard, state on a shared volume
```

## Architecture

```
data/        Binance futures REST (klines, funding, OI, long/short), FRED, EIA,
             parquet cache with incremental upsert
features/    causal indicators (ATR, ADX, KAMA, ER, Donchian, squeeze, VWAP),
             market structure (swings, BOS, failed breakouts), order flow
             (volume delta, CVD, OI confirmation, funding z, positioning)
regime/      rule-based trend×volatility matrix + event overlays
             (compression, expansion, panic, capitulation, accumulation,
             distribution, news windows) + GMM statistical cross-check
macro/       per-instrument macro scoring: real yields, dollar, inventory
             surprises, degree days — score × coverage, stale data ignored
strategies/  TrendFollow (TSMOM pullback), CompressionBreakout,
             PanicReversion (sweep/capitulation fade), FundingFade (carry)
ensemble.py  fixed ex-ante weights → conviction 0–100, hard vetoes,
             daily budget + cooldowns
risk/        fixed-fractional risk, vol targeting, capped Kelly (cut-only),
             daily/weekly/monthly loss limits, DD circuit breaker,
             correlation buckets, loss-streak cooldown
exits.py     stop → partial at target → breakeven → 3×ATR chandelier → time stop
backtest/    event-driven engine, walk-forward with purge, Monte Carlo,
             full metric suite with Sharpe confidence intervals
live/        async engine: reconnection, heartbeat, state persistence,
             graceful degradation per feed, structured JSON logs
alerts/      Telegram formatter (entry/stop/target/R:R/size/regime/scores/why)
dashboard/   FastAPI ops view: regimes, budget, risk state, health
ml/          OPTIONAL meta-labeling veto filter (logistic, calibrated,
             purged-CV validated); ships disabled until it beats baseline
intel/       research platform: append-only Trade Intelligence DB (UUID +
             version history per trade), lifecycle analytics (MFE/MAE),
             post-trade forensics, FDR-controlled pattern discovery,
             factor attribution (IC/stability/decay/redundancy), strategy
             scorecard + statistical suspension governor, paper tracker,
             trade replay, alpha lab (gated hypothesis evaluation →
             human-review proposals), monthly research reports
```

Full details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The
closed-loop research platform (how the engine learns from every trade
without ever auto-modifying production logic) is documented in
[`docs/RESEARCH_PLATFORM.md`](docs/RESEARCH_PLATFORM.md).

## Configuration

Everything via environment variables with the `AE_` prefix (see
[`.env.example`](.env.example)). No secrets in source, ever. Key knobs:

| Variable | Default | Meaning |
|---|---|---|
| `AE_MIN_CONVICTION` | 70 | signal gate, 0–100 |
| `AE_MAX_SIGNALS_PER_DAY` | 2 | hard daily budget across all symbols |
| `AE_MIN_EXPECTED_RR` | 1.8 | veto below this reward:risk |
| `AE_RISK_PER_TRADE_PCT` | 0.75 | equity % risked at the stop |
| `AE_MAX_DRAWDOWN_HALT_PCT` | 12 | circuit breaker (manual reset) |
| `AE_TELEGRAM_BOT_TOKEN` / `AE_TELEGRAM_CHAT_ID` | — | alerts channel |
| `AE_FRED_API_KEY` / `AE_EIA_API_KEY` | — | macro drivers (optional) |

## Testing

```bash
python -m pytest tests/ -q        # 71 tests
ruff check src tests scripts
```

The suite enforces the properties that matter for honesty: truncation
invariance (no lookahead) at the feature, regime and full-backtest level;
stop-before-target fill priority; gap-through stops at the open; loss limits
and circuit breakers; walk-forward folds that never overlap and always purge;
Monte Carlo that flags losing books as losing.
