# Validation Protocol

## Status — read this first

The engine's **machinery** is verified: 71 tests covering causality
(no-lookahead truncation invariance at three levels), conservative fill
semantics, cost accounting, risk limits, walk-forward split integrity
(purged, non-overlapping), Monte Carlo correctness (a losing book must
look losing), ensemble vetoes, budget/cooldown state, and alert content.

**No profitability claim is made in this repository.** The build
environment has no Binance network access, and we do not publish synthetic
"performance". Synthetic data is used only to verify correctness
properties of the machinery — that is what it can prove, and all it can
prove. Deployment is gated on the procedure below, run on real data.

## Procedure (run before any deployment)

```bash
# 1. Real history — 2 years minimum
python scripts/download_data.py --days 730

# 2. The battery
python scripts/run_validation.py
```

`run_validation.py` performs:

1. **Anchored walk-forward** (default 4 folds, 200-bar purge gap between
   train and test per López de Prado's purged-CV argument). The parameter
   grid is deliberately tiny — conviction gate ∈ {65, 70, 75} and risk
   fraction ∈ {0.5, 0.75} only. Strategy internals (channel lengths, ATR
   multiples, RSI thresholds) are **never** walk-forward tuned; they are
   fixed at literature-standard values. Tuning them per-fold on one asset
   class is how curve fitting starts.
2. **Trade bootstrap** (5000 resamples of OOS R-multiples): distribution of
   terminal return, max drawdown, losing streaks, P(DD > 25%).
3. **Stationary block bootstrap** (Politis–Romano) of the OOS equity-curve
   returns for Sharpe confidence intervals that respect autocorrelation.

### Acceptance gates (all must pass; the script exits non-zero otherwise)

| Gate | Requirement |
|---|---|
| G1 | OOS Sharpe > 0.5 **and** OOS expectancy > 0 R |
| G2 | OOS profit factor > 1.15 |
| G3 | bootstrap p5 terminal return > −5%; P(maxDD > 25%) < 5% |
| G4 | block-bootstrap Sharpe 5th percentile > 0 |
| G5 | ≥ 30 OOS trades (fewer = insufficient evidence = reject) |

## Rules of engagement for future changes

1. Any change to strategies, features, weights, or gates must re-run the
   battery; merge only on `ACCEPTED` **with the change** and either an
   improved OOS Sharpe/expectancy/maxDD or a defensible robustness
   argument. Complexity that doesn't move OOS numbers gets reverted.
2. The ensemble weights in `ensemble.py` are fixed ex-ante. If you must
   revisit them, do it on the *train* side of walk-forward only, and
   count the extra degrees of freedom against yourself (deflated Sharpe /
   Bailey & López de Prado if you want to be exact).
3. The ML meta-filter stays `AE_ML_FILTER_ENABLED=false` until
   `purged_walkforward_auc ≥ 0.55` on ≥ 100 real closed signals AND the
   filtered book beats the unfiltered book OOS. `compare_to_baseline()`
   encodes the first check.
4. Never validate on the same window twice while iterating ("the
   out-of-sample set you peeked at is in-sample now"). Keep the most
   recent 6 months untouched as the final holdout before go-live.
5. Paper-trade the live engine ≥ 4 weeks and reconcile alert prices vs
   realized fills; slippage worse than the modeled 3 bps must be fed back
   into the config before capital.
