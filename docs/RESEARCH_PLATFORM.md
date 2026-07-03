# The Research Platform (closed feedback loop)

Phase 2 turns the engine into a system that learns from every trade
without ever letting learning corrupt production. The loop:

```
market data → signal → alert → paper/live outcome
     ↑                              ↓
     │                    Trade Intelligence DB (append-only)
     │                              ↓
     │            lifecycle → forensics → attribution → patterns
     │                              ↓
     │                     hypothesis generation (alpha lab)
     │                              ↓
     │              purged walk-forward + paired bootstrap gates
     │                              ↓
     └──── human-reviewed config change  ←  proposal file (accepted only)
```

## Separation of powers — what may change what

| Layer | May it alter live behavior? |
|---|---|
| Intel DB, forensics, replay, report | Never — observation only |
| Pattern discovery, attribution | Never — produces research leads |
| Alpha lab | Never directly — writes `state/proposals/*.md` after passing gates; a human applies the change in a reviewed, revertible git commit |
| Governor | **Suspend only.** May stop routing signals from a strategy whose rolling expectancy is statistically negative (one-sided 95% bound < 0, n ≥ 30). This is a risk control in the same class as the drawdown breaker: it can remove risk, never add behavior. Suspension auto-reverses when the statistics recover and every action is logged. |

This is the enforcement of "the engine must never modify production
logic automatically" while still becoming smarter after every trade:
*knowledge* accumulates automatically; *behavior* changes only through
gated, versioned, reversible promotions.

## Trade Intelligence DB (`intel/db.py`)

* SQLite, WAL, **INSERT-only** — UPDATE/DELETE are blocked by SQL
  triggers, so even buggy code cannot rewrite history.
* Every trade: UUID; every change: a new version row
  (signal → exit → forensics), old versions immortal.
* Full JSON snapshot per version; any field queryable via
  `query_json('$.context.regime.trend', '=', 'strong_trend')`; hot
  fields mirrored to indexed columns.
* The snapshot (`intel/snapshot.py`) records only what the engine
  actually measured: regime, HTF states, the full non-redundant feature
  vector, order-flow readings, macro components with coverage, every
  ensemble component, veto reasons, sizing diagnostics, and execution
  assumptions. Fields the engine did not measure are absent — never
  imputed.

## Outcome capture

The live engine emits alerts, not orders, so outcomes are captured by a
**paper tracker** (`intel/paper.py`) that runs the *identical* exit
engine on completed bars and writes lifecycle + outcome + forensics
versions when the bracket resolves. When real execution is added later,
actual fills simply replace paper fills in the same schema (the
`execution` block already carries slippage/fee fields for
reconciliation).

## Analytics (all read-only)

* **Lifecycle** — MFE/MAE (price/R), time-to-first-profit/±1R, per-bar
  excursion profile, capture efficiency.
* **Forensics** — why taken, why won/lost, best/worst factors, expected
  vs realized R, and counterfactuals (optimal exit, minimum survivable
  stop, delayed-entry flag) explicitly labeled `hindsight: true`. They
  seed hypotheses; they never change parameters.
* **Scorecard** (`intel/scorecard.py`) — rolling per-strategy win rate,
  PF, expectancy with 95% CI, MAE/MFE, holding; regime performance
  matrix (strategy × trend/vol cells with minimum sample).
* **Attribution** (`intel/attribution.py`) — Spearman IC of each
  ensemble component vs realized R with p-values, rolling IC, stability,
  decay, and redundancy pairs (|ρ| ≥ 0.8). Verdicts: informative / weak
  / dead. "Dead" components become *removal candidates* routed to the
  alpha lab.
* **Patterns** (`intel/patterns.py`) — nothing hardcoded: numeric
  features are tercile-bucketed, categoricals enumerated, every cell
  Welch-tested against its complement and corrected with
  Benjamini–Hochberg (q ≤ 0.10, min 20 trades per cell). Verified in
  tests to find a planted effect AND to stay silent on pure noise.
* **Calibration** — conviction/100 as implied win probability vs
  realized frequency, per bin, plus Brier score.

## Alpha lab (`intel/alphalab.py`)

* Hypotheses come from a fixed **template library** that can only touch
  existing config fields (gate, R:R floor, risk fraction, budget,
  cooldown) — the lab cannot invent new logic paths.
* A template needs **≥ 3 independent evidence votes** (forensic
  single-change suggestions, FDR-surviving patterns) before any compute
  is spent.
* Evaluation: base vs candidate on the *same* purged walk-forward;
  acceptance needs ≥ 20 OOS trades per side, a paired bootstrap
  P(candidate not better) < 0.10 on OOS R-multiples, and no material
  drawdown deterioration (≤ 1.2× base).
* Accepted → `state/proposals/<ts>-<name>.md` with the full evidence
  table + a row in the hypothesis ledger. Rejected → ledger only. In
  either case production is untouched.

## Capital profile ($1–2k notional)

Sizing is preservation-first (`risk/sizing.py`): fixed-fractional risk →
vol-target cut → Kelly cut → **hard notional cap** (default $2,000).
Sizes below the $1,000 floor are *allowed but flagged*
(`below_notional_floor`) — we never size UP to a notional target, since
that would invert the risk hierarchy. Defaults:
`AE_MAX_NOTIONAL_USD=2000`, `AE_MIN_NOTIONAL_USD=1000`.

## Operating cadence

* continuous: live engine logs every alert, updates paper trades,
  refreshes the governor on each close.
* `python scripts/run_research.py` — full analysis battery + report;
  `--backfill` seeds the DB from walk-forward OOS trades on real cached
  history; `--evaluate` runs the alpha lab on hypotheses with enough
  votes. Suitable for a weekly cron.
* Dashboard (`/`) — journal, scorecard, patterns, attribution,
  calibration, frame-by-frame trade replay, monthly report, regime and
  health monitors.

## Honesty notes

* Backfilled backtest trades are tagged `source: "backtest"`; live
  paper trades are the ground truth and can be analyzed separately.
* Attribution needs component scores, which only live snapshots carry —
  the platform reports 0 factors rather than fabricating them for
  backfilled trades.
* All statistical machinery is verified on synthetic data with planted
  effects and pure-noise controls (`tests/test_analytics.py`,
  `tests/test_alphalab_and_report.py`). As with Phase 1: machinery
  correctness is proven here; profitability claims require real data
  through `scripts/run_validation.py`.
