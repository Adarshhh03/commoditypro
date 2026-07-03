# Research Basis

This document records why each module exists and, equally important, what
was **rejected**. Rule of admission: a mechanism enters the engine only if
there is published, replicated evidence of the effect, and the
implementation is a faithful, testable version of it.

## 1. Strategy selection

### Kept

**Time-series momentum (TrendFollow).**
The most robust anomaly in futures markets. Moskowitz, Ooi & Pedersen (2012,
*JFE*) document 12-month TSMOM across 58 futures including energy and
metals; Miffre & Rallis (2007, *JBF*) show momentum profits specifically in
commodity futures; Hurst, Ooi & Pedersen (2017) extend the evidence to a
century. Trend-following CTAs remain the highest-Sharpe systematic commodity
complex in institutional allocations. Our variant trades pullback-
continuation inside an ADX/ER-confirmed trend rather than raw breakout
entries — same premium, better per-trade R:R, fewer trades (which is the
mandate).

**Volatility-compression breakout (CompressionBreakout).**
Volatility clustering (Engle 1982) implies compression precedes expansion.
Donchian-channel breakouts carry a long-documented premium in commodities,
but naive breakouts have low win rates. Conditioning on a TTM-squeeze
release plus ≥1.5× relative volume filters low-participation breaks — the
subset with the worst follow-through. The 55-bar channel follows the
well-known Turtle parameterization; we did not tune it.

**Panic reversion (PanicReversion).**
Short-horizon reversal after liquidity shocks: Nagel (2012, *RFS*)
"Evaporating Liquidity" shows reversal-strategy returns spike when
liquidity is impaired; forced-flow overshoots revert. On perp markets the
mechanism is amplified by leverage cascades. We require *evidence of
exhaustion* (capitulation overlay or a confirmed failed breakout) plus an
RSI(2) extreme (Connors' well-known short-horizon MR trigger), and we never
fade an ongoing panic.

**Funding-rate positioning fade (FundingFade).**
Perp funding is the textbook crypto carry factor: extreme funding predicts
short-horizon reversal of the crowded side and pays carry while positioned
against it (documented across the crypto-carry literature on the perp
basis/funding premium; consistent with positioning-extreme fade results
from CFTC Commitments-of-Traders studies in classic futures). Traded only
at ±2.5σ with a trend-conflict
veto because the tails, not the middle, carry the edge.

**Failed breakout / liquidity sweep (as feature + MR trigger).**
The one "smart money" concept retained, because it is precisely definable
and testable: extreme taken out, close back inside within N bars. It is the
mirror image of the breakout premium and overlaps with documented stop-run
dynamics around reference extremes.

### Rejected (and why)

* **Order blocks, mitigation/breaker blocks, most ICT constructs** — no
  peer-reviewed evidence; definitions are discretionary enough that any
  backtest is unfalsifiable. FVGs are computed as a *feature* (they are at
  least well-defined) but gated out of entries until they demonstrate OOS
  lift through the validation battery.
* **Opening-range breakout** — evidence is equity-session specific; these
  markets trade 24/7 and the "open" is arbitrary. Session VWAP is kept
  instead (well-defined anchor).
* **Rolling-window Hurst exponents** — estimation noise on <1000-bar
  windows swamps the signal (Couillard & Davison 2005). Kaufman's
  efficiency ratio provides the same trend/noise discrimination with far
  less estimator variance; that is what the regime engine uses.
* **Ichimoku, EMA ribbons, SuperTrend, VIDYA, MACD as entries** — all are
  collinear with the trend features already in the set (EMA pair, KAMA,
  ADX, ER). Feature-redundancy pruning removed them; adding correlated
  trend proxies raises complexity, not expectancy.
* **Calendar seasonality as a standalone strategy** — commodity seasonals
  (natgas heating season, gasoline demand season, gold Aug/Sep strength)
  are real but decay and are regime-dependent. Kept only as a ±5% weight
  tilt in the ensemble, never as an entry.
* **Complex ML price prediction (LSTM/Transformers/gradient boosting on
  price)** — at 1–2 trades/day the label sample is a few hundred per year;
  deep models overfit catastrophically at that n. Retained instead:
  meta-labeling (López de Prado 2018) with a calibrated logistic model that
  can only *veto*, ships disabled, and must beat the no-filter baseline on
  purged walk-forward AUC before activation.

## 2. Macro drivers

* **Gold/Silver vs real yields:** the gold–TIPS-real-yield relationship is
  the strongest macro anchor in metals (Erb & Harvey 2013 "The Golden
  Dilemma"; standard in CME/World Gold Council research). Driver: FRED
  `DFII10` level-vs-trend. Silver inherits it with an industrial beta.
* **Dollar:** broad-dollar strength is a documented headwind for all
  dollar-priced commodities (BIS working papers on the dollar-commodity
  channel). Driver: FRED `DTWEXBGS`.
* **EIA storage/inventory surprises:** the announcement effect of weekly
  EIA gas storage vs analyst/seasonal expectations is one of the
  best-documented event effects in energy (Linn & Zhu 2004; Gay, Simkins &
  Turac 2009; Chiou-Wei, Linn & Zhu 2014). We proxy "expected" with the
  5-year seasonal norm (no survey feed needed) and express the surprise in
  seasonal sigmas. Report windows are also NEWS_DRIVEN regime blocks — the
  engine stands aside into the print rather than gambling on it.
* **Degree days (natgas):** HDD/CDD anomalies drive gas demand (EIA STEO
  methodology). Optional feed; contributes only when present.
* **Positioning, ETF flows, OPEC, rig counts, hurricanes, Chinese demand,
  central-bank gold buying:** acknowledged drivers, deliberately not wired
  in v1 — each needs a reliable machine-readable feed to avoid stale-data
  bias (the engine's stale-data rule would zero them anyway). The macro
  scorer's coverage mechanism makes adding them additive, not structural.

## 3. Regime gating

Regime-switching improves systematic strategy Sharpe by allocating
strategies to the states they were built for (Ang & Timmermann 2012 on
regime switching in asset returns; the volatility-managed-portfolios result
of Moreira & Muir 2017 motivates the vol-percentile axis and vol-targeted
sizing). Mapping: trend strategies only in STRONG_TREND, breakout only from
COMPRESSION→EXPANSION, reversion only in RANGE/WEAK_TREND with exhaustion,
carry fade never against a strong trend, nothing during NEWS windows,
nothing new during PANIC.

## 4. Order flow

OI/price interaction (new-money confirmation vs short-covering), taker
volume delta/CVD divergence, funding extremes, and top-trader positioning
z-scores are the four Binance-native flows with defensible priors.
Liquidation cascades feed the panic/capitulation overlays. Iceberg/spoof
detection was rejected: without L3 or at minimum full L2 replay data the
detectors degenerate into noise; claiming them would be placeholder logic.

## 5. Costs and frequency

At taker 5 bps + slippage 3 bps per side (~16 bps round trip), a strategy
needs ≥ ~0.5R expectancy per trade at hourly holding periods to survive.
This is the quantitative reason the engine trades 1–2×/day and holds hours
to days: higher frequencies on these proxy markets (thinner books than
BTC/ETH) hand the edge to the fee schedule.
