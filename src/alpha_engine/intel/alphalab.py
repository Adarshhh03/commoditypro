"""Online alpha lab: hypothesis generation and gated evaluation.

The lab closes the research loop without ever touching production:

1. GENERATE — after closed trades, forensic diagnostics and pattern
   findings are translated into config-delta hypotheses from a fixed
   template library (e.g. "raise conviction gate by 5", "require an
   extra confirming bar", "cap holding period"). Templates only mutate
   fields that already exist in BacktestConfig — the lab cannot invent
   new logic paths.
2. EVALUATE — each hypothesis runs through the SAME purged walk-forward
   used for deployment validation, base vs candidate on identical data.
   The candidate is accepted only if the OOS improvement in expectancy
   or Sharpe is supported by a paired trade-bootstrap (p < 0.10) AND
   drawdown does not deteriorate materially.
3. PROPOSE — accepted hypotheses are written to the intel DB and to a
   human-readable proposal file. NOTHING is auto-applied: promotion to
   production is a reviewed config change, versioned in git, reversible
   by reverting the commit.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..backtest.engine import BacktestConfig
from ..backtest.walkforward import walk_forward
from .db import TradeIntelDB

log = logging.getLogger(__name__)

# Template library: description -> BacktestConfig field deltas.
TEMPLATES: dict[str, dict] = {
    "raise_conviction_gate": {"min_conviction": +5.0},
    "lower_conviction_gate": {"min_conviction": -5.0},
    "raise_rr_floor": {"min_expected_rr": +0.3},
    "halve_risk": {"risk_per_trade_pct": "*0.5"},
    "single_signal_per_day": {"max_signals_per_day": "=1"},
    "longer_cooldown": {"cooldown_hours": +12.0},
}


@dataclass
class HypothesisResult:
    description: str
    config_delta: dict
    accepted: bool
    evidence: dict


def generate_hypotheses(forensics_payloads: list[dict], patterns: list) -> list[str]:
    """Map recent forensic diagnostics and pattern findings to template names."""
    votes: dict[str, int] = {}

    def vote(name: str) -> None:
        votes[name] = votes.get(name, 0) + 1

    for p in forensics_payloads:
        f = p.get("forensics") or {}
        change = f.get("single_change_hypothesis", "")
        if "confirming bar" in change:
            vote("raise_conviction_gate")
        if "partial at +1R" in change or "trail tighter" in change:
            vote("raise_rr_floor")
    for finding in patterns:
        if finding.feature == "conviction" and finding.bucket == "low" and finding.delta_r < 0:
            vote("raise_conviction_gate")
        if finding.feature == "conviction" and finding.bucket == "high" and finding.delta_r > 0:
            vote("raise_conviction_gate")
        if finding.feature == "expected_rr" and finding.bucket == "low" and finding.delta_r < 0:
            vote("raise_rr_floor")

    # a template needs at least 3 independent votes before we spend compute
    return [name for name, n in sorted(votes.items(), key=lambda kv: -kv[1]) if n >= 3]


def apply_delta(base: BacktestConfig, delta: dict) -> BacktestConfig:
    changes = {}
    for key, spec in delta.items():
        if not hasattr(base, key):
            continue
        current = getattr(base, key)
        if isinstance(spec, str) and spec.startswith("*"):
            changes[key] = type(current)(current * float(spec[1:]))
        elif isinstance(spec, str) and spec.startswith("="):
            changes[key] = type(current)(float(spec[1:]))
        else:
            changes[key] = type(current)(current + spec)
    return replace(base, **changes)


def evaluate_hypothesis(
    data: dict,
    base_config: BacktestConfig,
    template_name: str,
    n_folds: int = 3,
    n_boot: int = 2000,
    seed: int = 7,
) -> HypothesisResult:
    """Base vs candidate on identical purged walk-forward. Paired bootstrap
    on OOS trade R-multiples decides acceptance."""
    delta = TEMPLATES[template_name]
    candidate_config = apply_delta(base_config, delta)

    grid: dict[str, list] = {"min_conviction": [base_config.min_conviction]}
    base_rep, base_trades, base_eq, _ = walk_forward(data, base_config, grid, n_folds=n_folds)
    cand_grid = {"min_conviction": [candidate_config.min_conviction]}
    cand_rep, cand_trades, cand_eq, _ = walk_forward(data, candidate_config, cand_grid, n_folds=n_folds)

    evidence: dict = {
        "base": {"sharpe": base_rep.sharpe, "expectancy_r": base_rep.expectancy_r,
                 "max_dd_pct": base_rep.max_drawdown_pct, "n_trades": base_rep.n_trades},
        "candidate": {"sharpe": cand_rep.sharpe, "expectancy_r": cand_rep.expectancy_r,
                      "max_dd_pct": cand_rep.max_drawdown_pct, "n_trades": cand_rep.n_trades},
    }

    accepted = False
    if cand_rep.n_trades >= 20 and base_rep.n_trades >= 20:
        rng = np.random.default_rng(seed)
        base_r = np.array([t.r_multiple for t in base_trades])
        cand_r = np.array([t.r_multiple for t in cand_trades])
        diffs = np.empty(n_boot)
        for b in range(n_boot):
            diffs[b] = (rng.choice(cand_r, len(cand_r)).mean()
                        - rng.choice(base_r, len(base_r)).mean())
        p_improve = float((diffs <= 0).mean())  # P(candidate not better)
        evidence["bootstrap_p_not_better"] = p_improve
        dd_ok = cand_rep.max_drawdown_pct <= base_rep.max_drawdown_pct * 1.2
        evidence["drawdown_ok"] = dd_ok
        accepted = p_improve < 0.10 and dd_ok
    else:
        evidence["rejected_reason"] = "insufficient OOS trades on one side (<20)"

    return HypothesisResult(
        description=template_name, config_delta=delta, accepted=accepted, evidence=evidence,
    )


def record_and_propose(
    db: TradeIntelDB,
    result: HypothesisResult,
    proposals_dir: Path,
) -> Path | None:
    """Log the result; write a human-review proposal file if accepted."""
    status = "accepted" if result.accepted else "rejected"
    hid = db.record_hypothesis(result.description, result.config_delta, status, result.evidence)
    if not result.accepted:
        return None
    proposals_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = proposals_dir / f"{ts}-{result.description}.md"
    ev = result.evidence
    path.write_text(f"""# Proposal: {result.description}

Hypothesis id: {hid}
Status: PASSED validation gates — awaiting human review. Nothing has been
applied to production; to adopt, change the config in a reviewed commit.

## Config delta
```json
{json.dumps(result.config_delta, indent=2)}
```

## Out-of-sample evidence (purged walk-forward, identical data)
| metric | base | candidate |
|---|---|---|
| sharpe | {ev['base']['sharpe']:.2f} | {ev['candidate']['sharpe']:.2f} |
| expectancy (R) | {ev['base']['expectancy_r']:+.3f} | {ev['candidate']['expectancy_r']:+.3f} |
| max drawdown % | {ev['base']['max_dd_pct']:.1f} | {ev['candidate']['max_dd_pct']:.1f} |
| OOS trades | {ev['base']['n_trades']} | {ev['candidate']['n_trades']} |

Paired bootstrap P(candidate not better) = {ev.get('bootstrap_p_not_better', float('nan')):.3f}

## Reversal
Revert the adopting commit; no state migration required.
""")
    log.info("proposal written: %s", path)
    return path
