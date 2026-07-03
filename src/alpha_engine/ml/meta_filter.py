"""Optional ML meta-filter (meta-labeling, López de Prado 2018).

The ML layer does NOT generate trades. It estimates P(win) for candidate
signals produced by the rule-based strategies (meta-labeling) and may only
VETO candidates whose calibrated probability is below threshold — it can
never create a trade the base system didn't produce, and it can never
raise conviction. This containment is what keeps the ML from becoming a
curve-fitting engine.

Model: regularized logistic regression on the ensemble's own component
scores + regime one-hots. Deliberately simple:

* the training sample is small (1-2 trades/day ⇒ a few hundred per year),
  where gradient boosting reliably overfits — the project spec's own rule
  ("reject any ML model that underperforms simpler statistical models")
  is enforced by compare_to_baseline() below;
* coefficients are interpretable (poor man's SHAP for a linear model:
  contribution = coef × feature), logged with every veto.

Validation is purged walk-forward CV. The filter ships DISABLED
(AE_ML_FILTER_ENABLED=false) and must beat the no-filter baseline
out-of-sample before being turned on.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

log = logging.getLogger(__name__)

FEATURE_NAMES = [
    "strategy", "htf", "orderflow", "macro", "seasonal", "volatility",
    "rr", "is_trend_follow", "is_breakout", "is_meanrev", "is_carry",
]


def featurize(components: dict[str, float], rr: float, strategy: str) -> np.ndarray:
    return np.array([
        components.get("strategy", 0.0), components.get("htf", 0.0),
        components.get("orderflow", 0.0), components.get("macro", 0.0),
        components.get("seasonal", 0.0), components.get("volatility", 0.0),
        min(rr, 5.0) / 5.0,
        float(strategy == "trend_follow"), float(strategy == "compression_breakout"),
        float(strategy == "panic_reversion"), float(strategy == "funding_fade"),
    ])


@dataclass
class MetaFilter:
    threshold: float = 0.45
    min_train_samples: int = 100
    model: CalibratedClassifierCV | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> bool:
        """Fit on historical (features, won?) pairs. Returns False if the
        sample is too small to fit responsibly."""
        if len(y) < self.min_train_samples or len(np.unique(y)) < 2:
            log.info("meta-filter not fit: %d samples (< %d) — filter stays pass-through",
                     len(y), self.min_train_samples)
            self.model = None
            return False
        base = LogisticRegression(C=0.5, max_iter=1000)
        self.model = CalibratedClassifierCV(base, method="sigmoid", cv=5)
        self.model.fit(X, y)
        return True

    def p_win(self, x: np.ndarray) -> float:
        if self.model is None:
            return 1.0  # pass-through when unfit
        return float(self.model.predict_proba(x.reshape(1, -1))[0, 1])

    def veto(self, x: np.ndarray) -> tuple[bool, float]:
        p = self.p_win(x)
        return p < self.threshold, p

    def explain(self, x: np.ndarray) -> dict[str, float]:
        """Linear contribution per feature (coef * value) of the base model."""
        if self.model is None:
            return {}
        clf = self.model.calibrated_classifiers_[0].estimator
        return dict(zip(FEATURE_NAMES, (clf.coef_[0] * x).round(4).tolist(), strict=True))


def purged_walkforward_auc(X: np.ndarray, y: np.ndarray, n_folds: int = 5, purge: int = 10) -> float:
    """Mean OOS AUC across time-ordered folds with a purge gap."""
    from sklearn.metrics import roc_auc_score

    n = len(y)
    fold = n // (n_folds + 1)
    aucs = []
    for k in range(1, n_folds + 1):
        tr_end = k * fold - purge
        te_start, te_end = k * fold, min((k + 1) * fold, n)
        if tr_end < 50 or te_end - te_start < 20:
            continue
        if len(np.unique(y[:tr_end])) < 2 or len(np.unique(y[te_start:te_end])) < 2:
            continue
        m = LogisticRegression(C=0.5, max_iter=1000).fit(X[:tr_end], y[:tr_end])
        p = m.predict_proba(X[te_start:te_end])[:, 1]
        aucs.append(roc_auc_score(y[te_start:te_end], p))
    return float(np.mean(aucs)) if aucs else float("nan")


def compare_to_baseline(oos_auc: float, min_auc: float = 0.55) -> bool:
    """Enable gate: the filter must show real OOS discrimination, otherwise
    it stays off (the baseline 'take every rule-based signal' wins)."""
    keep = oos_auc == oos_auc and oos_auc >= min_auc
    if not keep:
        log.info("meta-filter rejected: OOS AUC %.3f < %.2f — simpler baseline wins", oos_auc, min_auc)
    return keep
