"""Gaussian-mixture regime model as a statistical cross-check.

A 3-state Gaussian mixture on (return, |return|) is fit on a trailing
window and used to label bars as low-vol / trending / turbulent. It is a
sanity check on the rule-based classifier, not a signal source: if the two
disagree persistently the live engine flags a health warning rather than
trading the disagreement.

Fitting is strictly walk-forward: the model used at bar t is fit only on
bars < t (refit every `refit_every` bars).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


def fit_predict_walkforward(
    close: pd.Series,
    n_states: int = 3,
    train_window: int = 24 * 90,
    refit_every: int = 24 * 7,
    random_state: int = 7,
) -> pd.Series:
    """Return per-bar state labels ordered by state volatility (0=calm)."""
    rets = np.log(close / close.shift(1)).fillna(0.0)
    X_all = np.column_stack([rets.to_numpy(), rets.abs().rolling(6, min_periods=1).mean().to_numpy()])
    labels = np.full(len(close), -1)

    model: GaussianMixture | None = None
    order: np.ndarray | None = None
    for t in range(train_window, len(close)):
        if model is None or (t - train_window) % refit_every == 0:
            X_train = X_all[t - train_window : t]
            model = GaussianMixture(n_components=n_states, covariance_type="full", random_state=random_state)
            model.fit(X_train)
            # order states by volatility (mean |ret| dimension)
            order = np.argsort(model.means_[:, 1])
        raw = model.predict(X_all[t : t + 1])[0]
        labels[t] = int(np.where(order == raw)[0][0])
    return pd.Series(labels, index=close.index, name="gmm_state")


def agreement_ratio(gmm_states: pd.Series, rule_vol: pd.Series, window: int = 24 * 14) -> float:
    """Fraction of recent bars where GMM turbulence agrees with rule-based vol.

    GMM state 2 (turbulent) should coincide with high/extreme rule-based vol.
    Returns NaN-safe ratio in [0, 1]; live engine warns below 0.5.
    """
    recent = gmm_states.iloc[-window:]
    rv = rule_vol.iloc[-window:]
    valid = recent >= 0
    if valid.sum() == 0:
        return float("nan")
    gmm_hot = recent[valid] == 2
    rule_hot = rv[valid].isin(["high_vol", "extreme_vol"])
    return float((gmm_hot == rule_hot).mean())
