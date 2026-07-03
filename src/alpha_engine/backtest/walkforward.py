"""Walk-forward validation.

Anchored-window walk-forward: for each fold, parameters are selected on
the in-sample window by the selection objective, then applied unchanged to
the untouched out-of-sample window. Only the stitched OOS equity counts.

A purge gap of `purge_bars` is left between train and test so features
with lookback windows cannot leak in-sample information into the OOS
segment (per López de Prado, *Advances in Financial ML*, ch. 7).
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from ..router import Router, SymbolData
from .engine import BacktestConfig, Backtester
from .metrics import Report, TradeRecord, build_report

log = logging.getLogger(__name__)


@dataclass
class Fold:
    train_start: int
    train_end: int  # exclusive
    test_start: int
    test_end: int  # exclusive


def make_folds(n_bars: int, n_folds: int, train_frac: float = 0.6, purge_bars: int = 200) -> list[Fold]:
    """Rolling folds over a unified bar count; test windows never overlap."""
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    test_len = int(n_bars * (1 - train_frac) / n_folds)
    train_len = int(n_bars * train_frac)
    folds = []
    for k in range(n_folds):
        test_start = train_len + purge_bars + k * test_len
        test_end = min(test_start + test_len, n_bars)
        if test_end - test_start < test_len // 2:
            break
        folds.append(Fold(
            train_start=max(0, test_start - purge_bars - train_len),
            train_end=test_start - purge_bars,
            test_start=test_start,
            test_end=test_end,
        ))
    return folds


def default_objective(report: Report) -> float:
    """Selection objective: Sharpe penalized by drawdown, requiring a
    minimum sample of trades to avoid selecting on noise."""
    if report.n_trades < 8:
        return float("-inf")
    return report.sharpe - 0.05 * report.max_drawdown_pct


def _slice_data(data: dict[str, SymbolData], start: int, end: int) -> dict[str, SymbolData]:
    out = {}
    for sym, d in data.items():
        df = d.df.iloc[start:end]
        if len(df) < 300:
            continue
        sliced = SymbolData(symbol=sym, df=df, context=dict(d.context), periods_per_year=d.periods_per_year)
        for tf, frame in d.htf.items():
            # regime frames are causal; restrict to bars whose stamp <= window end
            sliced.htf[tf] = frame.loc[frame.index <= df.index[-1]]
        out[sym] = sliced
    return out


def walk_forward(
    data: dict[str, SymbolData],
    base_config: BacktestConfig,
    param_grid: dict[str, list],
    n_folds: int = 4,
    objective: Callable[[Report], float] = default_objective,
    router_factory: Callable[[dict], Router] | None = None,
) -> tuple[Report, list[TradeRecord], pd.Series, list[dict]]:
    """Run anchored walk-forward.

    `param_grid` maps BacktestConfig field names to candidate values
    (kept small on purpose: wide grids on one asset class = data mining).
    Returns stitched OOS report, trades, equity, and per-fold diagnostics.
    """
    n_bars = min(len(d.df) for d in data.values())
    folds = make_folds(n_bars, n_folds)
    if not folds:
        raise ValueError("not enough data for the requested folds")

    keys = list(param_grid)
    combos = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*param_grid.values())]

    oos_trades: list[TradeRecord] = []
    oos_equity_parts: list[pd.Series] = []
    fold_diags: list[dict] = []
    equity_scale = base_config.initial_equity

    for fold in folds:
        train_data = _slice_data(data, fold.train_start, fold.train_end)
        best_combo, best_score = None, float("-inf")
        for combo in combos:
            cfg = _config_with(base_config, combo)
            router = router_factory(combo) if router_factory else None
            try:
                report, _, _ = Backtester(cfg, router=router).run(train_data)
            except ValueError:
                continue
            s = objective(report)
            if s > best_score:
                best_score, best_combo = s, combo
        if best_combo is None:
            log.warning("fold %s: no parameter set met the minimum sample; skipping", fold)
            continue

        test_data = _slice_data(data, fold.test_start, fold.test_end)
        cfg = _config_with(base_config, best_combo)
        cfg.initial_equity = equity_scale  # compound across folds
        router = router_factory(best_combo) if router_factory else None
        report, trades, equity = Backtester(cfg, router=router).run(test_data)
        equity_scale = float(equity.iloc[-1])
        oos_trades.extend(trades)
        oos_equity_parts.append(equity)
        fold_diags.append({
            "fold": fold, "params": best_combo, "train_score": best_score,
            "oos_sharpe": report.sharpe, "oos_trades": report.n_trades,
        })

    if not oos_equity_parts:
        raise ValueError("walk-forward produced no out-of-sample segments")
    oos_equity = pd.concat(oos_equity_parts)
    oos_equity = oos_equity[~oos_equity.index.duplicated(keep="last")].sort_index()
    oos_report = build_report(oos_equity, oos_trades, base_config.periods_per_year)
    return oos_report, oos_trades, oos_equity, fold_diags


def _config_with(base: BacktestConfig, combo: dict) -> BacktestConfig:
    from dataclasses import replace

    valid = {k: v for k, v in combo.items() if hasattr(base, k)}
    return replace(base, **valid)
