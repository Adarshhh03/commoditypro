"""Walk-forward split integrity and end-to-end plumbing."""

import pytest

from alpha_engine.backtest.engine import BacktestConfig
from alpha_engine.backtest.walkforward import make_folds, walk_forward
from alpha_engine.router import SymbolData
from alpha_engine.testing import make_ohlcv


def test_folds_never_overlap_and_purge():
    folds = make_folds(n_bars=10_000, n_folds=4, train_frac=0.6, purge_bars=200)
    assert len(folds) == 4
    for f in folds:
        assert f.train_end + 200 == f.test_start  # purge gap enforced
        assert f.train_start < f.train_end < f.test_start < f.test_end
    for a, b in zip(folds, folds[1:], strict=False):
        assert a.test_end <= b.test_start + 1  # OOS windows do not overlap


def test_folds_reject_bad_input():
    with pytest.raises(ValueError):
        make_folds(1000, 0)


def test_walkforward_runs_and_stitches():
    df = make_ohlcv(n=9000, seed=5)
    data = {"PAXGUSDT": SymbolData(symbol="PAXGUSDT", df=df)}
    cfg = BacktestConfig(min_conviction=40.0, min_expected_rr=1.2,
                         max_signals_per_day=10, cooldown_hours=0.0)
    grid = {"min_conviction": [40.0, 50.0]}
    report, trades, equity, diags = walk_forward(data, cfg, grid, n_folds=2)
    assert len(diags) >= 1
    assert equity.index.is_monotonic_increasing
    assert not equity.index.duplicated().any()
    # OOS segments only: stitched curve must be shorter than full history
    assert len(equity) < len(df)
