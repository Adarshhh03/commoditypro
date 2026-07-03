"""Signal router: one bar in, at most one scored signal out.

Shared by the backtester and the live engine so validation and production
run identical logic. The router owns per-symbol precomputation (features,
regimes, failed-breakout series, funding z) and the ensemble scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .ensemble import ScoredSignal, score_signal, select_best
from .features import indicators as ta
from .features.orderflow import funding_zscore, orderflow_score
from .features.structure import failed_breakout
from .instruments import get_instrument
from .macro.score import MacroScore, seasonal_bias
from .regime.classifier import classify
from .strategies import ALL_STRATEGIES
from .strategies.base import Strategy


@dataclass
class SymbolData:
    """Everything the router needs for one symbol, precomputed causally."""

    symbol: str
    df: pd.DataFrame  # signal timeframe klines
    features: pd.DataFrame = field(init=False)
    regimes: pd.DataFrame = field(init=False)
    context: dict = field(default_factory=dict)
    htf: dict[str, pd.DataFrame] = field(default_factory=dict)  # tf -> regime frame
    periods_per_year: int = 24 * 365

    def __post_init__(self):
        self.features = ta.feature_frame(self.df, self.periods_per_year)
        self.regimes = classify(self.df, self.features, get_instrument(self.symbol))
        self.context.setdefault("failed_breakout", failed_breakout(self.df))
        funding = self.context.get("funding")
        if funding is not None and not funding.empty:
            self.context["funding_z"] = funding_zscore(funding, self.df.index)

    def attach_htf(self, timeframe: str, htf_df: pd.DataFrame) -> None:
        htf_features = ta.feature_frame(htf_df, periods_per_year=self._ppy(timeframe))
        self.htf[timeframe] = classify(htf_df, htf_features, get_instrument(self.symbol))

    @staticmethod
    def _ppy(timeframe: str) -> int:
        return {"1h": 24 * 365, "4h": 6 * 365, "1d": 365}.get(timeframe, 24 * 365)


class Router:
    def __init__(self, strategies: list[Strategy] | None = None, min_expected_rr: float = 1.8):
        self.strategies = strategies if strategies is not None else [cls() for cls in ALL_STRATEGIES]
        self.min_expected_rr = min_expected_rr

    def evaluate(
        self,
        data: SymbolData,
        i: int,
        macro: MacroScore | None = None,
    ) -> ScoredSignal | None:
        """Evaluate bar i of `data`. Returns best gated candidate or None."""
        if i < 1 or i >= len(data.df):
            return None
        now = data.df.index[i]
        candidates = []
        for strat in self.strategies:
            sig = strat.generate(data.symbol, data.df, data.features, data.regimes, i, data.context)
            if sig is None:
                continue
            # order-flow alignment for this direction at this bar
            of = orderflow_score(
                data.df.iloc[: i + 1],
                oi=data.context.get("oi"),
                funding=data.context.get("funding"),
                ls_ratio=data.context.get("ls_ratio"),
                direction=sig.direction,
            )
            of_val = float(of.iloc[-1]) if len(of) and pd.notna(of.iloc[-1]) else 0.0
            htf_rows = [self._htf_row(data, tf, now) for tf in data.htf]
            htf_rows = [r for r in htf_rows if r is not None]
            scored = score_signal(
                sig,
                vol_regime=data.regimes.iloc[i]["vol"],
                htf_regimes=htf_rows,
                orderflow=of_val,
                macro_effective=macro.effective if macro else 0.0,
                seasonal=seasonal_bias(get_instrument(data.symbol), now),
                min_expected_rr=self.min_expected_rr,
            )
            candidates.append(scored)
        return select_best(candidates, min_conviction=0.0)  # threshold applied by caller

    @staticmethod
    def _htf_row(data: SymbolData, tf: str, now: pd.Timestamp) -> pd.Series | None:
        """Latest *closed* higher-timeframe regime row as of `now`."""
        frame = data.htf[tf]
        # a HTF bar stamped t covers [t, t+dt); only bars with t+dt <= now are closed
        dt = {"4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1)}.get(tf, pd.Timedelta(hours=4))
        closed = frame.loc[frame.index + dt <= now]
        if closed.empty:
            return None
        return closed.iloc[-1]
