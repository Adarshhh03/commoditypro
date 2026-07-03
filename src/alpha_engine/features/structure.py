"""Market-structure features: swings, structure breaks, failed breakouts.

Only the concepts that map to measurable, testable events are implemented:

* swing highs/lows and the HH/HL/LH/LL sequence,
* break of structure (BOS) / change of character (CHOCH) as defined by the
  swing sequence,
* failed breakout ("liquidity sweep"): a close back inside the range within
  N bars of taking out a prior extreme. Failed-breakout reversal is one of
  the few "smart money" concepts with academic support (it is the mirror
  image of the documented breakout premium: when a breakout fails, the
  positioning unwind produces measurable short-horizon drift).

Untestable narrative constructs (order blocks, mitigation blocks, etc.) are
deliberately excluded until they can be defined precisely enough to
validate; see docs/RESEARCH.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def swing_points(df: pd.DataFrame, left: int = 5, right: int = 5) -> pd.DataFrame:
    """Confirmed swing highs/lows.

    A swing at bar t needs `right` later bars to confirm, so the marker is
    only visible from bar t+right onward (`confirmed_at`). Consumers must
    use `confirmed_at`, never the swing bar itself, to avoid lookahead.
    """
    high = df["high"]
    low = df["low"]
    n = len(df)
    is_sh = np.zeros(n, dtype=bool)
    is_sl = np.zeros(n, dtype=bool)
    h = high.to_numpy()
    lo = low.to_numpy()
    for i in range(left, n - right):
        if h[i] == h[i - left : i + right + 1].max():
            is_sh[i] = True
        if lo[i] == lo[i - left : i + right + 1].min():
            is_sl[i] = True
    out = pd.DataFrame(index=df.index)
    out["swing_high"] = np.where(is_sh, h, np.nan)
    out["swing_low"] = np.where(is_sl, lo, np.nan)
    out["confirmed_at"] = pd.Series(df.index, index=df.index).shift(-right)
    return out


def structure_state(df: pd.DataFrame, left: int = 5, right: int = 5) -> pd.Series:
    """+1 bullish structure (HH+HL), -1 bearish (LH+LL), 0 mixed.

    Evaluated causally: at each bar, only swings already confirmed by that
    bar are considered.
    """
    sw = swing_points(df, left, right)
    n = len(df)
    state = np.zeros(n)
    highs: list[float] = []
    lows: list[float] = []
    # swing at position i becomes known at position i + right
    sh = sw["swing_high"].to_numpy()
    sl = sw["swing_low"].to_numpy()
    for t in range(n):
        i = t - right
        if i >= 0:
            if not np.isnan(sh[i]):
                highs.append(sh[i])
            if not np.isnan(sl[i]):
                lows.append(sl[i])
        bull = len(highs) >= 2 and highs[-1] > highs[-2] and len(lows) >= 2 and lows[-1] > lows[-2]
        bear = len(highs) >= 2 and highs[-1] < highs[-2] and len(lows) >= 2 and lows[-1] < lows[-2]
        state[t] = 1.0 if bull else (-1.0 if bear else 0.0)
    return pd.Series(state, index=df.index, name="structure")


def failed_breakout(df: pd.DataFrame, channel_period: int = 55, confirm_bars: int = 3) -> pd.Series:
    """Detect failed breakouts of the prior `channel_period` extreme.

    Returns -1 where a breakout above the prior high failed (bearish sweep),
    +1 where a breakdown below the prior low failed (bullish sweep), else 0.
    The flag appears on the bar where failure is confirmed (close back
    inside the range), so it is causal.
    """
    prior_high = df["high"].rolling(channel_period).max().shift(1)
    prior_low = df["low"].rolling(channel_period).min().shift(1)
    broke_up = df["high"] > prior_high
    broke_dn = df["low"] < prior_low

    out = np.zeros(len(df))
    close = df["close"].to_numpy()
    ph = prior_high.to_numpy()
    pl = prior_low.to_numpy()
    bu = broke_up.to_numpy()
    bd = broke_dn.to_numpy()
    for t in range(len(df)):
        for k in range(1, confirm_bars + 1):
            j = t - k
            if j < 0:
                break
            if bu[j] and not np.isnan(ph[j]) and close[t] < ph[j]:
                out[t] = -1.0
                break
            if bd[j] and not np.isnan(pl[j]) and close[t] > pl[j]:
                out[t] = 1.0
                break
    return pd.Series(out, index=df.index, name="failed_breakout")


def fair_value_gaps(df: pd.DataFrame, min_atr_frac: float = 0.5) -> pd.DataFrame:
    """Three-bar imbalance gaps larger than `min_atr_frac` * ATR.

    Recorded at the third bar (causal). Exposed as a feature only; it is not
    an entry trigger until validated (see RESEARCH.md).
    """
    from .indicators import atr as _atr

    rng = _atr(df)
    bull_gap = (df["low"] - df["high"].shift(2)).where(lambda s: s > 0)
    bear_gap = (df["low"].shift(2) - df["high"]).where(lambda s: s > 0)
    return pd.DataFrame(
        {
            "fvg_bull": (bull_gap > min_atr_frac * rng).astype(float),
            "fvg_bear": (bear_gap > min_atr_frac * rng).astype(float),
        },
        index=df.index,
    )
