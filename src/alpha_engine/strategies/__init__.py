from .base import Signal, Strategy
from .breakout import CompressionBreakout
from .carry import FundingFade
from .meanrev import PanicReversion
from .tsmom import TrendFollow

ALL_STRATEGIES: list[type[Strategy]] = [TrendFollow, CompressionBreakout, PanicReversion, FundingFade]

__all__ = ["Signal", "Strategy", "TrendFollow", "CompressionBreakout", "PanicReversion",
           "FundingFade", "ALL_STRATEGIES"]
