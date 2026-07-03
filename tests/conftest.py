import pandas as pd
import pytest

from alpha_engine.router import SymbolData
from alpha_engine.testing import make_ohlcv, resample_ohlcv


@pytest.fixture(scope="session")
def ohlcv() -> pd.DataFrame:
    return make_ohlcv(n=6000, seed=42)


@pytest.fixture(scope="session")
def symbol_data(ohlcv) -> SymbolData:
    data = SymbolData(symbol="PAXGUSDT", df=ohlcv)
    data.attach_htf("4h", resample_ohlcv(ohlcv, "4h"))
    data.attach_htf("1d", resample_ohlcv(ohlcv, "1D"))
    return data
