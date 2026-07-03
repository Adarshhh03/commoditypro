"""Parquet cache for market and macro data.

Layout: <data_dir>/<kind>/<symbol>/<interval>.parquet
Incremental updates append only bars newer than the cached tail.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


class ParquetStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, kind: str, symbol: str, interval: str = "") -> Path:
        p = self.root / kind / symbol
        p.mkdir(parents=True, exist_ok=True)
        return p / f"{interval or 'data'}.parquet"

    def load(self, kind: str, symbol: str, interval: str = "") -> pd.DataFrame:
        path = self._path(kind, symbol, interval)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    def save(self, df: pd.DataFrame, kind: str, symbol: str, interval: str = "") -> None:
        path = self._path(kind, symbol, interval)
        df.to_parquet(path)
        log.debug("saved %d rows to %s", len(df), path)

    def upsert(self, df: pd.DataFrame, kind: str, symbol: str, interval: str = "") -> pd.DataFrame:
        """Merge new rows with cached rows on the index; return the union."""
        old = self.load(kind, symbol, interval)
        if old.empty:
            merged = df
        else:
            merged = pd.concat([old, df])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        self.save(merged, kind, symbol, interval)
        return merged

    def last_timestamp(self, kind: str, symbol: str, interval: str = "") -> pd.Timestamp | None:
        df = self.load(kind, symbol, interval)
        if df.empty or not isinstance(df.index, pd.DatetimeIndex):
            return None
        return df.index[-1]
