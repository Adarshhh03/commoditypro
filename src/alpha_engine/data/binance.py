"""Binance USDT-M futures market-data client (public endpoints only).

Async httpx client with retry/backoff, weight-aware throttling, and typed
DataFrame outputs matching the schemas the feature layer expects.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx
import pandas as pd

from ..config import Settings

log = logging.getLogger(__name__)

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]

INTERVAL_MS = {
    "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
}


class BinanceFutures:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self._client = client or httpx.AsyncClient(
            base_url=settings.binance_fapi_base, timeout=settings.http_timeout_s
        )
        self._min_gap_s = 0.25
        self._last_call = 0.0

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _get(self, path: str, params: dict[str, Any], retries: int = 4) -> Any:
        backoff = 1.0
        for attempt in range(retries + 1):
            gap = self._min_gap_s - (time.monotonic() - self._last_call)
            if gap > 0:
                await asyncio.sleep(gap)
            self._last_call = time.monotonic()
            try:
                resp = await self._client.get(path, params=params)
                if resp.status_code == 429 or resp.status_code == 418:
                    retry_after = float(resp.headers.get("Retry-After", backoff))
                    log.warning("rate limited on %s; sleeping %.1fs", path, retry_after)
                    await asyncio.sleep(retry_after)
                    continue
                resp.raise_for_status()
                return resp.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == retries:
                    raise
                log.warning("request %s failed (%s); retry in %.1fs", path, exc, backoff)
                await asyncio.sleep(backoff)
                backoff *= 2
        raise RuntimeError("unreachable")

    async def klines(
        self, symbol: str, interval: str, start_ms: int | None = None,
        end_ms: int | None = None, limit: int = 1500,
    ) -> pd.DataFrame:
        params: dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_ms is not None:
            params["startTime"] = start_ms
        if end_ms is not None:
            params["endTime"] = end_ms
        raw = await self._get("/fapi/v1/klines", params)
        return _klines_frame(raw)

    async def klines_range(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        """Paginate through a full range."""
        frames: list[pd.DataFrame] = []
        cursor = start_ms
        step = INTERVAL_MS[interval] * 1500
        while cursor < end_ms:
            df = await self.klines(symbol, interval, start_ms=cursor, end_ms=min(cursor + step, end_ms))
            if df.empty:
                break
            frames.append(df)
            cursor = int(df.index[-1].value // 10**6) + INTERVAL_MS[interval]
        if not frames:
            return _klines_frame([])
        out = pd.concat(frames)
        return out[~out.index.duplicated(keep="first")].sort_index()

    async def funding_history(self, symbol: str, limit: int = 1000) -> pd.DataFrame:
        raw = await self._get("/fapi/v1/fundingRate", {"symbol": symbol, "limit": limit})
        if not raw:
            return pd.DataFrame(columns=["funding_time", "funding_rate"])
        df = pd.DataFrame(raw)
        df["funding_time"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
        df["funding_rate"] = df["fundingRate"].astype(float)
        return df[["funding_time", "funding_rate"]]

    async def open_interest_hist(self, symbol: str, period: str = "1h", limit: int = 500) -> pd.DataFrame:
        raw = await self._get(
            "/futures/data/openInterestHist", {"symbol": symbol, "period": period, "limit": limit}
        )
        if not raw:
            return pd.DataFrame(columns=["open_interest"])
        df = pd.DataFrame(raw)
        df.index = pd.to_datetime(df["timestamp"].astype(int), unit="ms", utc=True)
        df["open_interest"] = df["sumOpenInterest"].astype(float)
        return df[["open_interest"]]

    async def top_long_short_ratio(self, symbol: str, period: str = "1h", limit: int = 500) -> pd.DataFrame:
        raw = await self._get(
            "/futures/data/topLongShortAccountRatio",
            {"symbol": symbol, "period": period, "limit": limit},
        )
        if not raw:
            return pd.DataFrame(columns=["timestamp", "long_short_ratio"])
        df = pd.DataFrame(raw)
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="ms", utc=True)
        df["long_short_ratio"] = df["longShortRatio"].astype(float)
        return df[["timestamp", "long_short_ratio"]]

    async def mark_price(self, symbol: str) -> float:
        raw = await self._get("/fapi/v1/premiumIndex", {"symbol": symbol})
        return float(raw["markPrice"])


def _klines_frame(raw: list[list[Any]]) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "volume", "taker_buy_volume", "trades"]
        )
    df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
    df.index = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    df.index.name = "time"
    for col in ("open", "high", "low", "close", "volume", "taker_buy_volume"):
        df[col] = df[col].astype(float)
    df["trades"] = df["trades"].astype(int)
    return df[["open", "high", "low", "close", "volume", "taker_buy_volume", "trades"]]
