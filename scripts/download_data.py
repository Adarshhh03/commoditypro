#!/usr/bin/env python3
"""Download Binance USDT-M history into the parquet cache.

Usage:
    python scripts/download_data.py --days 730 [--symbols NATGASUSDT WTIUSDT]
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timedelta, timezone

from alpha_engine.config import get_settings
from alpha_engine.data.binance import BinanceFutures
from alpha_engine.data.store import ParquetStore

log = logging.getLogger("download")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--intervals", nargs="*", default=["1h", "4h", "1d"])
    args = parser.parse_args()

    settings = get_settings()
    symbols = args.symbols or settings.symbols
    store = ParquetStore(settings.data_dir)
    client = BinanceFutures(settings)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)

    try:
        for symbol in symbols:
            for interval in args.intervals:
                log.info("downloading %s %s (%d days)...", symbol, interval, args.days)
                df = await client.klines_range(
                    symbol, interval,
                    int(start.timestamp() * 1000), int(end.timestamp() * 1000),
                )
                if df.empty:
                    log.warning("%s %s: no data returned (symbol listed on Binance futures?)", symbol, interval)
                    continue
                merged = store.upsert(df, "klines", symbol, interval)
                log.info("%s %s: %d bars cached (%s .. %s)", symbol, interval,
                         len(merged), merged.index[0], merged.index[-1])
            funding = await client.funding_history(symbol)
            if not funding.empty:
                store.save(funding, "funding", symbol)
            oi = await client.open_interest_hist(symbol)
            if not oi.empty:
                store.save(oi, "oi", symbol)
    finally:
        await client.aclose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(main())
