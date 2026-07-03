"""FRED macro series client (real yields, dollar index, breakevens).

Requires AE_FRED_API_KEY. Without a key the macro engine simply runs with
coverage=0 for these drivers — it never invents values.

Series used (chosen in docs/RESEARCH.md):
* DFII10   — 10y TIPS real yield (gold/silver anchor)
* DTWEXBGS — broad trade-weighted dollar
* T10YIE   — 10y inflation breakeven
* DGS10    — 10y nominal yield
"""

from __future__ import annotations

import logging

import httpx
import pandas as pd

log = logging.getLogger(__name__)

BASE = "https://api.stlouisfed.org/fred/series/observations"

SERIES = {
    "real_yield_10y": "DFII10",
    "dollar_index": "DTWEXBGS",
    "breakeven_10y": "T10YIE",
    "nominal_10y": "DGS10",
}


async def fetch_series(api_key: str, series_id: str, days: int = 400) -> pd.Series:
    start = (pd.Timestamp.utcnow() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start,
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(BASE, params=params)
        resp.raise_for_status()
        obs = resp.json()["observations"]
    idx = pd.to_datetime([o["date"] for o in obs], utc=True)
    vals = pd.to_numeric([o["value"] for o in obs], errors="coerce")
    return pd.Series(vals, index=idx, name=series_id).dropna()


async def fetch_macro_series(api_key: str) -> dict[str, pd.Series]:
    if not api_key:
        log.info("no FRED api key configured; macro drivers from FRED disabled")
        return {}
    out: dict[str, pd.Series] = {}
    for name, sid in SERIES.items():
        try:
            out[name] = await fetch_series(api_key, sid)
        except (httpx.HTTPError, KeyError) as exc:
            log.warning("FRED fetch failed for %s: %s", sid, exc)
    return out
