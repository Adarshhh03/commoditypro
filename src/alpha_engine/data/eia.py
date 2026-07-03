"""EIA inventory data: weekly natgas storage and crude stocks.

Requires AE_EIA_API_KEY (free at eia.gov). The macro engine consumes the
*surprise*: latest weekly change versus the 5-year seasonal norm for the
same week, expressed in standard deviations of the 5-year distribution.
Storage-surprise price impact is one of the best-documented effects in
energy markets (see docs/RESEARCH.md).
"""

from __future__ import annotations

import logging

import httpx
import pandas as pd

log = logging.getLogger(__name__)

BASE = "https://api.eia.gov/v2"

ROUTES = {
    # weekly lower-48 working gas in storage (BCf)
    "natgas": ("natural-gas/stor/wkly/data", {"frequency": "weekly", "data[0]": "value",
                                              "facets[series][]": "NW2_EPG0_SWO_R48_BCF"}),
    # weekly US crude stocks excl SPR (MBBL)
    "crude": ("petroleum/stoc/wstk/data", {"frequency": "weekly", "data[0]": "value",
                                           "facets[series][]": "WCESTUS1"}),
}


async def fetch_weekly(api_key: str, commodity: str, weeks: int = 320) -> pd.Series:
    route, params = ROUTES[commodity]
    q = {"api_key": api_key, "sort[0][column]": "period", "sort[0][direction]": "desc",
         "length": weeks, **params}
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{BASE}/{route}", params=q)
        resp.raise_for_status()
        rows = resp.json()["response"]["data"]
    idx = pd.to_datetime([r["period"] for r in rows], utc=True)
    vals = pd.to_numeric([r["value"] for r in rows], errors="coerce")
    return pd.Series(vals, index=idx).sort_index().dropna()


def storage_surprise(levels: pd.Series) -> float:
    """Latest weekly change vs the 5-year seasonal norm, in seasonal sigmas.

    Positive = bigger build (bearish supply surprise); the macro engine
    applies the instrument's negative inventory beta.
    """
    changes = levels.diff().dropna()
    if len(changes) < 60:
        return float("nan")
    week = changes.index.isocalendar().week
    latest_week = int(week[-1])
    latest_change = float(changes.iloc[-1])
    seasonal = changes[(week == latest_week).to_numpy()][:-1]
    if len(seasonal) < 3 or seasonal.std() == 0:
        return float("nan")
    return (latest_change - float(seasonal.mean())) / float(seasonal.std())


async def fetch_inventory_surprises(api_key: str) -> dict[str, float]:
    if not api_key:
        log.info("no EIA api key configured; inventory drivers disabled")
        return {}
    out: dict[str, float] = {}
    for commodity in ROUTES:
        try:
            levels = await fetch_weekly(api_key, commodity)
            s = storage_surprise(levels)
            if s == s:  # not NaN
                out[commodity] = s
        except (httpx.HTTPError, KeyError) as exc:
            log.warning("EIA fetch failed for %s: %s", commodity, exc)
    return out
