"""Operations dashboard (FastAPI).

Read-only view over the live engine's persisted state and heartbeat:
watchlist regimes, signal budget, risk limits, health. Served separately
from the engine process so a dashboard failure can never affect signal
generation; both containers share the state volume.

Run: uvicorn alpha_engine.dashboard.app:app --port 8080
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from ..config import get_settings

app = FastAPI(title="Commodity Alpha Engine", docs_url=None, redoc_url=None)


def _read_json(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


@app.get("/health")
def health() -> JSONResponse:
    s = get_settings()
    hb_path = Path(s.state_dir) / "heartbeat"
    stale = True
    hb = None
    if hb_path.exists():
        hb = hb_path.read_text().strip()
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(hb)).total_seconds()
        stale = age > 3 * s.poll_interval_s
    code = 200 if not stale else 503
    return JSONResponse({"heartbeat": hb, "stale": stale}, status_code=code)


@app.get("/api/state")
def state() -> dict:
    s = get_settings()
    return {
        "engine": _read_json(Path(s.state_dir) / "engine_state.json"),
        "status": _read_json(Path(s.state_dir) / "status.json"),
        "settings": {
            "symbols": s.symbols,
            "min_conviction": s.min_conviction,
            "max_signals_per_day": s.max_signals_per_day,
            "risk_per_trade_pct": s.risk_per_trade_pct,
        },
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _PAGE


_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Commodity Alpha Engine</title>
<style>
:root{color-scheme:dark light}
body{font-family:ui-monospace,Menlo,monospace;margin:2rem;background:#0d1117;color:#c9d1d9}
h1{font-size:1.2rem} h2{font-size:1rem;color:#8b949e;margin-top:2rem}
table{border-collapse:collapse;width:100%;max-width:900px}
td,th{border:1px solid #30363d;padding:.4rem .6rem;text-align:left;font-size:.85rem}
th{background:#161b22} .ok{color:#3fb950} .bad{color:#f85149}
pre{background:#161b22;padding:1rem;border-radius:6px;overflow:auto;max-width:900px}
</style></head><body>
<h1>Commodity Alpha Engine — Operations</h1>
<div id="health"></div>
<h2>Watchlist regimes</h2><table id="regimes"><thead>
<tr><th>Symbol</th><th>Trend</th><th>Volatility</th><th>Overlay</th><th>As of</th></tr>
</thead><tbody></tbody></table>
<h2>Risk & budget</h2><pre id="risk"></pre>
<script>
async function refresh(){
  const h = await fetch('/health'); const hj = await h.json();
  document.getElementById('health').innerHTML =
    `Heartbeat: <span class="${hj.stale?'bad':'ok'}">${hj.heartbeat||'none'} ${hj.stale?'(STALE)':'(live)'}</span>`;
  const s = await (await fetch('/api/state')).json();
  const regimes = (s.status && s.status.regimes) || {};
  const tb = document.querySelector('#regimes tbody'); tb.innerHTML='';
  for (const [sym, r] of Object.entries(regimes)) {
    tb.insertAdjacentHTML('beforeend',
      `<tr><td>${sym}</td><td>${r.trend}</td><td>${r.vol}</td><td>${r.overlay}</td><td>${r.as_of}</td></tr>`);
  }
  document.getElementById('risk').textContent = JSON.stringify(s.engine, null, 2);
}
refresh(); setInterval(refresh, 15000);
</script></body></html>"""
