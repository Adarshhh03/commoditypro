"""Research terminal (FastAPI).

Read-only view over the live engine's persisted state, heartbeat, and
the Trade Intelligence DB: watchlist regimes, trade journal, strategy
scorecard, pattern findings, factor attribution, confidence calibration,
trade replay, and the monthly research report. Served separately from
the engine process so a dashboard failure can never affect signal
generation; both containers share the state volume.

Run: uvicorn alpha_engine.dashboard.app:app --port 8080
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from ..config import get_settings
from ..data.store import ParquetStore
from ..intel.attribution import factor_attribution, redundancy_matrix
from ..intel.db import TradeIntelDB
from ..intel.forensics import calibration_table
from ..intel.patterns import discover
from ..intel.replay import build_replay
from ..intel.report import monthly_report
from ..intel.scorecard import regime_matrix, strategy_stats

app = FastAPI(title="Commodity Alpha Engine", docs_url=None, redoc_url=None)


def _db() -> TradeIntelDB:
    return TradeIntelDB(get_settings().intel_db_path)


def _closed_records(db: TradeIntelDB) -> list[dict]:
    return [
        v.payload for v in db.latest_all()
        if (v.payload.get("outcome") or {}).get("r_multiple") is not None
    ]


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


@app.get("/api/journal")
def journal(limit: int = 100) -> list[dict]:
    db = _db()
    try:
        out = []
        for v in db.latest_all()[-limit:]:
            p = v.payload
            outcome = p.get("outcome") or {}
            out.append({
                "trade_id": v.trade_id, "stage": v.stage, "version": v.version,
                "symbol": p.get("symbol"), "strategy": p.get("strategy"),
                "direction": p.get("direction"), "signal_time": p.get("signal_time"),
                "conviction": p.get("conviction"),
                "r_multiple": outcome.get("r_multiple"),
                "exit_reason": outcome.get("exit_reason"),
            })
        return out
    finally:
        db.close()


@app.get("/api/trade/{trade_id}")
def trade_detail(trade_id: str) -> dict:
    db = _db()
    try:
        versions = db.history(trade_id)
        if not versions:
            raise HTTPException(404, "unknown trade_id")
        return {"trade_id": trade_id,
                "versions": [{"version": v.version, "stage": v.stage,
                              "recorded_at": v.recorded_at, "payload": v.payload}
                             for v in versions]}
    finally:
        db.close()


@app.get("/api/scorecard")
def scorecard() -> dict:
    db = _db()
    try:
        closed = _closed_records(db)
        return {
            "strategies": [asdict(s) for s in strategy_stats(closed)],
            "regime_matrix": {
                axis: regime_matrix(closed, axis).to_dict(orient="records")
                for axis in ("trend", "vol")
            },
        }
    finally:
        db.close()


@app.get("/api/patterns")
def patterns() -> list[dict]:
    db = _db()
    try:
        return [asdict(f) | {"description": f.describe()} for f in discover(_closed_records(db))]
    finally:
        db.close()


@app.get("/api/attribution")
def attribution() -> dict:
    db = _db()
    try:
        closed = _closed_records(db)
        return {
            "factors": [asdict(f) for f in factor_attribution(closed)],
            "redundant_pairs": redundancy_matrix(closed),
        }
    finally:
        db.close()


@app.get("/api/calibration")
def calibration() -> dict:
    db = _db()
    try:
        table = calibration_table(_closed_records(db))
        if table.empty:
            return {"brier": None, "bins": []}
        return {
            "brier": table.attrs.get("brier"),
            "bins": [
                {"bin": str(row["bin"]), "n": int(row["n"]),
                 "implied": float(row["implied"]), "realized": float(row["realized"]),
                 "gap": float(row["gap"])}
                for _, row in table.iterrows()
            ],
        }
    finally:
        db.close()


@app.get("/api/replay/{trade_id}")
def replay(trade_id: str) -> dict:
    s = get_settings()
    db = _db()
    try:
        latest = db.latest(trade_id)
        if latest is None:
            raise HTTPException(404, "unknown trade_id")
        bars = ParquetStore(s.data_dir).load("klines", latest.payload["symbol"], s.signal_timeframe)
        if bars.empty:
            raise HTTPException(409, "no cached bars for symbol; replay unavailable")
        return build_replay(bars, latest.payload | {"trade_id": trade_id})
    finally:
        db.close()


@app.get("/api/hypotheses")
def hypotheses() -> list[dict]:
    db = _db()
    try:
        return db.hypotheses()
    finally:
        db.close()


@app.get("/api/report/monthly", response_class=PlainTextResponse)
def report(month: str | None = None) -> str:
    db = _db()
    try:
        return monthly_report(db, month)
    finally:
        db.close()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _PAGE


_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Commodity Alpha Engine — Research Terminal</title>
<style>
:root{color-scheme:dark light}
body{font-family:ui-monospace,Menlo,monospace;margin:1.5rem;background:#0d1117;color:#c9d1d9}
h1{font-size:1.15rem} h2{font-size:.95rem;color:#8b949e;margin-top:1.5rem}
table{border-collapse:collapse;width:100%}
td,th{border:1px solid #30363d;padding:.35rem .55rem;text-align:left;font-size:.82rem}
th{background:#161b22} .ok{color:#3fb950} .bad{color:#f85149} .warn{color:#d29922}
pre{background:#161b22;padding:1rem;border-radius:6px;overflow:auto;font-size:.8rem}
nav{margin:.8rem 0} nav button{background:#21262d;color:#c9d1d9;border:1px solid #30363d;
  padding:.35rem .8rem;margin-right:.4rem;border-radius:6px;cursor:pointer;font:inherit}
nav button.active{background:#1f6feb;border-color:#1f6feb;color:#fff}
section{display:none} section.active{display:block}
.replay-ctl button{background:#21262d;color:#c9d1d9;border:1px solid #30363d;
  padding:.2rem .6rem;margin-right:.3rem;border-radius:4px;cursor:pointer}
input{background:#161b22;color:#c9d1d9;border:1px solid #30363d;padding:.3rem;border-radius:4px;font:inherit}
</style></head><body>
<h1>Commodity Alpha Engine — Research Terminal</h1>
<div id="health"></div>
<nav id="tabs"></nav>
<section id="ops" class="active">
  <h2>Watchlist regimes</h2><table id="regimes"><thead>
  <tr><th>Symbol</th><th>Trend</th><th>Volatility</th><th>Overlay</th><th>As of</th></tr>
  </thead><tbody></tbody></table>
  <h2>Engine state (budget · risk · governor · paper)</h2><pre id="risk"></pre>
</section>
<section id="journal"><h2>Trade journal (latest 100)</h2><table id="jt"><thead>
  <tr><th>Time</th><th>Symbol</th><th>Strat</th><th>Dir</th><th>Conv</th><th>R</th><th>Exit</th><th>Stage</th><th></th></tr>
  </thead><tbody></tbody></table></section>
<section id="scorecard"><h2>Strategy leaderboard</h2><pre id="sc"></pre></section>
<section id="patterns"><h2>Pattern discovery (FDR q ≤ 0.10)</h2><pre id="pt"></pre></section>
<section id="attribution"><h2>Factor attribution</h2><pre id="at"></pre></section>
<section id="calibration"><h2>Confidence calibration</h2><pre id="cal"></pre></section>
<section id="replay"><h2>Trade replay</h2>
  <input id="rid" placeholder="trade_id" size="38">
  <span class="replay-ctl"><button onclick="loadReplay()">load</button>
  <button onclick="step(-1)">◀</button><button onclick="playPause()" id="pp">▶ play</button>
  <button onclick="step(1)">▶</button></span>
  <div id="rframe"></div><pre id="rmeta"></pre></section>
<section id="report"><h2>Monthly research report</h2><pre id="rep">loading…</pre></section>
<script>
const TABS=['ops','journal','scorecard','patterns','attribution','calibration','replay','report'];
const nav=document.getElementById('tabs');
TABS.forEach(t=>{const b=document.createElement('button');b.textContent=t;
  b.onclick=()=>{document.querySelectorAll('section').forEach(s=>s.classList.remove('active'));
    document.getElementById(t).classList.add('active');
    nav.querySelectorAll('button').forEach(x=>x.classList.remove('active'));
    b.classList.add('active');load(t);};
  if(t==='ops')b.classList.add('active');nav.appendChild(b);});
async function j(u){const r=await fetch(u);return r.json();}
async function load(tab){
  try{
    if(tab==='ops')return refreshOps();
    if(tab==='journal'){const rows=await j('/api/journal');
      const tb=document.querySelector('#jt tbody');tb.innerHTML='';
      rows.reverse().forEach(r=>{const cls=r.r_multiple>0?'ok':(r.r_multiple<0?'bad':'');
        tb.insertAdjacentHTML('beforeend',`<tr><td>${(r.signal_time||'').slice(0,16)}</td>
        <td>${r.symbol}</td><td>${r.strategy}</td><td>${r.direction>0?'L':'S'}</td>
        <td>${(r.conviction??0).toFixed(0)}</td><td class="${cls}">${r.r_multiple==null?'open':r.r_multiple.toFixed(2)}</td>
        <td>${r.exit_reason||''}</td><td>${r.stage}</td>
        <td><a href="#" onclick="document.getElementById('rid').value='${r.trade_id}';return false">replay-id</a></td></tr>`);});}
    if(tab==='scorecard')document.getElementById('sc').textContent=JSON.stringify(await j('/api/scorecard'),null,2);
    if(tab==='patterns'){const f=await j('/api/patterns');
      document.getElementById('pt').textContent=f.length?f.map(x=>x.description).join('\\n'):'no significant patterns yet';}
    if(tab==='attribution')document.getElementById('at').textContent=JSON.stringify(await j('/api/attribution'),null,2);
    if(tab==='calibration')document.getElementById('cal').textContent=JSON.stringify(await j('/api/calibration'),null,2);
    if(tab==='report')document.getElementById('rep').textContent=await (await fetch('/api/report/monthly')).text();
  }catch(e){console.error(e);}
}
let R=null,ri=0,timer=null;
async function loadReplay(){const id=document.getElementById('rid').value.trim();if(!id)return;
  R=await j('/api/replay/'+id);ri=0;renderFrame();
  document.getElementById('rmeta').textContent=JSON.stringify({levels:R.levels,decision:R.decision,outcome:R.outcome},null,2);}
function renderFrame(){if(!R)return;const f=R.frames[ri];
  document.getElementById('rframe').innerHTML=
    `<p>[${ri+1}/${R.frames.length}] ${f.t} — <b>${f.phase}</b> | O ${f.o} H ${f.h} L ${f.l} C ${f.c} `+
    `| excursion ${f.excursion_r==null?'—':f.excursion_r+'R'} | ${f.regime.trend}/${f.regime.vol}`+
    `${f.regime.overlay!=='none'?'/'+f.regime.overlay:''} | ADX ${f.features.adx??'—'} RSI ${f.features.rsi14??'—'}</p>`;}
function step(d){if(!R)return;ri=Math.min(Math.max(ri+d,0),R.frames.length-1);renderFrame();}
function playPause(){if(timer){clearInterval(timer);timer=null;document.getElementById('pp').textContent='▶ play';}
  else{timer=setInterval(()=>{if(ri>=R.frames.length-1)return playPause();step(1);},350);
    document.getElementById('pp').textContent='⏸ pause';}}
async function refreshOps(){
  const hj=await j('/health').catch(()=>({stale:true}));
  document.getElementById('health').innerHTML=
    `Heartbeat: <span class="${hj.stale?'bad':'ok'}">${hj.heartbeat||'none'} ${hj.stale?'(STALE)':'(live)'}</span>`;
  const s=await j('/api/state');
  const regimes=(s.status&&s.status.regimes)||{};
  const tb=document.querySelector('#regimes tbody');tb.innerHTML='';
  for(const[sym,r]of Object.entries(regimes)){
    tb.insertAdjacentHTML('beforeend',
      `<tr><td>${sym}</td><td>${r.trend}</td><td>${r.vol}</td><td>${r.overlay}</td><td>${r.as_of}</td></tr>`);}
  document.getElementById('risk').textContent=JSON.stringify(s.engine,null,2);}
refreshOps();setInterval(()=>{if(document.getElementById('ops').classList.contains('active'))refreshOps();},15000);
</script></body></html>"""
