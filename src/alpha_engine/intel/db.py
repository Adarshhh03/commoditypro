"""Trade Intelligence Database.

Append-only, versioned store where every signal/trade becomes a research
sample. Design rules (non-negotiable, enforced in code and tests):

* INSERT-only. There is no UPDATE or DELETE path; "modifying" a trade
  means writing a new version row. History is never overwritten.
* Every trade has a UUID (`trade_id`) stable across versions.
* Every version records `stage` (signal → entry → lifecycle → exit →
  forensics) and a full JSON payload snapshot, so every field is
  queryable via SQLite's json_extract without schema migrations.
* Hot fields (symbol, strategy, conviction, outcome R) are mirrored into
  real columns for fast filtering; the JSON remains the source of truth.

SQLite (WAL mode) keeps this dependency-free, transactional, and easily
inspectable; at 1-2 trades/day the write volume is trivial.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_DDL = """
CREATE TABLE IF NOT EXISTS trade_versions (
    row_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id    TEXT NOT NULL,
    version     INTEGER NOT NULL,
    stage       TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    symbol      TEXT,
    strategy    TEXT,
    direction   INTEGER,
    signal_time TEXT,
    conviction  REAL,
    r_multiple  REAL,
    payload     TEXT NOT NULL,
    UNIQUE (trade_id, version)
);
CREATE INDEX IF NOT EXISTS idx_tv_trade   ON trade_versions (trade_id, version);
CREATE INDEX IF NOT EXISTS idx_tv_symbol  ON trade_versions (symbol, signal_time);
CREATE INDEX IF NOT EXISTS idx_tv_strategy ON trade_versions (strategy);

CREATE TABLE IF NOT EXISTS hypotheses (
    row_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    hypothesis_id TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    description TEXT NOT NULL,
    config_delta TEXT NOT NULL,
    status      TEXT NOT NULL,          -- proposed | accepted | rejected
    evidence    TEXT NOT NULL,
    UNIQUE (hypothesis_id)
);
"""


@dataclass
class TradeVersion:
    trade_id: str
    version: int
    stage: str
    recorded_at: str
    payload: dict[str, Any] = field(default_factory=dict)


class AppendOnlyViolation(RuntimeError):
    pass


class TradeIntelDB:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_DDL)
        # Belt-and-braces: triggers make UPDATE/DELETE fail at the SQL layer
        # even for code that bypasses this class.
        self._conn.executescript("""
        CREATE TRIGGER IF NOT EXISTS no_update_tv BEFORE UPDATE ON trade_versions
        BEGIN SELECT RAISE(ABORT, 'trade_versions is append-only'); END;
        CREATE TRIGGER IF NOT EXISTS no_delete_tv BEFORE DELETE ON trade_versions
        BEGIN SELECT RAISE(ABORT, 'trade_versions is append-only'); END;
        """)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------- writes

    def new_trade(self, payload: dict[str, Any], stage: str = "signal") -> str:
        trade_id = str(uuid.uuid4())
        self._insert(trade_id, 1, stage, payload)
        return trade_id

    def append_version(self, trade_id: str, payload: dict[str, Any], stage: str) -> int:
        cur = self._conn.execute(
            "SELECT COALESCE(MAX(version), 0) FROM trade_versions WHERE trade_id = ?",
            (trade_id,),
        )
        latest = cur.fetchone()[0]
        if latest == 0:
            raise KeyError(f"unknown trade_id {trade_id}")
        version = latest + 1
        self._insert(trade_id, version, stage, payload)
        return version

    def _insert(self, trade_id: str, version: int, stage: str, payload: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """INSERT INTO trade_versions
               (trade_id, version, stage, recorded_at, symbol, strategy, direction,
                signal_time, conviction, r_multiple, payload)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                trade_id, version, stage, now,
                payload.get("symbol"), payload.get("strategy"), payload.get("direction"),
                payload.get("signal_time"), payload.get("conviction"),
                (payload.get("outcome") or {}).get("r_multiple"),
                json.dumps(payload, default=str),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------- reads

    def latest(self, trade_id: str) -> TradeVersion | None:
        row = self._conn.execute(
            """SELECT trade_id, version, stage, recorded_at, payload
               FROM trade_versions WHERE trade_id = ? ORDER BY version DESC LIMIT 1""",
            (trade_id,),
        ).fetchone()
        return self._row_to_version(row)

    def history(self, trade_id: str) -> list[TradeVersion]:
        rows = self._conn.execute(
            """SELECT trade_id, version, stage, recorded_at, payload
               FROM trade_versions WHERE trade_id = ? ORDER BY version""",
            (trade_id,),
        ).fetchall()
        return [self._row_to_version(r) for r in rows]

    def latest_all(
        self,
        symbol: str | None = None,
        strategy: str | None = None,
        stage: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> list[TradeVersion]:
        """Latest version of every trade, with optional filters."""
        q = """
        SELECT t.trade_id, t.version, t.stage, t.recorded_at, t.payload
        FROM trade_versions t
        JOIN (SELECT trade_id, MAX(version) AS v FROM trade_versions GROUP BY trade_id) m
          ON t.trade_id = m.trade_id AND t.version = m.v
        WHERE 1=1
        """
        args: list[Any] = []
        if symbol:
            q += " AND t.symbol = ?"
            args.append(symbol)
        if strategy:
            q += " AND t.strategy = ?"
            args.append(strategy)
        if stage:
            q += " AND t.stage = ?"
            args.append(stage)
        if since:
            q += " AND t.signal_time >= ?"
            args.append(since)
        if until:
            q += " AND t.signal_time < ?"
            args.append(until)
        q += " ORDER BY t.signal_time"
        rows = self._conn.execute(q, args).fetchall()
        return [self._row_to_version(r) for r in rows]

    def query_json(self, json_path: str, op: str, value: Any, stage: str | None = None) -> list[TradeVersion]:
        """Filter latest versions on any payload field, e.g.
        query_json('$.context.regime.trend', '=', 'strong_trend')."""
        if op not in {"=", "!=", ">", ">=", "<", "<="}:
            raise ValueError(f"unsupported operator {op}")
        q = f"""
        SELECT t.trade_id, t.version, t.stage, t.recorded_at, t.payload
        FROM trade_versions t
        JOIN (SELECT trade_id, MAX(version) AS v FROM trade_versions GROUP BY trade_id) m
          ON t.trade_id = m.trade_id AND t.version = m.v
        WHERE json_extract(t.payload, ?) {op} ?
        """
        args: list[Any] = [json_path, value]
        if stage:
            q += " AND t.stage = ?"
            args.append(stage)
        rows = self._conn.execute(q, args).fetchall()
        return [self._row_to_version(r) for r in rows]

    # ------------------------------------------------------- hypotheses log

    def record_hypothesis(self, description: str, config_delta: dict, status: str, evidence: dict) -> str:
        hid = str(uuid.uuid4())
        self._conn.execute(
            """INSERT INTO hypotheses
               (hypothesis_id, created_at, description, config_delta, status, evidence)
               VALUES (?,?,?,?,?,?)""",
            (hid, datetime.now(timezone.utc).isoformat(), description,
             json.dumps(config_delta, default=str), status, json.dumps(evidence, default=str)),
        )
        self._conn.commit()
        return hid

    def hypotheses(self, status: str | None = None) -> list[dict]:
        q = "SELECT hypothesis_id, created_at, description, config_delta, status, evidence FROM hypotheses"
        args: list[Any] = []
        if status:
            q += " WHERE status = ?"
            args.append(status)
        rows = self._conn.execute(q + " ORDER BY created_at", args).fetchall()
        return [
            {
                "hypothesis_id": r[0], "created_at": r[1], "description": r[2],
                "config_delta": json.loads(r[3]), "status": r[4], "evidence": json.loads(r[5]),
            }
            for r in rows
        ]

    # ------------------------------------------------------------- helpers

    @staticmethod
    def _row_to_version(row) -> TradeVersion | None:
        if row is None:
            return None
        return TradeVersion(
            trade_id=row[0], version=row[1], stage=row[2],
            recorded_at=row[3], payload=json.loads(row[4]),
        )
