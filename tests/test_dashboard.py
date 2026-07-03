"""Research-terminal API endpoints against a temp intel DB."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from alpha_engine.dashboard.app import app
from alpha_engine.intel.db import TradeIntelDB
from tests.test_analytics import _trade


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AE_INTEL_DB_PATH", str(tmp_path / "intel.sqlite"))
    monkeypatch.setenv("AE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("AE_DATA_DIR", str(tmp_path / "data"))
    db = TradeIntelDB(tmp_path / "intel.sqlite")
    rng = np.random.default_rng(5)
    for r in rng.normal(0.3, 1.0, 40):
        db.new_trade(_trade(float(r), t="2026-06-10T10:00:00+00:00"), stage="exit")
    db.close()
    return TestClient(app)


def test_journal(client):
    rows = client.get("/api/journal").json()
    assert len(rows) == 40
    assert {"trade_id", "symbol", "r_multiple", "conviction"} <= set(rows[0])


def test_trade_detail_and_404(client):
    tid = client.get("/api/journal").json()[0]["trade_id"]
    detail = client.get(f"/api/trade/{tid}").json()
    assert detail["versions"][0]["stage"] == "exit"
    assert client.get("/api/trade/nope").status_code == 404


def test_scorecard_endpoint(client):
    sc = client.get("/api/scorecard").json()
    assert sc["strategies"]
    assert sc["strategies"][0]["n"] == 40


def test_calibration_and_patterns_endpoints(client):
    cal = client.get("/api/calibration").json()
    assert cal["brier"] is not None
    assert client.get("/api/patterns").status_code == 200


def test_monthly_report_endpoint(client):
    text = client.get("/api/report/monthly?month=2026-06").text
    assert "Research Report — 2026-06" in text
    assert "trades: 40" in text


def test_replay_conflict_without_bars(client):
    tid = client.get("/api/journal").json()[0]["trade_id"]
    assert client.get(f"/api/replay/{tid}").status_code == 409  # no cached klines


def test_index_serves_terminal(client):
    html = client.get("/").text
    assert "Research Terminal" in html
    for tab in ("journal", "scorecard", "patterns", "attribution", "calibration", "replay"):
        assert tab in html
