"""Configuration. All secrets and deploy-specific values come from the
environment (or a .env file in development). Nothing sensitive lives in code.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_prefix="AE_", extra="ignore"
    )

    # --- data / storage -------------------------------------------------
    data_dir: Path = Field(default=Path("data"), description="Parquet cache root")
    state_dir: Path = Field(default=Path("state"), description="Live-engine state persistence")
    binance_fapi_base: str = "https://fapi.binance.com"
    binance_api_base: str = "https://api.binance.com"
    http_timeout_s: float = 15.0

    # --- external data (optional; engine degrades gracefully) -----------
    fred_api_key: str = ""
    eia_api_key: str = ""

    # --- telegram --------------------------------------------------------
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # --- universe ---------------------------------------------------------
    symbols: list[str] = Field(
        default=["NATGASUSDT", "WTIUSDT", "PAXGUSDT", "XAGUSDT"],
        description="Binance futures symbols traded; instrument metadata in instruments.py",
    )
    signal_timeframe: str = "1h"
    context_timeframes: list[str] = Field(default=["4h", "1d"])

    # --- signal quality gates --------------------------------------------
    min_conviction: float = Field(default=70.0, ge=0, le=100)
    min_expected_rr: float = Field(default=1.8, ge=0.5)
    max_signals_per_day: int = Field(default=2, ge=1)
    per_symbol_cooldown_hours: float = Field(default=12.0, ge=0)

    # --- risk --------------------------------------------------------------
    account_equity: float = Field(default=10_000.0, gt=0)
    risk_per_trade_pct: float = Field(default=0.75, gt=0, le=5.0)
    annual_vol_target_pct: float = Field(default=12.0, gt=0)
    kelly_cap: float = Field(default=0.25, gt=0, le=1.0)
    max_daily_loss_pct: float = Field(default=2.0, gt=0)
    max_weekly_loss_pct: float = Field(default=4.0, gt=0)
    max_monthly_loss_pct: float = Field(default=8.0, gt=0)
    max_drawdown_halt_pct: float = Field(default=12.0, gt=0)
    max_portfolio_risk_pct: float = Field(default=2.0, gt=0)
    max_correlated_positions: int = Field(default=2, ge=1)
    loss_streak_cooldown_after: int = Field(default=3, ge=1)
    loss_streak_cooldown_hours: float = Field(default=24.0, ge=0)

    # --- execution assumptions (also used by backtester) --------------------
    taker_fee_bps: float = 5.0
    slippage_bps: float = 3.0

    # --- live engine ---------------------------------------------------------
    poll_interval_s: float = 60.0
    heartbeat_interval_s: float = 300.0
    dashboard_host: str = "0.0.0.0"
    dashboard_port: int = 8080

    # --- capital profile (per-trade notional band, USD) -----------------------
    max_notional_usd: float = Field(default=2000.0, ge=0)
    min_notional_usd: float = Field(default=1000.0, ge=0)

    # --- research platform ------------------------------------------------------
    intel_db_path: Path = Field(default=Path("state/trade_intel.sqlite"))
    proposals_dir: Path = Field(default=Path("state/proposals"))
    governor_window: int = Field(default=100, ge=10)
    governor_min_trades: int = Field(default=30, ge=10)

    # --- optional ML meta-filter (disabled until validated on real data) ------
    ml_filter_enabled: bool = False


def get_settings() -> Settings:
    return Settings()
