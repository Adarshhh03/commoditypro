"""Telegram alert channel.

Only the live engine's gated, high-conviction signals reach this module —
the quality filter lives upstream (ensemble + budget), not here. The
formatter includes every field the desk needs to act without opening a
chart. Failures are retried with backoff and never crash the engine.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

from ..ensemble import ScoredSignal

log = logging.getLogger(__name__)


class TelegramAlerter:
    def __init__(self, bot_token: str, chat_id: str):
        self.enabled = bool(bot_token and chat_id)
        self._url = f"https://api.telegram.org/bot{bot_token}/sendMessage" if self.enabled else ""
        self.chat_id = chat_id
        if not self.enabled:
            log.warning("telegram not configured (AE_TELEGRAM_BOT_TOKEN/CHAT_ID); alerts disabled")

    async def send(self, text: str, retries: int = 3) -> bool:
        if not self.enabled:
            log.info("ALERT (telegram disabled):\n%s", text)
            return False
        backoff = 2.0
        async with httpx.AsyncClient(timeout=15.0) as client:
            for attempt in range(retries + 1):
                try:
                    resp = await client.post(self._url, json={
                        "chat_id": self.chat_id, "text": text, "parse_mode": "HTML",
                        "disable_web_page_preview": True,
                    })
                    resp.raise_for_status()
                    return True
                except httpx.HTTPError as exc:
                    if attempt == retries:
                        log.error("telegram send failed permanently: %s", exc)
                        return False
                    await asyncio.sleep(backoff)
                    backoff *= 2
        return False


def format_signal(
    scored: ScoredSignal,
    qty: float,
    regime_label: str,
    macro_score: float,
    display_name: str,
) -> str:
    sig = scored.signal
    c = scored.components
    arrow = "🟢 LONG" if sig.direction > 0 else "🔴 SHORT"
    lines = [
        f"<b>{arrow} {display_name}</b> ({sig.symbol})",
        f"Strategy: {sig.strategy}   Conviction: <b>{scored.conviction:.0f}/100</b>",
        "",
        f"Entry:  <code>{sig.entry:.4g}</code>",
        f"Stop:   <code>{sig.stop:.4g}</code>  (invalidation)",
        f"Target: <code>{sig.target:.4g}</code>   R:R {sig.rr:.1f}",
        f"Size:   <code>{qty:.6g}</code>",
        "",
        f"Regime: {regime_label}",
        f"Scores — trend/HTF {c.get('htf', 0):.2f} · flow {c.get('orderflow', 0):.2f} · "
        f"macro {macro_score:+.2f} · vol {c.get('volatility', 0):.2f}",
        "",
        "Why:",
    ]
    lines += [f"• {r}" for r in sig.reasons]
    lines.append("\n⚠️ Exit half at target, trail remainder 3×ATR. Stop is hard invalidation.")
    return "\n".join(lines)
