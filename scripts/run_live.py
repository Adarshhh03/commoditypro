#!/usr/bin/env python3
"""Entry point for the live signal engine (used by Docker)."""

from __future__ import annotations

import asyncio
import logging
import os

from alpha_engine.config import get_settings
from alpha_engine.live.engine import LiveEngine


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("AE_LOG_LEVEL", "INFO"),
        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
    )
    engine = LiveEngine(get_settings())
    asyncio.run(engine.run_forever())


if __name__ == "__main__":
    main()
