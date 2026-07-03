FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[dashboard]"

COPY scripts ./scripts

RUN useradd -m runner && mkdir -p /app/data /app/state && chown -R runner /app
USER runner

ENV AE_DATA_DIR=/app/data \
    AE_STATE_DIR=/app/state

# default command runs the live signal engine; compose overrides for dashboard
CMD ["python", "scripts/run_live.py"]
