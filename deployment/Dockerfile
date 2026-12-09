# Multi-stage, non-root production Dockerfile
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv venv /app/.venv && uv sync --no-dev --no-editable

FROM python:3.12-slim AS runtime

RUN groupadd --gid 10001 chatbot && useradd --uid 10001 --gid 10001 --create-home chatbot

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --chown=chatbot:chatbot pyproject.toml alembic.ini chatbot.yaml ./
COPY --chown=chatbot:chatbot alembic ./alembic
COPY --chown=chatbot:chatbot src ./src
COPY --chown=chatbot:chatbot data ./data

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CHATBOT_ENV=production

USER chatbot
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3)" || exit 1

CMD ["uvicorn", "chatbot.integrations.api_server:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "20"]
