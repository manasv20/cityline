FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS base
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY cityline ./cityline
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 \
    CITYLINE_DB=/data/cityline.db CITYLINE_SPEND_FILE=/data/spend.json CITYLINE_HOST=0.0.0.0
EXPOSE 8000

# The web page on Fly.io (fly.toml picks this stage). A new disk belongs to root, so hand it to the app user first.
FROM base AS fly
USER root
CMD ["sh", "-c", "chown app /data && exec setpriv --reuid=app --regid=app --init-groups python -m cityline.web"]

# Last, so it is the default: the voice agent, which LiveKit Cloud runs. docker-compose.yml starts the web page separately.
FROM base
CMD ["python", "-m", "cityline.agent", "start"]
