FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY cityline ./cityline
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 \
    CITYLINE_DB=/data/cityline.db CITYLINE_SPEND_FILE=/data/spend.json CITYLINE_HOST=0.0.0.0
EXPOSE 8000
# The voice agent by default, which is what LiveKit Cloud runs. docker-compose.yml starts the web page separately.
CMD ["python", "-m", "cityline.agent", "start"]
