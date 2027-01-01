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
CMD ["python", "-m", "cityline.web"]
