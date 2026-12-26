# The API only. Ollama, the contracts and the encoder weights stay outside the image:
# see compose.yaml. PyTorch is the CPU build (pyproject.toml, [tool.uv.sources]).
FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PATH=/app/.venv/bin:$PATH
WORKDIR /app

# Dependencies first, so that a code change does not download PyTorch again.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-install-project --extra dense --extra api --no-cache

COPY src ./src
COPY config ./config
COPY golden ./golden
RUN uv sync --frozen --no-editable --extra dense --extra api --no-cache \
    && useradd --create-home --uid 1000 app

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["legalrag", "serve", "--host", "0.0.0.0"]
