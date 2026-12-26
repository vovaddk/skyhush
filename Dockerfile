# Runs the demo: alert service, dashboard and simulated nodes. No PyTorch in the image.
FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-fund --no-audit
COPY web/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.13.10-python3.13-trixie-slim
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-install-project
COPY src/ src/
RUN uv sync --locked
COPY models/ models/
COPY --from=web /web/dist web/dist
RUN useradd --create-home skyhush
USER skyhush
EXPOSE 8090
HEALTHCHECK --interval=10s --start-period=60s --retries=6 CMD ["/app/.venv/bin/python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8090/healthz', timeout=3)"]
CMD ["/app/.venv/bin/skyhush", "demo", "--host", "0.0.0.0"]
