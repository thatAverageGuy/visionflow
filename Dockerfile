FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.8.22 /uv /usr/local/bin/uv
COPY requirements-product.txt .
RUN uv pip sync --system --no-cache requirements-product.txt
COPY pyproject.toml README.md ./
COPY visionflow ./visionflow
RUN uv pip install --system --no-cache --no-deps . && useradd --system --create-home --uid 10001 visionflow && mkdir /data && chown visionflow /data
USER visionflow
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
# Listening beyond the container needs a sign-in, so run "user NAME --workspace /data" once first.
ENTRYPOINT ["visionflow"]
CMD ["serve", "--listen", "0.0.0.0", "--workspace", "/data"]
