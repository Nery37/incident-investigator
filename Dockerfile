# The investigator API (REST + A2A + MCP over HTTP) in one image.
# The search index is built HERE, at build time: the embeddings are local (fastembed, ONNX on CPU), so it costs
# $0, needs no API key, and the running service needs no external vector database.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_PATH=/app/.models \
    HF_HUB_DISABLE_TELEMETRY=1 \
    OTEL_INSTRUMENTATION_A2A_SDK_ENABLED=false \
    PORT=8080

WORKDIR /app

# dependencies first, so a code change does not reinstall them
COPY pyproject.toml README.md LICENSE ./
RUN mkdir investigator && touch investigator/__init__.py \
 && pip install ".[serve]" && pip uninstall -y incident-investigator && rm -rf investigator

COPY investigator ./investigator
COPY data ./data
COPY config.example.yaml ./

# download the four ONNX models and build the Qdrant index (dense + BM25 + ColBERT) into the image
RUN python -m investigator.retrieval.index \
 && python -c "from investigator.retrieval.encoders import Encoders; e = Encoders(); e._cross" \
 && useradd --create-home --uid 10001 app && chown -R app /app  && mkdir /state && chown app /state

# the spend ledger: a volume here (a bucket on Cloud Run) keeps the daily cap across restarts. The folder is
# created owned by `app`, so a new Docker volume mounted on it inherits a writable owner.
ENV INVESTIGATOR_STATE_DIR=/state

USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s CMD python -c "import urllib.request, os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"
CMD ["sh", "-c", "exec uvicorn investigator.api.main:create_app --factory --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips '*'"]
