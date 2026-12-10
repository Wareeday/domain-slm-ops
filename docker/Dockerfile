# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DSLM_CONFIG=/app/configs/config.yaml
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

# ---------------- gateway ----------------
FROM base AS gateway
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ENV FASTEMBED_CACHE_PATH=/opt/fastembed_cache
RUN pip install ".[serve]" \
 && python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}')"
RUN useradd -m app && chown -R app /app /opt/fastembed_cache
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "dslm.serving.gateway:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

# ---------------- ui ----------------
FROM base AS ui
RUN pip install ".[ui]"
COPY src/dslm/ui/app.py ./ui_app.py
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8501
CMD ["streamlit", "run", "ui_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
