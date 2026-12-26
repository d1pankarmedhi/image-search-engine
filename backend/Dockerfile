FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/backend \
    SAMPLE_DIR=/app/sample_imgs \
    DATA_DIR=/app/data/images \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    QDRANT_URL=http://qdrant:6333 \
    QDRANT_COLLECTION=image_search

WORKDIR /app

# ONNX Runtime needs OpenMP
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY backend ./backend
COPY sample_imgs ./sample_imgs

RUN mkdir -p /app/data/images

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=10 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--app-dir", "/app/backend", "--host", "0.0.0.0", "--port", "8000"]
