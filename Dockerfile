FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY web ./web

RUN useradd --create-home --uid 10001 stt \
    && mkdir -p /models \
    && chown -R stt:stt /models /app
USER stt

ENV STT_MODEL_DIR=/models \
    STT_DEVICE=cpu \
    STT_COMPUTE_TYPE=int8

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
