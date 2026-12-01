# Build from the PROJECT ROOT (the image needs src/ as well as api/):
#   docker build -f api/Dockerfile -t movie-recommender-api .
#   docker run -p 8000:8000 -v "$(pwd)/models:/models:ro" movie-recommender-api
#
# The model artifact is NOT baked into the image: mount it at /models (or change MODEL_PATH).
# Build it first with `python -m src.inference.artifact`, using the library versions in
# api/requirements.txt.

# ---- stage 1: install dependencies into an isolated prefix ----
FROM python:3.12-slim AS builder
WORKDIR /build
COPY api/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---- stage 2: slim runtime image ----
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/models/hybrid.joblib

RUN useradd --create-home --shell /usr/sbin/nologin app
COPY --from=builder /install /usr/local

WORKDIR /app
COPY src ./src
COPY api ./api

USER app
EXPOSE 8000

# /ready only returns 200 once the model artifact has loaded.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready', timeout=4)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]