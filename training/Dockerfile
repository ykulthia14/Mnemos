# Training job: one image for every step of the pipeline. Build from the PROJECT ROOT (it needs src/):
#   docker build -f training/Dockerfile -t movie-recommender-training .
#
# Run the steps in order, sharing the /data and /models volumes and the MLflow server:
#   docker run --rm -v data:/data movie-recommender-training python -m src.data.download
#   docker run --rm -v data:/data movie-recommender-training python -m src.data.clean
#   docker run --rm -v data:/data movie-recommender-training python -m src.data.features
#   docker run --rm -v data:/data -v models:/models --network <net> movie-recommender-training \
#       python -m src.train --export --register
# (With no command it runs `python -m src.train`.) Inside docker-compose the tracking server is
# reachable as http://mlflow:5000, which is the default below.
#
# TMDB_API_KEY is read from the environment (pass it with -e); it is deliberately not baked in.
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements.txt .
# Root requirements.txt is the canonical, pinned training dependency set.
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/data \
    MODEL_PATH=/models/hybrid.joblib \
    MLFLOW_TRACKING_URI=http://mlflow:5000 \
    MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT=true

RUN useradd --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /data /models && chown app:app /data /models
COPY --from=builder /install /usr/local

WORKDIR /app
COPY src ./src

USER app
VOLUME ["/data", "/models"]

CMD ["python", "-m", "src.train"]