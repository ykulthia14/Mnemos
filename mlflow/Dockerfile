# MLflow tracking server + model registry.
#   docker build -t movie-recommender-mlflow mlflow/
#   docker run -p 5000:5000 -v mlflow-data:/mlflow movie-recommender-mlflow
# then open http://localhost:5000
#
# Storage (all under the /mlflow volume, so runs survive restarts):
#   /mlflow/mlflow.db     runs, params, metrics and the model registry (SQLite: fine for one user)
#   /mlflow/artifacts     files that runs upload (CSV tables, the model bundle)
# Clients upload artifacts through this server (--serve-artifacts), so they need no shared disk.
#
# MLFLOW_ALLOWED_HOSTS: MLflow rejects requests whose Host header isn't on this list (a protection
# against DNS-rebinding attacks), and /health stays 200 even when everything else is rejected with a
# 403. The default covers the compose service name "mlflow" and localhost on any port. If you reach
# the server by another name (a domain, a LAN IP), add it here.
FROM python:3.12-slim

# The server uses the FULL mlflow package. Training uses the lightweight mlflow-skinny client, pinned
# to the same version (see requirements.txt); keep the two in step.
ARG MLFLOW_VERSION=3.17.1
RUN pip install --no-cache-dir "mlflow==${MLFLOW_VERSION}"

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin mlflow \
    && mkdir -p /mlflow/artifacts && chown -R mlflow:mlflow /mlflow
USER mlflow
WORKDIR /mlflow

ENV MLFLOW_ALLOWED_HOSTS="mlflow,mlflow:*,localhost,localhost:*,127.0.0.1,127.0.0.1:*"
VOLUME /mlflow
EXPOSE 5000

# The first start creates the database and can take a minute; allow for it.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health', timeout=4)"

# `exec` makes the server PID 1 so it receives SIGTERM and shuts down cleanly.
CMD ["sh", "-c", "exec mlflow server --host 0.0.0.0 --port 5000 \
--backend-store-uri sqlite:////mlflow/mlflow.db \
--artifacts-destination /mlflow/artifacts --serve-artifacts \
--allowed-hosts \"$MLFLOW_ALLOWED_HOSTS\""]