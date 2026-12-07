FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

# Code source de l'application et du preprocessing partagé.
COPY pyproject.toml uv.lock ./
COPY src ./src
COPY api ./api

# Installation des dépendances depuis le projet UV.
RUN uv sync --group api --no-dev

ENV PYTHONUNBUFFERED=1
ENV MLFLOW_TRACKING_URI=http://mlflow:5000

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "--group", "api", "uvicorn", "api.api:app", "--host", "0.0.0.0", "--port", "8000"]
