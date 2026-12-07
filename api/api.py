"""API locale de prédiction de fraude.

Au démarrage, l'API charge le modèle associé à l'alias MLflow ``champion``.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import date, datetime

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict

from orchestration_automatic_fraud_detection.preprocessing import prepare_features

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "fraud-detector")
MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "champion")

MODEL = None
MODEL_RUN_ID: str | None = None
MODEL_THRESHOLD = 0.5
MODEL_F1: float | None = None


class PredictionRequest(BaseModel):
    """Données brutes nécessaires pour préparer une transaction."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "trans_date_trans_time": "2020-06-21T12:14:25",
                "merchant": "fraud_Kirlin and Sons",
                "category": "personal_care",
                "amt": 2.86,
                "gender": "M",
                "state": "SC",
                "lat": 33.9659,
                "long": -80.9355,
                "city_pop": 333497,
                "dob": "1968-03-19",
                "merch_lat": 33.986391,
                "merch_long": -81.200714,
            }
        }
    )

    trans_date_trans_time: datetime
    merchant: str
    category: str
    amt: float
    gender: str
    state: str
    lat: float
    long: float
    city_pop: float
    dob: date
    merch_lat: float
    merch_long: float


def load_champion_model() -> None:
    """Charge le modèle et les paramètres du modèle MLflow champion."""
    global MODEL, MODEL_RUN_ID, MODEL_THRESHOLD, MODEL_F1

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    run = client.get_run(model_version.run_id)
    MODEL_RUN_ID = model_version.run_id
    MODEL_F1 = float(run.data.metrics.get("test_f1", 0.0))
    MODEL_THRESHOLD = float(run.data.params.get("threshold", "0.5"))

    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    MODEL = mlflow.sklearn.load_model(model_uri)

    print(
        f"Modèle champion chargé : version={model_version.version}, "
        f"run={MODEL_RUN_ID}, test_f1={MODEL_F1:.4f}, "
        f"seuil={MODEL_THRESHOLD:.2f}"
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_champion_model()
    yield


app = FastAPI(
    title="Fraud Detection API",
    description="Prédit si une transaction est frauduleuse avec le meilleur modèle MLflow.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok" if MODEL is not None else "error",
        "model_loaded": MODEL is not None,
        "model_run_id": MODEL_RUN_ID,
        "model_test_f1": MODEL_F1,
        "threshold": MODEL_THRESHOLD,
    }


@app.post("/predict")
def predict(payload: PredictionRequest) -> dict[str, object]:
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Le modèle n'est pas chargé.")

    raw_transaction = pd.DataFrame([payload.model_dump()])
    features = prepare_features(raw_transaction)
    fraud_probability = float(MODEL.predict_proba(features)[0, 1])
    prediction = int(fraud_probability >= MODEL_THRESHOLD)

    return {
        "is_fraud": prediction,
        "fraud_probability": fraud_probability,
        "threshold": MODEL_THRESHOLD,
        "model_run_id": MODEL_RUN_ID,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
