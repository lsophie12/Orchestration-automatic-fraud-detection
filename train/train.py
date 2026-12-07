from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from orchestration_automatic_fraud_detection.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET,
    prepare_training_data,
)

RANDOM_STATE = 42
EXPERIMENT_NAME = "fraud-detection"
MODEL_NAME = "fraud-detector"

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "fraudTest.csv"
DATA_PATH = Path(os.getenv("DATA_PATH", DEFAULT_DATA_PATH))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")


def load_data(path: Path) -> pd.DataFrame:
    """Charge le CSV et vérifie la présence de la variable cible."""
    if not path.exists():
        raise FileNotFoundError(f"Fichier de données introuvable : {path}")

    data = pd.read_csv(path, index_col=0)
    if TARGET not in data.columns:
        raise ValueError(f"La colonne cible {TARGET!r} est absente du fichier.")

    return data


def build_pipeline(model_type: str, y_train: pd.Series) -> Pipeline:
    """Construit le preprocessing et le classifieur dans un pipeline unique."""
    numerical_preprocessor = Pipeline(
        steps=[
            ("imputation", SimpleImputer(strategy="median")),
            ("scaling", StandardScaler()),
        ]
    )
    categorical_preprocessor = Pipeline(
        steps=[
            ("imputation", SimpleImputer(strategy="most_frequent")),
            (
                "one_hot_encoding",
                OneHotEncoder(
                    drop="first", handle_unknown="ignore", sparse_output=True
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_preprocessor, NUMERICAL_FEATURES),
            ("categorical", categorical_preprocessor, CATEGORICAL_FEATURES),
        ]
    )

    if model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    elif model_type == "xgboost":
        negative_count = int((y_train == 0).sum())
        positive_count = int((y_train == 1).sum())
        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negative_count / max(positive_count, 1),
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Type de modèle inconnu : {model_type}")

    return Pipeline(steps=[("preprocessing", preprocessor), ("model", model)])


def find_best_threshold(
    y_true: pd.Series, probabilities: pd.Series
) -> tuple[float, float]:
    """Recherche le seuil maximisant le F1 sur les données d'entraînement."""
    best_threshold = 0.5
    best_f1 = 0.0

    for threshold_index in range(1, 100):
        threshold = threshold_index / 100
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, predictions, zero_division=0)
        if score > best_f1:
            best_threshold = threshold
            best_f1 = score

    return best_threshold, best_f1


def evaluate(
    y_true: pd.Series, probabilities: pd.Series, threshold: float
) -> dict[str, object]:
    """Calcule les métriques et rapports pour un seuil donné."""
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    report_text = classification_report(
        y_true, predictions, labels=[0, 1], zero_division=0
    )
    report = classification_report(
        y_true, predictions, labels=[0, 1], output_dict=True, zero_division=0
    )

    return {
        "predictions": predictions,
        "f1": f1_score(y_true, predictions, zero_division=0),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "confusion_matrix": {
            "labels": ["not_fraud", "fraud"],
            "values": matrix.tolist(),
        },
        "classification_report": report,
        "classification_report_text": report_text,
    }


def log_evaluation(evaluation: dict[str, object], prefix: str) -> None:
    """Enregistre les métriques et les rapports d'une évaluation dans MLflow."""
    mlflow.log_metric(f"{prefix}_f1", float(evaluation["f1"]))
    mlflow.log_metric(f"{prefix}_precision", float(evaluation["precision"]))
    mlflow.log_metric(f"{prefix}_recall", float(evaluation["recall"]))
    mlflow.log_dict(evaluation["confusion_matrix"], f"{prefix}_confusion_matrix.json")
    mlflow.log_dict(
        evaluation["classification_report"],
        f"{prefix}_classification_report.json",
    )
    confusion_matrix_data = evaluation["confusion_matrix"]
    confusion_matrix_table = pd.DataFrame(
        confusion_matrix_data["values"],
        index=["Réel : non fraude", "Réel : fraude"],
        columns=["Prédit : non fraude", "Prédit : fraude"],
    )
    mlflow.log_text(
        confusion_matrix_table.to_csv(),
        f"{prefix}_confusion_matrix.csv",
    )
    mlflow.log_text(
        str(evaluation["classification_report_text"]),
        f"{prefix}_classification_report.txt",
    )


def update_champion_model(run_id: str, test_f1: float) -> bool:
    """Associe l'alias champion au run si son F1 test est supérieur."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    champion_f1: float | None = None

    try:
        champion_version = client.get_model_version_by_alias(MODEL_NAME, "champion")
        champion_run = client.get_run(champion_version.run_id)
        champion_f1 = champion_run.data.metrics.get("test_f1")
    except Exception:
        # Le modèle enregistré ou l'alias peuvent ne pas encore exister.
        pass

    if champion_f1 is not None and test_f1 <= champion_f1:
        print(
            f"Champion conservé : F1 test {champion_f1:.4f} "
            f">= nouveau F1 {test_f1:.4f}"
        )
        return False

    model_uri = f"runs:/{run_id}/{MODEL_NAME}"
    model_version = mlflow.register_model(model_uri, MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, "champion", model_version.version)
    print(
        f"Nouveau champion : version {model_version.version}, " f"F1 test {test_f1:.4f}"
    )
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-type",
        choices=["random_forest", "xgboost"],
        default="random_forest",
        help="Modèle à entraîner (défaut : random_forest).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_data(DATA_PATH)
    features, target = prepare_training_data(data)

    print(f"Données : {DATA_PATH}")
    print(f"Variables catégorielles : {CATEGORICAL_FEATURES}")
    print(f"Variables numériques : {NUMERICAL_FEATURES}")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    pipeline = build_pipeline(args.model_type, y_train)
    run_name = f"{args.model_type}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    with mlflow.start_run(run_name=run_name) as run:
        pipeline.fit(x_train, y_train)
        train_probabilities = pipeline.predict_proba(x_train)[:, 1]
        threshold, train_f1 = find_best_threshold(y_train, train_probabilities)
        test_probabilities = pipeline.predict_proba(x_test)[:, 1]
        test_evaluation = evaluate(y_test, test_probabilities, threshold)

        mlflow.log_params(
            {
                "model_type": args.model_type,
                "random_state": RANDOM_STATE,
                "threshold": threshold,
                "features_count": len(features.columns),
                "train_rows": len(x_train),
                "test_rows": len(x_test),
            }
        )
        mlflow.log_text("\n".join(features.columns), "features_used.txt")
        mlflow.log_metric("train_f1_for_threshold_selection", train_f1)
        log_evaluation(test_evaluation, "test")

        signature = infer_signature(x_train, pipeline.predict(x_train))
        model_serialization = {
            "serialization_format": mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE
        }
        if args.model_type == "random_forest":
            model_serialization = {
                "serialization_format": mlflow.sklearn.SERIALIZATION_FORMAT_SKOPS,
                "skops_trusted_types": [
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree",
                ],
            }

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name=MODEL_NAME,
            **model_serialization,
            pip_requirements=[
                "mlflow>=3.18.0",
                "numpy>=2.5.5",
                "pandas>=3.1.1",
                "scikit-learn>=1.9.1",
                "xgboost>=3.4.1",
            ],
            signature=signature,
            input_example=x_test.head(3),
        )
        run_id = run.info.run_id

    # Le run est fermé avant toute interaction avec le registre des modèles.
    update_champion_model(run_id, float(test_evaluation["f1"]))

    print(f"Run MLflow : {run_id}")
    print(f"Modèle : {args.model_type}")
    print(f"Seuil choisi sur le train : {threshold:.2f}")
    print(f"F1 test : {test_evaluation['f1']:.4f}")
    confusion_matrix_data = test_evaluation["confusion_matrix"]
    confusion_matrix_table = pd.DataFrame(
        confusion_matrix_data["values"],
        index=["Réel : non fraude", "Réel : fraude"],
        columns=["Prédit : non fraude", "Prédit : fraude"],
    )
    print("\nMatrice de confusion :")
    print(confusion_matrix_table.to_string())
    print()
    print(test_evaluation["classification_report_text"])


if __name__ == "__main__":
    main()
