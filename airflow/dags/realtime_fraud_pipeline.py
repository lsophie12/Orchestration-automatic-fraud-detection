"""Pipeline temps réel de détection et de stockage des fraudes."""

import json
import os
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage

import requests
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook

SOURCE_URL = "https://sdacelo-real-time-fraud-detection.hf.space/current-transactions"
PREDICTION_URL = "http://api:8000/predict"
POSTGRES_CONN_ID = "fraud_db"
FRAUD_ALERT_THRESHOLD = 0.05
FRAUD_CRITICAL_THRESHOLD = 0.95


def normalize_transaction(transaction: dict[str, object]) -> dict[str, object]:
    """Adapte le payload de la source au contrat de l'API locale."""
    normalized = transaction.copy()

    # La source temps réel utilise current_time en millisecondes epoch,
    # tandis que l'API locale attend trans_date_trans_time au format datetime.
    if "trans_date_trans_time" not in normalized and "current_time" in normalized:
        current_time = float(normalized["current_time"])
        if current_time > 10_000_000_000:
            current_time /= 1000
        normalized["trans_date_trans_time"] = datetime.fromtimestamp(
            current_time,
            tz=timezone.utc,
        ).isoformat()

    # Le modèle peut traiter une modalité d'état inconnue via son encodeur.
    normalized.setdefault("state", "UNKNOWN")
    return normalized


def extract_current_transactions() -> list[dict[str, object]]:
    """Récupère les transactions depuis l'API externe."""
    print(f"Appel de la source : {SOURCE_URL}")
    response = requests.get(SOURCE_URL, timeout=(10, 120))
    print(f"Réponse reçue avec le statut HTTP : {response.status_code}")
    response.raise_for_status()
    payload = response.json()

    if isinstance(payload, str):
        payload = json.loads(payload)

    if isinstance(payload, dict) and {"columns", "data"}.issubset(payload):
        columns = payload["columns"]
        transactions = [dict(zip(columns, values)) for values in payload["data"]]
    elif isinstance(payload, list):
        transactions = payload
    else:
        transactions = [payload]

    print(f"Nombre de transactions reçues : {len(transactions)}")

    return transactions


def transform_transactions(ti) -> list[dict[str, object]]:
    """Normalise les transactions avant leur envoi à l'API."""
    transactions = ti.xcom_pull(task_ids="extract_current_transactions") or []
    transformed = [normalize_transaction(transaction) for transaction in transactions]
    print(f"Nombre de transactions transformées : {len(transformed)}")
    return transformed


def predict_transactions(ti) -> list[dict[str, object]]:
    """Appelle l'API FastAPI pour prédire chaque transaction."""
    transactions = ti.xcom_pull(task_ids="transform_transactions") or []
    predictions = []

    for transaction in transactions:
        prediction_response = requests.post(
            PREDICTION_URL,
            json=transaction,
            timeout=60,
        )
        print("Réponse de l'API de prédiction : " f"{prediction_response.status_code}")
        if not prediction_response.ok:
            print(f"Détail de l'erreur API : {prediction_response.text}")
        prediction_response.raise_for_status()
        result = prediction_response.json()
        print(f"Résultat : {result}")
        predictions.append({"transaction": transaction, "prediction": result})

    return predictions


def load_transactions(ti) -> list[dict[str, object]]:
    """Charge les prédictions directement dans PostgreSQL."""
    predictions = ti.xcom_pull(task_ids="predict_transactions") or []
    stored = []

    if not predictions:
        print("Aucune transaction à charger.")
        return stored

    insert_query = """
        INSERT INTO transactions (
            transaction_at, merchant, category, amt, gender, state,
            lat, longitude, city_pop, dob, merch_lat, merch_long,
            fraud_probability, is_fraud, threshold, model_run_id
        ) VALUES (
            %(transaction_at)s, %(merchant)s, %(category)s, %(amt)s,
            %(gender)s, %(state)s, %(lat)s, %(longitude)s, %(city_pop)s,
            %(dob)s, %(merch_lat)s, %(merch_long)s,
            %(fraud_probability)s, %(is_fraud)s, %(threshold)s,
            %(model_run_id)s
        )
        RETURNING id
    """

    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)
    connection = hook.get_conn()

    try:
        with connection.cursor() as cursor:
            for item in predictions:
                transaction = item["transaction"]
                prediction = item["prediction"]
                cursor.execute(
                    insert_query,
                    {
                        "transaction_at": transaction["trans_date_trans_time"],
                        "merchant": transaction["merchant"],
                        "category": transaction["category"],
                        "amt": transaction["amt"],
                        "gender": transaction["gender"],
                        "state": transaction["state"],
                        "lat": transaction["lat"],
                        "longitude": transaction["long"],
                        "city_pop": transaction["city_pop"],
                        "dob": transaction["dob"],
                        "merch_lat": transaction["merch_lat"],
                        "merch_long": transaction["merch_long"],
                        "fraud_probability": prediction["fraud_probability"],
                        "is_fraud": bool(prediction["is_fraud"]),
                        "threshold": prediction["threshold"],
                        "model_run_id": prediction["model_run_id"],
                    },
                )
                transaction_id = cursor.fetchone()[0]
                stored_result = {
                    "stored": True,
                    "transaction_id": int(transaction_id),
                }
                print(f"Transaction enregistrée : {stored_result}")
                stored.append(stored_result)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    return stored


def send_fraud_notification(
    ti,
) -> None:
    """Envoie une alerte SMTP selon la probabilité de fraude."""
    if os.getenv("ENABLE_EMAIL_NOTIFICATIONS", "false").lower() != "true":
        print("Notifications e-mail désactivées pour ce test.")
        return

    predictions = (
        ti.xcom_pull(
            task_ids="predict_transactions",
        )
        or []
    )
    alert_threshold = float(
        os.getenv("FRAUD_ALERT_THRESHOLD", str(FRAUD_ALERT_THRESHOLD))
    )
    critical_threshold = float(
        os.getenv("FRAUD_CRITICAL_THRESHOLD", str(FRAUD_CRITICAL_THRESHOLD))
    )

    alert_predictions = [
        prediction
        for prediction in predictions
        if float(prediction["prediction"].get("fraud_probability", 0.0))
        >= alert_threshold
    ]

    if not alert_predictions:
        print("Aucune probabilité d'alerte : aucun e-mail envoyé.")
        return

    sender = os.getenv("FRAUD_EMAIL_SENDER", os.getenv("SMTP_USER", ""))
    recipient = os.getenv("FRAUD_EMAIL_RECIPIENT", "")
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER", "")
    smtp_password = os.getenv("SMTP_PASSWORD", "")
    smtp_use_tls = os.getenv("SMTP_USE_TLS", "true").lower() == "true"

    missing = [
        name
        for name, value in {
            "SMTP_USER": smtp_user,
            "SMTP_PASSWORD": smtp_password,
            "FRAUD_EMAIL_RECIPIENT": recipient,
        }.items()
        if not value
    ]
    if missing:
        raise RuntimeError("Configuration SMTP manquante : " + ", ".join(missing))

    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    probability = float(alert_predictions[0]["prediction"]["fraud_probability"])
    risk_label = "critique" if probability >= critical_threshold else "à risque"
    message["Subject"] = f"[FRAUD ALERT] Transaction {risk_label}"
    item = alert_predictions[0]
    transaction = item["transaction"]
    prediction = item["prediction"]
    message.set_content(
        "La transaction suivante présente un risque de fraude.\n\n"
        f"Marchand : {transaction.get('merchant', 'inconnu')}\n"
        f"Montant : {float(transaction.get('amt', 0)):.2f}\n"
        f"Niveau : {'CRITIQUE' if probability >= critical_threshold else 'ALERTE'}\n"
        f"Probabilité : {probability:.2%}\n"
        f"Seuil alerte : {alert_threshold:.2%}\n"
        f"Seuil critique : {critical_threshold:.2%}\n"
        f"Seuil de classification du modèle : {float(prediction['threshold']):.2%}\n"
        f"Modèle : {prediction['model_run_id']}"
    )

    with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as smtp:
        if smtp_use_tls:
            smtp.starttls()
        smtp.login(smtp_user, smtp_password)
        smtp.send_message(message)

    print(f"Notification envoyée à {recipient} via SMTP {smtp_host}:{smtp_port}.")


with DAG(
    dag_id="realtime_fraud_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule="* * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["fraud", "source"],
) as dag:
    extract_transactions = PythonOperator(
        task_id="extract_current_transactions",
        python_callable=extract_current_transactions,
        retries=2,
    )

    transform_transactions_task = PythonOperator(
        task_id="transform_transactions",
        python_callable=transform_transactions,
    )

    predict_transactions_task = PythonOperator(
        task_id="predict_transactions",
        python_callable=predict_transactions,
    )

    load_transactions_task = PythonOperator(
        task_id="load_transactions",
        python_callable=load_transactions,
    )

    notify_fraud = PythonOperator(
        task_id="notify_fraud",
        python_callable=send_fraud_notification,
    )

    (
        extract_transactions
        >> transform_transactions_task
        >> predict_transactions_task
        >> load_transactions_task
        >> notify_fraud
    )
