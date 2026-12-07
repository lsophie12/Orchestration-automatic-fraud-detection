"""Envoie chaque matin le bilan des transactions de la veille."""

import os
import smtplib
from datetime import datetime, timedelta
from email.message import EmailMessage

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook

POSTGRES_CONN_ID = "fraud_db"
FRAUD_ALERT_THRESHOLD = 0.50
FRAUD_CRITICAL_THRESHOLD = 0.95


def fetch_daily_report() -> dict[str, object]:
    """Calcule le bilan de la veille directement depuis PostgreSQL."""
    report_date = (datetime.now() - timedelta(days=1)).date().isoformat()
    query = """
        SELECT
            COUNT(*) AS transaction_count,
            COUNT(*) FILTER (
                WHERE fraud_probability >= %(alert_threshold)s
            ) AS at_risk_count,
            COUNT(*) FILTER (
                WHERE fraud_probability >= %(critical_threshold)s
            ) AS fraud_count,
            COALESCE(SUM(amt), 0) AS total_amount,
            COALESCE(
                SUM(amt) FILTER (
                    WHERE fraud_probability >= %(critical_threshold)s
                ),
                0
            ) AS fraud_amount
        FROM transactions
        WHERE (created_at AT TIME ZONE 'Europe/Paris')::date = %(report_date)s::date
    """

    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)
    row = hook.get_first(
        query,
        parameters={
            "report_date": report_date,
            "alert_threshold": FRAUD_ALERT_THRESHOLD,
            "critical_threshold": FRAUD_CRITICAL_THRESHOLD,
        },
    )
    if row is None:
        raise RuntimeError("Impossible de récupérer le rapport quotidien.")

    transaction_count, at_risk_count, fraud_count, total_amount, fraud_amount = row
    report = {
        "report_date": report_date,
        "transaction_count": int(transaction_count),
        "at_risk_count": int(at_risk_count),
        "fraud_count": int(fraud_count),
        "total_amount": float(total_amount),
        "fraud_amount": float(fraud_amount),
    }
    print(f"Bilan récupéré : {report}")
    return report


def send_daily_report(ti) -> None:
    """Envoie le bilan quotidien par SMTP."""
    report = ti.xcom_pull(task_ids="fetch_daily_report")
    sender = os.getenv("FRAUD_EMAIL_SENDER", os.getenv("SMTP_USER", ""))
    recipient = os.getenv("FRAUD_EMAIL_RECIPIENT", "")
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER", "")
    smtp_password = os.getenv("SMTP_PASSWORD", "")
    smtp_use_tls = os.getenv("SMTP_USE_TLS", "true").lower() == "true"

    missing = [
        name for name, value in {
            "SMTP_USER": smtp_user,
            "SMTP_PASSWORD": smtp_password,
            "FRAUD_EMAIL_RECIPIENT": recipient,
        }.items() if not value
    ]
    if missing:
        raise RuntimeError("Configuration SMTP manquante : " + ", ".join(missing))

    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = f"[RAPPORT FRAUDE] {report['report_date']}"
    message.set_content(
        f"Bilan des transactions du {report['report_date']}\n\n"
        f"Transactions : {report['transaction_count']}\n"
        f"Transactions à risque : {report['at_risk_count']}\n"
        f"Transactions frauduleuses : {report['fraud_count']}\n"
        f"Montant total : {report['total_amount']:.2f}\n"
        f"Montant frauduleux : {report['fraud_amount']:.2f}\n\n"
        f"Seuil alerte : {FRAUD_ALERT_THRESHOLD:.0%}\n"
        f"Seuil critique : {FRAUD_CRITICAL_THRESHOLD:.0%}\n"
    )

    with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as smtp:
        if smtp_use_tls:
            smtp.starttls()
        smtp.login(smtp_user, smtp_password)
        smtp.send_message(message)

    print(f"Rapport envoyé à {recipient} via SMTP {smtp_host}:{smtp_port}.")


with DAG(
    dag_id="daily_fraud_report",
    start_date=datetime(2026, 1, 1),
    schedule="0 7 * * *",
    catchup=False,
    tags=["fraud", "report", "email"],
) as dag:
    fetch_report = PythonOperator(
        task_id="fetch_daily_report",
        python_callable=fetch_daily_report,
    )
    send_report = PythonOperator(
        task_id="send_daily_report",
        python_callable=send_daily_report,
    )

    fetch_report >> send_report
