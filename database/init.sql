-- Base et utilisateur dédiés aux métadonnées Airflow.
-- Le serveur PostgreSQL est partagé avec la base applicative fraud_detection.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'airflow') THEN
        CREATE ROLE airflow LOGIN PASSWORD 'airflow';
    END IF;
END
$$;

SELECT 'CREATE DATABASE airflow OWNER airflow'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'airflow')\gexec

CREATE TABLE IF NOT EXISTS transactions (
    id BIGSERIAL PRIMARY KEY,
    transaction_at TIMESTAMPTZ NOT NULL,
    merchant TEXT NOT NULL,
    category TEXT NOT NULL,
    amt NUMERIC(12, 2) NOT NULL,
    gender TEXT NOT NULL,
    state TEXT NOT NULL,
    lat DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    city_pop DOUBLE PRECISION NOT NULL,
    dob DATE NOT NULL,
    merch_lat DOUBLE PRECISION NOT NULL,
    merch_long DOUBLE PRECISION NOT NULL,
    fraud_probability DOUBLE PRECISION NOT NULL,
    is_fraud BOOLEAN NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    model_run_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_transactions_transaction_at
    ON transactions (transaction_at);

CREATE INDEX IF NOT EXISTS idx_transactions_is_fraud
    ON transactions (is_fraud);
