# Automatic Fraud Detection

Pipeline ETL local de détection de fraude bancaire avec Apache Airflow.
Le projet récupère des transactions en temps réel, les transforme, les fait
évaluer par un modèle MLflow servi par FastAPI, puis stocke les résultats dans
PostgreSQL et envoie une notification si le risque dépasse le seuil d'alerte.

## 1. Objectifs

Le système répond aux deux besoins métier :

- détecter une transaction présentant un risque de fraude et envoyer une notification par e-mail ;
- envoyer chaque matin un bilan des transactions de la veille.

Les données historiques servent à entraîner le modèle. Les transactions récentes proviennent de l'API temps réel Jedha.

## 2. Architecture

<img width="1136" height="596" alt="image" src="https://github.com/user-attachments/assets/7388ad63-6c5f-4544-b68a-b8b3493350fe" />

```text
data/fraudTest.csv
        |
        v
train/train.py -----> MLflow Tracking + Model Registry
                              |
                       alias champion
                              |
                              v
                         FastAPI /predict
                              ^
                              |
API temps réel -> Airflow : extract -> transform -> predict -> load -> notify
                                             |                    |
                                             v                    v
                                      FastAPI /predict       PostgreSQL
                                                                  |
                                                                  v
                              Airflow daily_fraud_report -> e-mail quotidien
```

La stack fonctionne localement avec Docker Compose :

- **Airflow** orchestre les tâches ETL ;
- **Redis** sert de broker pour CeleryExecutor ;
- **PostgreSQL** stocke les transactions et les métadonnées Airflow ;
- **FastAPI** expose la prédiction du modèle ;
- **MLflow** conserve les runs, métriques, modèles et l'alias `champion`.

Le stockage applicatif est local : aucun bucket S3 n'est nécessaire.

## 3. Structure du dépôt

```text
.
├── airflow/
│   ├── Dockerfile
│   └── dags/
│       ├── realtime_fraud_pipeline.py  # ETL chaque minute
│       └── daily_fraud_report.py       # rapport de la veille à 7 h
├── api/
│   ├── Dockerfile
│   └── api.py                           # /health et /predict
├── database/
│   └── init.sql                          # rôle Airflow et table transactions
├── data/
│   └── fraudTest.csv                     # téléchargé séparément, non versionné
├── mlflow/
│   ├── mlflow.db                         # généré localement, non versionné
│   └── artifacts/                        # modèles générés localement
├── src/orchestration_automatic_fraud_detection/
│   └── preprocessing.py                  # préparation partagée train/API
├── train/train.py                        # entraînement et sélection champion
├── docker-compose.yml
└── .env.example
```

## 4. Prérequis

- Docker et Docker Compose ;
- `uv` ;
- un compte Gmail avec un mot de passe d'application si les e-mails sont activés.

## 5. Démarrage dans le bon ordre

### 5.1 Installer les dépendances Python locales

Depuis la racine du dépôt :

```bash
uv sync --all-groups
```

Cette installation est utile pour exécuter l'entraînement depuis le terminal. Les dépendances Airflow sont installées dans l'image Docker Airflow.

### 5.2 Télécharger les données historiques

Le fichier historique n'est pas versionné dans GitHub en raison de sa taille.
Il est disponible à l'adresse fournie par Jedha :

<https://lead-program-assets.s3.eu-west-3.amazonaws.com/M05-Projects/fraudTest.csv>

Depuis la racine du dépôt :

```bash
mkdir -p data
curl -L \
  "https://lead-program-assets.s3.eu-west-3.amazonaws.com/M05-Projects/fraudTest.csv" \
  -o data/fraudTest.csv
```

Le fichier doit être présent localement avant de lancer l'entraînement.

### 5.3 Préparer la configuration

```bash
cp .env.example .env
```

Renseigner dans `.env` :

```dotenv
_AIRFLOW_WWW_USER_USERNAME=airflow
_AIRFLOW_WWW_USER_PASSWORD=airflow
SMTP_USER=votre-adresse@gmail.com
SMTP_PASSWORD=votre-mot-de-passe-d-application
ENABLE_EMAIL_NOTIFICATIONS=true
FRAUD_EMAIL_SENDER=votre-adresse@gmail.com
FRAUD_EMAIL_RECIPIENT=votre-adresse@gmail.com
```

Pour tester sans envoyer de message, mettre `ENABLE_EMAIL_NOTIFICATIONS=false`.

### 5.4 Démarrer les services nécessaires à l'entraînement

MLflow doit être disponible avant de lancer `train.py`. PostgreSQL et Redis peuvent aussi être démarrés à ce moment-là :

```bash
docker compose up -d mlflow postgres redis
docker compose ps
```

MLflow est disponible sur <http://localhost:5000>.

### 5.5 Entraîner les modèles

Depuis la racine du dépôt :

```bash
uv run --group train python train/train.py --model-type random_forest
uv run --group train python train/train.py --model-type xgboost
```

Chaque entraînement charge le CSV, prépare les variables, effectue un split stratifié, entraîne le modèle, recherche le seuil maximisant le F1, enregistre les métriques et le modèle dans MLflow, puis attribue l'alias `champion` au meilleur modèle selon le F1 test.

### 5.6 Démarrer l'API et Airflow

Une fois qu'un modèle champion existe :

```bash
docker compose up -d --build
docker compose ps
```

Accès locaux :

- Airflow : <http://localhost:8080>
- MLflow : <http://localhost:5000>
- FastAPI : <http://localhost:8000/docs>

Identifiants Airflow par défaut : `airflow` / `airflow`, sauf modification dans `.env`.

Vérifier que l'API a bien chargé le champion :

```bash
curl http://localhost:8000/health
```

La réponse doit contenir `"model_loaded": true`, le `model_run_id`, le F1 test du modèle et son seuil.

## 6. Les deux DAGs Airflow

### 6.1 Pipeline temps réel

Le DAG `realtime_fraud_pipeline` est planifié chaque minute :

```text
extract_current_transactions
        >> transform_transactions
        >> predict_transactions
        >> load_transactions
        >> notify_fraud
```

- `extract_current_transactions` appelle `/current-transactions` ;
- `transform_transactions` adapte le payload au format attendu par l'API ;
- `predict_transactions` appelle `http://api:8000/predict` ;
- `load_transactions` insère la transaction et la prédiction dans PostgreSQL ;
- `notify_fraud` envoie un e-mail si la probabilité dépasse le seuil d'alerte.

Pour le déclencher manuellement :

```bash
docker compose exec airflow-worker \
  airflow dags trigger realtime_fraud_pipeline
```

### 6.2 Rapport quotidien

Le DAG `daily_fraud_report` est planifié à 7 h et récupère les transactions du jour précédent dans PostgreSQL :

```text
fetch_daily_report >> send_daily_report
```

Le rapport contient le nombre total de transactions, le nombre de transactions à risque, le nombre de transactions critiques, le montant total et le montant des transactions critiques.

Pour le tester manuellement :

```bash
docker compose exec airflow-worker \
  airflow dags trigger daily_fraud_report
```

Le rapport manuel porte sur la veille. Il peut donc afficher zéro si aucune transaction n'a été enregistrée à cette date.

## 7. Vérifications utiles

```bash
docker compose ps
docker compose logs --tail=100 api
docker compose logs --tail=100 airflow-worker
```

Vérifier les transactions stockées :

```bash
docker compose exec postgres \
  psql -U fraud -d fraud_detection \
  -c "SELECT id, merchant, fraud_probability, is_fraud, model_run_id, created_at FROM transactions ORDER BY created_at DESC LIMIT 5;"
```

Voir les DAGs détectés par Airflow :

```bash
docker compose exec airflow-worker airflow dags list
```

## 8. Seuils et notifications

Le modèle utilise son seuil optimisé pour calculer `is_fraud`. Le pipeline peut également utiliser un seuil d'alerte métier et un seuil critique pour les notifications et le rapport quotidien.

- seuil d'alerte : probabilité à partir de laquelle un e-mail est envoyé ; il est fixé à **50 %** ;
- seuil critique : niveau utilisé pour compter une transaction critique et son montant dans le rapport.

Ces seuils sont indépendants du seuil de classification appris par le modèle.

> **Remarque :** le seuil d'alerte de 50 % est un choix de démonstration. Il devra
> être adapté avant une utilisation réelle, en fonction du coût des faux positifs,
> du coût des fraudes non détectées et des performances observées sur de nouvelles
> données.

## 10. Limites connues

- L'API externe limite le nombre d'appels par minute ; le DAG ne fait donc qu'un appel par minute.
- Le système est prévu pour une démonstration locale, pas pour la production.
- Les données MLflow, PostgreSQL et les logs Docker sont persistés localement et exclus du dépôt par `.gitignore`.
- Le fichier historique est téléchargé séparément depuis l'URL Jedha et n'est pas versionné dans GitHub.
