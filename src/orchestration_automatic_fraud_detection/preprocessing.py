"""Préparation commune des données pour l'entraînement et l'inférence."""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "is_fraud"

CATEGORICAL_FEATURES = ["merchant", "category", "gender", "state"]

NUMERICAL_FEATURES = [
    "amt",
    "lat",
    "long",
    "city_pop",
    "merch_lat",
    "merch_long",
    "distance_km",
    "transaction_hour",
    "transaction_dayofweek",
    "age",
]


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Transforme des transactions brutes en variables attendues par le modèle."""
    data = data.copy()

    # La source temps réel peut fournir une date avec fuseau horaire,
    # contrairement au CSV historique. On normalise les deux dates en UTC
    # puis on retire le fuseau pour pouvoir les soustraire sans erreur.
    transaction_date = pd.to_datetime(
        data["trans_date_trans_time"],
        errors="coerce",
        utc=True,
    ).dt.tz_localize(None)
    birth_date = pd.to_datetime(
        data["dob"],
        errors="coerce",
        utc=True,
    ).dt.tz_localize(None)
    data["transaction_hour"] = transaction_date.dt.hour
    data["transaction_dayofweek"] = transaction_date.dt.dayofweek
    data["age"] = ((transaction_date - birth_date).dt.days / 365.25).round(1)

    earth_radius_km = 6371.0
    latitude = np.radians(data["lat"])
    merchant_latitude = np.radians(data["merch_lat"])
    delta_latitude = np.radians(data["merch_lat"] - data["lat"])
    delta_longitude = np.radians(data["merch_long"] - data["long"])
    haversine_a = (
        np.sin(delta_latitude / 2) ** 2
        + np.cos(latitude)
        * np.cos(merchant_latitude)
        * np.sin(delta_longitude / 2) ** 2
    )
    data["distance_km"] = 2 * earth_radius_km * np.arcsin(np.sqrt(haversine_a))

    columns_to_drop = [
        TARGET,
        "trans_date_trans_time",
        "cc_num",
        "first",
        "last",
        "street",
        "city",
        "job",
        "zip",
        "trans_num",
        "dob",
        "unix_time",
    ]
    features = data.drop(columns=columns_to_drop, errors="ignore")
    expected_features = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    missing_features = sorted(set(expected_features) - set(features.columns))
    if missing_features:
        raise ValueError(f"Variables attendues absentes : {missing_features}")

    features[NUMERICAL_FEATURES] = features[NUMERICAL_FEATURES].astype("float64")
    return features[expected_features]


def prepare_training_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prépare les variables explicatives et la cible pour l'entraînement."""
    if TARGET not in data.columns:
        raise ValueError(f"La colonne cible {TARGET!r} est absente des données.")
    return prepare_features(data), data[TARGET].astype(int)
