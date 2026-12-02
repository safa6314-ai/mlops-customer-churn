"""Pipeline de Machine Learning pour Customer Churn."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def prepare_data(csv_path="Churn_Modelling.csv"):
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path)

    required = FEATURES + ["Exited"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    if df[required].isna().any().any():
        raise ValueError("Certaines valeurs sont manquantes.")

    x = df[FEATURES].copy()
    x["Gender"] = x["Gender"].map({"Female": 0, "Male": 1})

    if x["Gender"].isna().any():
        raise ValueError("Valeur Gender invalide.")

    y = df["Exited"].astype(int)

    if not y.isin([0, 1]).all():
        raise ValueError("Exited doit contenir 0 ou 1.")

    return train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=1,
    )


def train_model(x_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy : {accuracy:.2%}")
    print("\nRapport de classification :")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, predictions))

    return accuracy


def save_model(model, filename="classifier.joblib"):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans : {path}")


def load_model(filename="classifier.joblib"):
    path = Path(filename)

    if not path.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {path}")

    return joblib.load(path)
