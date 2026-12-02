"""Pipeline MLOps avec Prefect pour Customer Churn."""

import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, task
from model_pipeline import (
    evaluate_model as evaluate_trained_model,
    prepare_data as prepare_dataset,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "classifier.joblib"
DATA_PATH = BASE_DIR / "Churn_Modelling.csv"

FILES = [
    "main.py",
    "model_pipeline.py",
    "pipeline_prefect.py",
    "app.py",
]


@task(name="install-dependencies")
def install_dependencies():
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="format-code")
def format_code():
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "black", *FILES],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="code-quality")
def code_quality():
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=88",
            *FILES,
        ],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="code-security")
def code_security():
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "bandit",
            "-r",
            *FILES,
        ],
        cwd=BASE_DIR,
        check=True,
    )

    subprocess.run(  # nosec B603
        [sys.executable, "-m", "pip_audit"],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="unit-tests")
def unit_tests():
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "pytest", "-v"],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="prepare-data")
def prepare_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Churn_Modelling.csv introuvable")

    print("Dataset trouvé :", DATA_PATH.name)


@task(name="train-model")
def train_model():
    print("Entraînement du modèle...")

    subprocess.run(  # nosec B603
        [sys.executable, "main.py"],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="save-model")
def save_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Le fichier classifier.joblib n'existe pas")

    print("Modèle sauvegardé :", MODEL_PATH.name)


@task(name="load-model")
def load_model():
    import joblib

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Le fichier classifier.joblib n'existe pas")

    model = joblib.load(MODEL_PATH)
    print("Modèle chargé avec succès :", type(model).__name__)

    return model


@task(name="evaluate-model")
def evaluate_model():
    model = load_model()

    x_train, x_test, y_train, y_test = prepare_dataset()

    print("Évaluation du modèle sur les données de test...")
    accuracy = evaluate_trained_model(model, x_test, y_test)

    print(f"Évaluation terminée. Accuracy : {accuracy:.2%}")

    return accuracy


@task(name="run-fastapi")
def run_fastapi():
    print("Lancement de l'API : http://127.0.0.1:8000/docs (Ctrl+C = stop)")

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",  # nosec B104
            "--port",
            "8000",
        ],
        cwd=BASE_DIR,
        check=True,
    )


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="train")
def train_flow():
    prepare_data()
    train_model()
    save_model()


@flow(name="evaluate")
def evaluate_flow():
    evaluate_model()


@flow(name="api")
def api_flow():
    run_fastapi()


@flow(name="all")
def all_flow():
    code_flow()
    prepare_data()
    train_model()
    save_model()
    evaluate_model()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate", "code", "api"],
        default="all",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow == "train":
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "api":
        api_flow()
