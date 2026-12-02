from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import FEATURES, load_model

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="Churn Prediction API", version="0.1.0")

try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    model = None
    print(f"Erreur de chargement du modèle ({MODEL_PATH}) : {e}")


class ChurnFeatures(BaseModel):
    CreditScore: int = Field(..., examples=[619])
    Gender: Literal["Female", "Male"] = Field(..., examples=["Female"])
    Age: int = Field(..., examples=[42])
    Tenure: int = Field(..., examples=[2])
    Balance: float = Field(..., examples=[0.0])
    NumOfProducts: int = Field(..., examples=[1])
    HasCrCard: int = Field(..., examples=[1])
    IsActiveMember: int = Field(..., examples=[1])
    EstimatedSalary: float = Field(..., examples=[101348.88])


@app.get("/")
def health() -> dict:
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(features: ChurnFeatures) -> dict:
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args:
        features: les caractéristiques du client (Gender : "Female" ou "Male").
    Returns:
        dict: Un dictionnaire avec la prédiction du modèle (1 = churn, 0 = reste).
    Raises:
        HTTPException: Si une erreur survient pendant la prédiction.
    """
    if model is None:
        raise HTTPException(
            status_code=500,
            detail=f"Modèle non chargé. Vérifiez MODEL_PATH ({MODEL_PATH}).",
        )
    try:
        data = features.model_dump()
        # Même encodage que prepare_data() : Female -> 0, Male -> 1
        data["Gender"] = {"Female": 0, "Male": 1}[data["Gender"]]
        df = pd.DataFrame([data])[FEATURES]
        prediction = model.predict(df)
        return {"prediction": int(prediction[0])}
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Erreur pendant la prédiction : {e}"
        )
