import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = os.getenv("MODEL_PATH", "best_model.joblib")
state = {}


@asynccontextmanager
async def lifespan(app):
    """Charge le modèle au démarrage de l'API."""
    try:
        state["model"] = load_model(MODEL_PATH)
    except OSError:
        print(f"Modèle introuvable : {MODEL_PATH}. Lancez d'abord l'entraînement.")
    yield
    state.clear()


app = FastAPI(title="API de prédiction de réadmission", lifespan=lifespan)


class PredictionRequest(BaseModel):
    features: dict[str, float]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "features": {
                        "gender_male": 0,
                        "time_in_hospital": 13,
                        "num_lab_procedures": 68,
                        "num_procedures": 2,
                        "num_medications": 28,
                        "number_diagnoses": 8,
                        "glipizide": 1,
                        "change": 1,
                        "diabetesMed": 1,
                        "age_num": 85,
                        "n_diabetes_meds": 2,
                        "race_Caucasian": 1,
                    }
                }
            ]
        }
    }


@app.get("/health")
def health():
    """Indique si l'API tourne et si le modèle est chargé."""
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict")
def predict_route(request: PredictionRequest):
    """
    Effectue une prédiction à partir des caractéristiques fournies.
    Les caractéristiques absentes sont mises à 0.
    """
    model = state.get("model")

    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé.")

    try:
        return predict(model, request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Erreur pendant la prédiction.")
