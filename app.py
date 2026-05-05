from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import json

app = FastAPI()

# Chargement des modèles et fichiers
try:
    model = joblib.load('phyto_synergy_model.pkl')
    explainer = joblib.load('shap_explainer.pkl')
    with open('feature_names.json') as f:
        feature_names = json.load(f)
except Exception as e:
    print(f'Erreur au chargement des modèles : {e}')

class PredictionRequest(BaseModel):
    patient: dict
    plant: dict

class PredictionResponse(BaseModel):
    score: float
    impacts: list

@app.get("/")
def root():
    return {"message": "Bienvenue sur PhytoLab API"}

@app.get("/health")
def health_check():
    """Point de contrôle essentiel pour Render"""
    status = "healthy"
    try:
        model.predict([[0]*len(feature_names)])
    except:
        status = "model_error"
    return {"status": status, "model_loaded": model is not None}

@app.post("/predict")
def predict(req: PredictionRequest):
    try:
        input_data = {**req.patient, **req.plant}
        input_array = np.array([[input_data[f] for f in feature_names]])

        score = float(model.predict(input_array)[0])
        shap_vals = explainer.shap_values(input_array)[0]

        impacts = [{"feature": f, "shap": float(shap_vals[i])} for i, f in enumerate(feature_names)]
        impacts.sort(key=lambda x: abs(x['shap']), reverse=True)

        return PredictionResponse(score=score, impacts=impacts[:5])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
