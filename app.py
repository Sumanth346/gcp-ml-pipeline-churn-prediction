from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(title="Churn Prediction API")

# Load model artifacts
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Wait to load until requested if models don't exist yet
def get_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, 'xgb_model.joblib'))
    encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.joblib'))
    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
    return model, encoder, scaler

class CustomerData(BaseModel):
    tenure_months: int
    monthly_charges: float
    contract_type: str

@app.get("/")
def health_check():
    return {"status": "healthy", "model": "XGBoost Churn Predictor"}

@app.post("/predict")
def predict_churn(data: CustomerData):
    model, encoder, scaler = get_artifacts()
    
    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])
    
    # Apply preprocessing
    df['contract_type'] = encoder.transform(df['contract_type'])
    df[['tenure_months', 'monthly_charges']] = scaler.transform(df[['tenure_months', 'monthly_charges']])
    
    # Predict
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]
    
    return {
        "churn_prediction": int(prediction),
        "churn_probability": float(probability),
        "risk_level": "High" if probability > 0.5 else "Low"
    }
