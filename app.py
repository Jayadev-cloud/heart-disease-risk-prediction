"""
app.py
FastAPI app that serves the trained Heart Disease (10-Year CHD) prediction model.

Run with:
    uvicorn app:app --reload

Then open:
    http://127.0.0.1:8000/docs   <- interactive Swagger UI to test it
"""

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------- Load trained artifacts ----------
model = joblib.load("heart_disease_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

app = FastAPI(
    title="Heart Disease Risk Prediction API",
    description="Predicts 10-year risk of Coronary Heart Disease (CHD) using patient data (Framingham dataset).",
    version="1.0.0",
)


# ---------- Request schema ----------
class PatientData(BaseModel):
    male: int = Field(..., description="1 = male, 0 = female")
    age: int
    education: int = Field(..., description="1-4 education level")
    currentSmoker: int = Field(..., description="1 = yes, 0 = no")
    cigsPerDay: float
    BPMeds: int = Field(..., description="On blood pressure medication: 1 = yes, 0 = no")
    prevalentStroke: int
    prevalentHyp: int
    diabetes: int
    totChol: float
    sysBP: float
    diaBP: float
    BMI: float
    heartRate: float
    glucose: float

    class Config:
        json_schema_extra = {
            "example": {
                "male": 1,
                "age": 55,
                "education": 2,
                "currentSmoker": 0,
                "cigsPerDay": 0,
                "BPMeds": 0,
                "prevalentStroke": 0,
                "prevalentHyp": 1,
                "diabetes": 0,
                "totChol": 240,
                "sysBP": 145,
                "diaBP": 90,
                "BMI": 28.0,
                "heartRate": 75,
                "glucose": 95,
            }
        }


class PredictionResponse(BaseModel):
    prediction: int
    risk_label: str
    probability_of_chd: float


# ---------- Routes ----------
@app.get("/")
def root():
    return {"message": "Heart Disease Risk Prediction API is running. Visit /docs to try it."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientData):
    # Build feature vector in the exact column order the model was trained on
    input_dict = patient.dict()
    input_row = np.array([[input_dict[col] for col in feature_columns]])

    # Random Forest was trained on unscaled data (see train.py) — no scaling needed here.
    # If you swap in a model trained on scaled data (e.g. Logistic Regression/SVM),
    # use: input_row = scaler.transform(input_row)

    prediction = int(model.predict(input_row)[0])
    probability = float(model.predict_proba(input_row)[0][1])

    return PredictionResponse(
        prediction=prediction,
        risk_label="High Risk of Heart Disease" if prediction == 1 else "Low Risk of Heart Disease",
        probability_of_chd=round(probability, 4),
    )
