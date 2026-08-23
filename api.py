"""FastAPI deployment for the trained customer churn model."""

from pathlib import Path
import time
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_FILE = Path(__file__).resolve().parent / "model" / "churn_model.joblib"

app = FastAPI(
    title="Customer Churn ML API",
    version="1.0.0"
)

model = joblib.load(MODEL_FILE)


class Customer(BaseModel):
    age: int
    tenure_months: int
    monthly_charges: float
    support_calls: int
    senior_customer: int
    contract: str
    internet_service: str
    payment_method: str


@app.get("/health")
def health():
    return {"status": "UP", "model_loaded": True}


@app.post("/predict")
def predict(customer: Customer):
    start = time.perf_counter()

    data = pd.DataFrame([customer.model_dump()])
    probability = float(model.predict_proba(data)[0, 1])
    prediction = int(probability >= 0.50)

    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "prediction": "CHURN" if prediction else "STAY",
        "churn_probability": round(probability, 4),
        "retention_action": (
            "Trigger retention campaign"
            if prediction
            else "Normal engagement"
        ),
        "latency_ms": round(latency_ms, 2)
    }
