import joblib
import pandas as pd
from fastapi import FastAPI

MODEL_PATH = "models/model.joblib"
model = joblib.load(MODEL_PATH)
app = FastAPI(title="Autotab API")

@app.get("/health")
def health() -> dict:
    """Check that the API is running."""
    return {"status": "ok"}

@app.post("/predict")
def predict(rows: list[dict]) -> dict:
    """Predict the target for one or more rows"""
    df = pd.DataFrame(rows)
    predictions = model.predict(df)
    return {"predictions": predictions.tolist()}