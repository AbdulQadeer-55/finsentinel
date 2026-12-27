"""Prediction API. Set MODEL_PATH to use a model outside ./artifacts."""

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import build_features

app = FastAPI(title="FinSentinel", version="0.1.0")


class Transaction(BaseModel):
    timestamp: datetime
    amount: float = Field(gt=0)
    typical_amount: float = Field(gt=0, description="The customer's usual spend")
    distance_km: float = Field(ge=0, description="Distance from the customer's home")
    transactions_last_hour: int = Field(ge=0)
    category: Literal["grocery", "fuel", "restaurant", "electronics", "travel", "online"]


class Prediction(BaseModel):
    fraud_score: float
    flagged: bool


@lru_cache
def load_model() -> dict:
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
    if not path.exists():
        raise HTTPException(503, "Model not trained. Run: python -m finsentinel.train")
    return joblib.load(path)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": load_model()["name"]}


@app.post("/predict")
def predict(items: list[Transaction]) -> list[Prediction]:
    if not 1 <= len(items) <= 1000:
        raise HTTPException(422, "Send between 1 and 1000 transactions")
    bundle = load_model()
    features = build_features(pd.DataFrame([i.model_dump() for i in items]))
    scores = bundle["model"].predict_proba(features)[:, 1]
    return [
        Prediction(fraud_score=round(float(s), 4), flagged=bool(s >= bundle["threshold"]))
        for s in scores
    ]
