import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
import uvicorn

MODEL_DIR = Path(__file__).parent.parent / "models"

from contextlib import asynccontextmanager

model = None

@asynccontextmanager
async def lifespan(app):
    global model
    model = joblib.load(MODEL_DIR / "model.joblib")
    yield

app = FastAPI(
    title="Credit Risk Scoring API",
    description="Real-time credit risk scoring using XGBoost",
    lifespan=lifespan,
    version="1.0.0"
)

class CreditRiskInput(BaseModel):
    RevolvingUtilizationOfUnsecuredLines: float = Field(..., ge=0, le=1)
    age: int = Field(..., ge=18, le=100)
    NumberOfTime30_59DaysPastDueNotWorse: int = Field(..., ge=0, alias="NumberOfTime30-59DaysPastDueNotWorse")
    DebtRatio: float = Field(..., ge=0)
    MonthlyIncome: float = Field(..., ge=0)
    NumberOfOpenCreditLinesAndLoans: int = Field(..., ge=0)
    NumberOfTimes90DaysLate: int = Field(..., ge=0)
    NumberRealEstateLoansOrLines: int = Field(..., ge=0)
    NumberOfTime60_89DaysPastDueNotWorse: int = Field(..., ge=0, alias="NumberOfTime60-89DaysPastDueNotWorse")
    NumberOfDependents: int = Field(..., ge=0)

    
model_config = ConfigDict(populate_by_name=True)

class CreditRiskOutput(BaseModel):
    probability_of_default: float
    risk_score: int
    risk_band: str
    recommendation: str
    timestamp: str

def compute_risk_score(probability):
    score = int(850 - (probability * 550))
    return max(300, min(850, score))

def compute_risk_band(probability):
    if probability < 0.1:
        return "LOW", "Approve"
    elif probability < 0.3:
        return "MEDIUM", "Review"
    else:
        return "HIGH", "Decline"

def engineer_features(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])
    df.rename(columns={
        "NumberOfTime30_59DaysPastDueNotWorse": "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60_89DaysPastDueNotWorse": "NumberOfTime60-89DaysPastDueNotWorse"
    }, inplace=True)
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(0, 1)
    df["DebtRatio"] = df["DebtRatio"].clip(0, 1)
    df["TotalLate"] = (
        df["NumberOfTime30-59DaysPastDueNotWorse"]
        + df["NumberOfTime60-89DaysPastDueNotWorse"]
        + df["NumberOfTimes90DaysLate"]
    )
    df["IncomePerDependent"] = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)
    return df

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None, "timestamp": datetime.now().isoformat()}

@app.post("/predict", response_model=CreditRiskOutput)
def predict(input_data: CreditRiskInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        input_dict = input_data.model_dump(by_alias=True)
        df = engineer_features(input_dict)
        probability = round(float(model.predict_proba(df)[:, 1][0]), 4)
        risk_score = compute_risk_score(probability)
        risk_band, recommendation = compute_risk_band(probability)
        return CreditRiskOutput(
            probability_of_default=probability,
            risk_score=risk_score,
            risk_band=risk_band,
            recommendation=recommendation,
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict/batch")
def predict_batch(inputs: list[CreditRiskInput]):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return [predict(input_data) for input_data in inputs]

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
