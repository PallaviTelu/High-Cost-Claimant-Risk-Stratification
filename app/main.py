"""
High-Cost Claimant Risk API
----------------------------
Serves next-year high-cost-claimant risk scores from the trained
XGBoost model. Mirrors the pattern used on the Medicare Cost Trend
Early-Warning Model project (FastAPI + joblib-serialized model).

Run locally:
    uvicorn app.main:app --reload --port 8000

Docs:
    http://localhost:8000/docs
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model.joblib")
PANEL_PATH = os.path.join(os.path.dirname(__file__), "..", "full_panel_with_labels.csv")

app = FastAPI(
    title="High-Cost Claimant Risk API",
    description="Predicts the probability a member becomes a high-cost claimant next year, "
                 "based on current-year utilization, cost, and chronic condition burden.",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)

FEATURE_COLUMNS = [
    'age_in_year', 'total_encounters', 'inpatient_encounters', 'emergency_encounters',
    'ambulatory_encounters', 'total_claim_cost', 'total_payer_coverage',
    'total_patient_responsibility', 'active_condition_count', 'medication_count',
    'has_commercial_payer', 'prior_year_cost', 'prior_year_inpatient',
    'prior_year_emergency', 'prior_year_conditions', 'INCOME', 'gender_M',
    'race_asian', 'race_black', 'race_hawaiian', 'race_native', 'race_other', 'race_white',
]

# Threshold learned during training (top 20% predicted-risk operating point)
RISK_THRESHOLD = 0.5245


class MemberFeatures(BaseModel):
    age_in_year: int = Field(..., ge=0, le=120, description="Member age in the current plan year")
    total_encounters: int = Field(..., ge=0)
    inpatient_encounters: int = Field(..., ge=0)
    emergency_encounters: int = Field(..., ge=0)
    ambulatory_encounters: int = Field(..., ge=0)
    total_claim_cost: float = Field(..., ge=0, description="Total claim cost this year, USD")
    total_payer_coverage: float = Field(..., ge=0)
    total_patient_responsibility: float = Field(..., ge=0)
    active_condition_count: int = Field(..., ge=0)
    medication_count: int = Field(..., ge=0)
    has_commercial_payer: int = Field(..., ge=0, le=1)
    prior_year_cost: float = Field(..., ge=0)
    prior_year_inpatient: float = Field(..., ge=0)
    prior_year_emergency: float = Field(..., ge=0)
    prior_year_conditions: float = Field(..., ge=0)
    INCOME: float = Field(..., ge=0)
    gender_M: int = Field(..., ge=0, le=1)
    race_asian: bool = False
    race_black: bool = False
    race_hawaiian: bool = False
    race_native: bool = False
    race_other: bool = False
    race_white: bool = False

    class Config:
        json_schema_extra = {
            "example": {
                "age_in_year": 61, "total_encounters": 5, "inpatient_encounters": 1,
                "emergency_encounters": 1, "ambulatory_encounters": 2, "total_claim_cost": 18500.0,
                "total_payer_coverage": 14800.0, "total_patient_responsibility": 3700.0,
                "active_condition_count": 4, "medication_count": 6, "has_commercial_payer": 1,
                "prior_year_cost": 9200.0, "prior_year_inpatient": 0, "prior_year_emergency": 1,
                "prior_year_conditions": 3, "INCOME": 58000, "gender_M": 1,
                "race_asian": False, "race_black": False, "race_hawaiian": False,
                "race_native": False, "race_other": False, "race_white": True,
            }
        }


class RiskResponse(BaseModel):
    risk_score: float
    risk_tier: str
    flagged_high_risk: bool
    threshold_used: float


class RiskSummary(BaseModel):
    total_members: int
    high_risk_count: int
    high_risk_pct: float
    avg_next_year_cost_high_risk: float
    avg_next_year_cost_low_risk: float


def _tier_from_score(score: float) -> str:
    if score >= 0.70:
        return "Very High"
    if score >= RISK_THRESHOLD:
        return "High"
    if score >= 0.30:
        return "Moderate"
    return "Low"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=RiskResponse)
def predict(member: MemberFeatures):
    try:
        row = pd.DataFrame([member.dict()])[FEATURE_COLUMNS]
        score = float(model.predict_proba(row)[:, 1][0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    return RiskResponse(
        risk_score=round(score, 4),
        risk_tier=_tier_from_score(score),
        flagged_high_risk=score >= RISK_THRESHOLD,
        threshold_used=RISK_THRESHOLD,
    )


@app.get("/risk-summary", response_model=RiskSummary)
def risk_summary():
    """Aggregate stats over the held-out patient-year panel, for a dashboard header."""
    df = pd.read_csv(PANEL_PATH)
    high_risk = df[df["high_cost_next_year"] == 1]
    low_risk = df[df["high_cost_next_year"] == 0]

    return RiskSummary(
        total_members=len(df),
        high_risk_count=len(high_risk),
        high_risk_pct=round(100 * len(high_risk) / len(df), 2),
        avg_next_year_cost_high_risk=round(high_risk["next_year_cost"].mean(), 2),
        avg_next_year_cost_low_risk=round(low_risk["next_year_cost"].mean(), 2),
    )
