from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from os_tacm.paths import PROCESSED_DIR, REPORTS_DIR
from os_tacm.recommend import latest_field_status, generate_recommendations, create_demo_decisions_and_outcomes

app = FastAPI(
    title="OS-TACM API",
    description="Open-Source Trustworthy AI Crop Management demonstration API",
    version="0.1.0",
)


class DecisionRequest(BaseModel):
    user_role: str = Field(default="farmer", examples=["farmer", "agronomist", "extension_officer"])
    user_action: str = Field(default="approved", examples=["approved", "revised", "rejected", "overridden"])
    override_reason: Optional[str] = None
    comment: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "service": "os-tacm-api"}


@app.get("/fields")
def list_fields():
    fp = PROCESSED_DIR / "ml_training_features.csv"
    if not fp.exists():
        raise HTTPException(status_code=404, detail="Run scripts/run_demo.py first")
    df = pd.read_csv(fp)
    fields = sorted(df["field_id"].unique().tolist())
    return {"count": len(fields), "fields": fields}


@app.get("/fields/{field_id}/status")
def field_status(field_id: str):
    df = latest_field_status(field_id)
    if df.empty:
        raise HTTPException(status_code=404, detail="field_id not found")
    row = df.iloc[0].to_dict()
    return row


@app.post("/recommendations/generate")
def generate(field_id: Optional[str] = None):
    rec_df = generate_recommendations()
    create_demo_decisions_and_outcomes()
    if field_id:
        rec_df = rec_df[rec_df["field_id"] == field_id]
    return {"count": len(rec_df), "recommendations": rec_df.to_dict(orient="records")}


@app.get("/recommendations/{recommendation_id}")
def get_recommendation(recommendation_id: str):
    rec_file = PROCESSED_DIR / "recommendation.csv"
    if not rec_file.exists():
        raise HTTPException(status_code=404, detail="No recommendations generated")
    rec = pd.read_csv(rec_file)
    match = rec[rec["recommendation_id"] == recommendation_id]
    if match.empty:
        raise HTTPException(status_code=404, detail="recommendation_id not found")
    return match.iloc[0].to_dict()


@app.post("/recommendations/{recommendation_id}/decision")
def submit_decision(recommendation_id: str, request: DecisionRequest):
    decision_file = PROCESSED_DIR / "decision_log.csv"
    if decision_file.exists():
        decisions = pd.read_csv(decision_file)
    else:
        decisions = pd.DataFrame(columns=["decision_id", "recommendation_id", "user_role", "user_action", "override_reason", "comment", "decision_timestamp"])
    from datetime import datetime
    new_row = {
        "decision_id": f"DEC-API-{len(decisions)+1:06d}",
        "recommendation_id": recommendation_id,
        "user_role": request.user_role,
        "user_action": request.user_action,
        "override_reason": request.override_reason or "",
        "comment": request.comment or "",
        "decision_timestamp": datetime.utcnow().isoformat(),
    }
    decisions = pd.concat([decisions, pd.DataFrame([new_row])], ignore_index=True)
    decisions.to_csv(decision_file, index=False)
    return new_row


@app.get("/audit/recommendations/{recommendation_id}")
def audit_trail(recommendation_id: str):
    rec_file = PROCESSED_DIR / "recommendation.csv"
    dec_file = PROCESSED_DIR / "decision_log.csv"
    out_file = PROCESSED_DIR / "outcome.csv"
    if not rec_file.exists():
        raise HTTPException(status_code=404, detail="No recommendations generated")
    rec = pd.read_csv(rec_file)
    match = rec[rec["recommendation_id"] == recommendation_id]
    if match.empty:
        raise HTTPException(status_code=404, detail="recommendation_id not found")
    result = {"recommendation": match.iloc[0].to_dict()}
    if dec_file.exists():
        dec = pd.read_csv(dec_file)
        result["decisions"] = dec[dec["recommendation_id"] == recommendation_id].to_dict(orient="records")
    if out_file.exists():
        out = pd.read_csv(out_file)
        result["outcomes"] = out[out["recommendation_id"] == recommendation_id].to_dict(orient="records")
    result["audit_questions"] = {
        "what_data_were_used": result["recommendation"].get("data_snapshot_id"),
        "which_model_version": result["recommendation"].get("model_id"),
        "why_recommended": result["recommendation"].get("reason"),
        "uncertainty_reported": result["recommendation"].get("uncertainty_flag"),
        "what_happened_after_action": result.get("outcomes", []),
    }
    return result


@app.get("/metrics/sustainability")
def sustainability_metrics():
    out_file = PROCESSED_DIR / "outcome.csv"
    if not out_file.exists():
        raise HTTPException(status_code=404, detail="No outcome data generated")
    df = pd.read_csv(out_file)
    return {
        "records": int(len(df)),
        "avg_water_used_mm": float(df["water_used_mm"].mean()),
        "avg_disease_incidence_pct": float(df["disease_incidence_pct"].mean()),
        "avg_yield_estimate_ton_ha": float(df["yield_estimate_ton_ha"].mean()),
        "avg_energy_used_kwh": float(df["energy_used_kwh"].mean()),
        "avg_farmer_acceptance_score": float(df["farmer_acceptance_score"].mean()),
    }
