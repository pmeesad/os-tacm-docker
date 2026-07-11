from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib

from .paths import PROCESSED_DIR, MODELS_DIR, REPORTS_DIR
from .train import FEATURE_COLUMNS


def _uncertainty_flag(confidence: float, sensor_status: str = "normal") -> str:
    if sensor_status == "faulty" or confidence < 0.55:
        return "high"
    if sensor_status == "warning" or confidence < 0.75:
        return "medium"
    return "low"


def _top_reasons(row: pd.Series, rec_type: str) -> tuple[str, str]:
    if rec_type == "irrigation":
        reasons = []
        if row["soil_moisture_pct"] < 25:
            reasons.append("root-zone soil moisture is below the stress threshold")
        if row["forecast_rainfall_24h_mm"] < 5:
            reasons.append("no meaningful rainfall is forecast in the next 24 hours")
        if row["evapotranspiration_mm"] > 4:
            reasons.append("evapotranspiration demand is high")
        if row["water_sensitivity"] == "high":
            reasons.append("the crop stage is water-sensitive")
        if not reasons:
            reasons.append("current field indicators do not show urgent water stress")
        reason = "; ".join(reasons)
        alt = "Delay 12 hours and recheck soil moisture" if row["forecast_rainfall_24h_mm"] > 2 else "Apply partial irrigation if pump capacity is limited"
        return reason, alt
    else:
        reasons = []
        if row["avg_humidity_pct"] > 80:
            reasons.append("humidity is high")
        if 25 <= row["air_temperature_c"] <= 34:
            reasons.append("temperature is in a disease-favorable range")
        if row["disease_symptom_flag"] == 1:
            reasons.append("field scouting reported disease symptoms")
        if row["ndvi_7d_change"] < -0.03:
            reasons.append("NDVI is declining")
        if row["canopy_cover_pct"] > 70:
            reasons.append("dense canopy can increase humidity around plants")
        if not reasons:
            reasons.append("current indicators show low disease pressure")
        reason = "; ".join(reasons)
        alt = "Inspect high-risk zones before treatment" if row["disease_symptom_flag"] == 0 else "Consult agronomist before treatment"
        return reason, alt


def latest_field_status(field_id: str | None = None, feature_path: Path = PROCESSED_DIR / "ml_training_features.csv") -> pd.DataFrame:
    df = pd.read_csv(feature_path, parse_dates=["date"])
    df = df.sort_values(["field_id", "date"])
    latest = df.groupby("field_id").tail(1).reset_index(drop=True)
    if field_id:
        latest = latest[latest["field_id"] == field_id]
    return latest


def generate_recommendations(feature_path: Path = PROCESSED_DIR / "ml_training_features.csv", out_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    latest = latest_field_status(feature_path=feature_path)
    irrigation_model = joblib.load(MODELS_DIR / "irrigation_need_v1.0.0.joblib")
    disease_model = joblib.load(MODELS_DIR / "disease_risk_v1.0.0.joblib")
    registry = pd.read_csv(PROCESSED_DIR / "model_registry.csv")

    recs = []
    for _, row in latest.iterrows():
        X = pd.DataFrame([row[FEATURE_COLUMNS]])
        # Irrigation
        irr_proba = irrigation_model.predict_proba(X)[0]
        irr_classes = irrigation_model.classes_
        irr_idx = list(irr_classes).index(1) if 1 in list(irr_classes) else int(np.argmax(irr_proba))
        irr_conf = float(irr_proba[irr_idx])
        need = int(irrigation_model.predict(X)[0])
        reason, alt = _top_reasons(row, "irrigation")
        action = "irrigate_within_24h" if need == 1 else "monitor_or_delay_irrigation"
        recs.append({
            "recommendation_id": f"REC-IRR-{row.field_id}-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
            "field_id": row.field_id,
            "date": pd.Timestamp(row.date).date().isoformat(),
            "model_id": registry.loc[registry.model_name == "irrigation_need_classifier", "model_id"].iloc[0],
            "recommendation_type": "irrigation",
            "recommended_action": action,
            "confidence": round(irr_conf, 3),
            "uncertainty_flag": _uncertainty_flag(irr_conf),
            "reason": reason,
            "alternative_action": alt,
            "data_snapshot_id": "snapshot-2026-07-11",
            "created_at": datetime.utcnow().isoformat(),
        })
        # Disease risk
        dis_proba = disease_model.predict_proba(X)[0]
        dis_classes = list(disease_model.classes_)
        pred = disease_model.predict(X)[0]
        dis_conf = float(dis_proba[dis_classes.index(pred)])
        reason, alt = _top_reasons(row, "disease")
        action_map = {"low": "monitor", "medium": "inspect_field", "high": "consult_agronomist_or_treat"}
        recs.append({
            "recommendation_id": f"REC-DIS-{row.field_id}-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
            "field_id": row.field_id,
            "date": pd.Timestamp(row.date).date().isoformat(),
            "model_id": registry.loc[registry.model_name == "disease_risk_classifier", "model_id"].iloc[0],
            "recommendation_type": "disease_risk",
            "recommended_action": action_map.get(pred, "inspect_field"),
            "confidence": round(dis_conf, 3),
            "uncertainty_flag": _uncertainty_flag(dis_conf),
            "reason": reason,
            "alternative_action": alt,
            "data_snapshot_id": "snapshot-2026-07-11",
            "created_at": datetime.utcnow().isoformat(),
        })

    rec_df = pd.DataFrame(recs)
    rec_df.to_csv(out_dir / "recommendation.csv", index=False)
    return rec_df


def create_demo_decisions_and_outcomes(out_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    rec_df = pd.read_csv(out_dir / "recommendation.csv")
    decisions = []
    outcomes = []
    rng = np.random.default_rng(42)
    for i, rec in rec_df.iterrows():
        user_action = "approved" if rec.confidence >= 0.72 else "revised"
        if rec.uncertainty_flag == "high":
            user_action = "overridden"
        decisions.append({
            "decision_id": f"DEC-{i+1:06d}",
            "recommendation_id": rec.recommendation_id,
            "user_role": "farmer" if i % 2 else "agronomist",
            "user_action": user_action,
            "override_reason": "low confidence or local constraint" if user_action == "overridden" else "",
            "comment": "synthetic user decision",
            "decision_timestamp": datetime.utcnow().isoformat(),
        })
        outcomes.append({
            "outcome_id": f"OUT-{i+1:06d}",
            "field_id": rec.field_id,
            "recommendation_id": rec.recommendation_id,
            "date": (datetime.utcnow() + timedelta(days=7)).date().isoformat(),
            "water_used_mm": round(float(rng.uniform(8, 28)), 2) if rec.recommendation_type == "irrigation" else 0.0,
            "disease_incidence_pct": round(float(rng.uniform(2, 18)), 2),
            "yield_estimate_ton_ha": round(float(rng.uniform(3.5, 8.5)), 2),
            "energy_used_kwh": round(float(rng.uniform(2, 18)), 2),
            "farmer_acceptance_score": int(rng.integers(3, 6)),
            "actual_result": "improved" if user_action in ["approved", "revised"] else "no_change",
        })
    decision_df = pd.DataFrame(decisions)
    outcome_df = pd.DataFrame(outcomes)
    decision_df.to_csv(out_dir / "decision_log.csv", index=False)
    outcome_df.to_csv(out_dir / "outcome.csv", index=False)
    return decision_df, outcome_df


if __name__ == "__main__":
    print(generate_recommendations().head())
    create_demo_decisions_and_outcomes()
