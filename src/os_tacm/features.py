from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .paths import SYNTHETIC_DIR, PROCESSED_DIR

PRESSURE_MAP = {"none": 0, "low": 1, "medium": 2, "high": 3}


def build_features(data_dir: Path = SYNTHETIC_DIR, out_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Build model-ready features using Pandas joins and rolling aggregations."""
    out_dir.mkdir(parents=True, exist_ok=True)

    fields = pd.read_csv(data_dir / "field.csv")
    farms = pd.read_csv(data_dir / "farm.csv")
    sensors = pd.read_csv(data_dir / "sensor_reading.csv", parse_dates=["timestamp"])
    stages = pd.read_csv(data_dir / "crop_stage.csv", parse_dates=["date"])
    weather = pd.read_csv(data_dir / "weather_daily", parse_dates=["date"]) if (data_dir / "weather_daily").exists() else None
    if weather is None:
        weather = pd.read_csv(data_dir / "weather_daily.csv", parse_dates=["date"])
    sat = pd.read_csv(data_dir / "satellite_index.csv", parse_dates=["date"])
    obs = pd.read_csv(data_dir / "field_observation.csv", parse_dates=["date"])

    sensors["date"] = sensors["timestamp"].dt.normalize()
    sensors = sensors.sort_values(["field_id", "timestamp"])
    sensors["soil_moisture_3d_avg"] = sensors.groupby("field_id")["soil_moisture_pct"].transform(lambda s: s.rolling(3, min_periods=1).mean())

    field_region = fields.merge(farms[["farm_id", "region", "irrigation_type", "farming_type"]], on="farm_id", how="left")

    df = sensors.merge(stages, on=["field_id", "date"], how="left")
    df = df.merge(sat, on=["field_id", "date"], how="left")
    df = df.merge(field_region[["field_id", "crop", "soil_type", "region", "irrigation_type", "farming_type"]], on="field_id", how="left")
    df = df.merge(weather, on=["region", "date"], how="left")

    # Observations are every few days; forward-fill within each field to simulate latest scouting state.
    obs2 = obs[["field_id", "date", "disease_symptom", "disease_severity", "pest_pressure", "weed_pressure"]].copy()
    df = df.merge(obs2, on=["field_id", "date"], how="left")
    df = df.sort_values(["field_id", "date"])
    for col in ["disease_symptom", "disease_severity", "pest_pressure", "weed_pressure"]:
        df[col] = df.groupby("field_id")[col].ffill().fillna("none")

    df["rainfall_3d_sum_mm"] = df.groupby("field_id")["rainfall_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["ndvi_7d_change"] = df.groupby("field_id")["ndvi"].transform(lambda s: s.diff(7)).fillna(0.0)
    df["disease_symptom_flag"] = (df["disease_symptom"] != "none").astype(int)
    df["pest_pressure_score"] = df["pest_pressure"].map(PRESSURE_MAP).fillna(0).astype(int)
    df["weed_pressure_score"] = df["weed_pressure"].map(PRESSURE_MAP).fillna(0).astype(int)

    # Transparent synthetic target logic.
    df["irrigation_rule_score"] = (
        (df["soil_moisture_pct"] < 25).astype(int)
        + (df["forecast_rainfall_24h_mm"] < 5).astype(int)
        + (df["evapotranspiration_mm"] > 4).astype(int)
        + (df["water_sensitivity"] == "high").astype(int)
        + (df["ndwi"] < 0.20).astype(int)
    )
    df["irrigation_needed_label"] = (df["irrigation_rule_score"] >= 3).astype(int)

    disease_score = (
        (df["avg_humidity_pct"] > 80).astype(int)
        + ((df["air_temperature_c"] >= 25) & (df["air_temperature_c"] <= 34)).astype(int)
        + (df["disease_symptom_flag"] == 1).astype(int)
        + (df["ndvi_7d_change"] < -0.03).astype(int)
        + (df["canopy_cover_pct"] > 70).astype(int)
        + (df["pest_pressure_score"] >= 2).astype(int)
    )
    df["disease_risk_label"] = pd.cut(disease_score, bins=[-1, 1, 3, 6], labels=["low", "medium", "high"]).astype(str)

    # Keep one record every 3 days for a manageable model table.
    df = df[df["days_after_planting"] >= 0].copy()
    df = df[df.groupby("field_id").cumcount() % 3 == 0].copy()
    df.insert(0, "feature_id", [f"FEAT-{i+1:06d}" for i in range(len(df))])

    keep_cols = [
        "feature_id", "field_id", "date", "crop", "soil_type", "irrigation_type", "farming_type",
        "soil_moisture_pct", "soil_moisture_3d_avg", "rainfall_3d_sum_mm", "forecast_rainfall_24h_mm",
        "evapotranspiration_mm", "humidity_pct", "avg_humidity_pct", "air_temperature_c", "soil_temperature_c",
        "soil_ph", "ec_ms_cm", "nitrogen_ppm", "ndvi", "ndwi", "ndvi_7d_change", "canopy_cover_pct",
        "surface_temperature_c", "crop_stage", "days_after_planting", "water_sensitivity", "nutrient_sensitivity",
        "disease_symptom_flag", "pest_pressure_score", "weed_pressure_score",
        "irrigation_needed_label", "disease_risk_label"
    ]
    feature_df = df[keep_cols].reset_index(drop=True)
    feature_df.to_csv(out_dir / "ml_training_features.csv", index=False)
    return feature_df


if __name__ == "__main__":
    features = build_features()
    print(features.shape)
