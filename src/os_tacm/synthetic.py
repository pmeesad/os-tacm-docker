from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd

from .paths import SYNTHETIC_DIR


@dataclass
class SyntheticConfig:
    n_farms: int = 8
    fields_per_farm: int = 4
    start_date: str = "2026-06-01"
    n_days: int = 90
    seed: int = 42


def _choice(rng, values):
    return values[int(rng.integers(0, len(values)))]


def generate_synthetic_data(config: SyntheticConfig = SyntheticConfig(), out_dir: Path = SYNTHETIC_DIR) -> Dict[str, pd.DataFrame]:
    """Generate synthetic crop-management data for the OS-TACM demo."""
    rng = np.random.default_rng(config.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    regions = ["Central", "Northern", "Northeastern", "Eastern"]
    provinces = ["Nakhon Pathom", "Chiang Mai", "Khon Kaen", "Chonburi", "Pathum Thani"]
    crops = ["rice", "maize", "cassava", "sugarcane"]
    varieties = {
        "rice": ["RD43", "KDML105", "Pathum Thani 1"],
        "maize": ["NK6253", "CP888", "Pacific999"],
        "cassava": ["Rayong 9", "Kasetsart 50", "Huay Bong 80"],
        "sugarcane": ["LK92-11", "K88-92", "UT12"],
    }
    soil_types = ["clay", "loam", "sandy", "silty"]
    farming_types = ["smallholder", "commercial", "cooperative"]
    irrigation_types = ["drip", "sprinkler", "flood", "rainfed"]

    farms = []
    for i in range(config.n_farms):
        farm_id = f"FARM-{i+1:03d}"
        farms.append({
            "farm_id": farm_id,
            "farm_name": f"Demo Farm {chr(65+i)}",
            "region": _choice(rng, regions),
            "province": _choice(rng, provinces),
            "farm_size_ha": round(float(rng.uniform(5, 85)), 2),
            "farming_type": _choice(rng, farming_types),
            "irrigation_type": _choice(rng, irrigation_types),
            "created_at": datetime(2026, 7, 1).isoformat(),
        })
    farm_df = pd.DataFrame(farms)

    fields = []
    field_counter = 1
    start_dt = datetime.fromisoformat(config.start_date)
    for _, farm in farm_df.iterrows():
        base_lat = 13.0 + rng.uniform(-2, 5)
        base_lon = 100.0 + rng.uniform(-2, 4)
        for _j in range(config.fields_per_farm):
            crop = _choice(rng, crops)
            planting_date = start_dt + timedelta(days=int(rng.integers(-10, 10)))
            expected_harvest = planting_date + timedelta(days=int(rng.integers(95, 150)))
            field_id = f"FIELD-{field_counter:03d}"
            fields.append({
                "field_id": field_id,
                "farm_id": farm.farm_id,
                "crop": crop,
                "variety": _choice(rng, varieties[crop]),
                "area_ha": round(float(rng.uniform(0.8, 9.5)), 2),
                "soil_type": _choice(rng, soil_types),
                "slope_percent": round(float(rng.uniform(0, 6)), 2),
                "latitude": round(float(base_lat + rng.normal(0, 0.03)), 6),
                "longitude": round(float(base_lon + rng.normal(0, 0.03)), 6),
                "planting_date": planting_date.date().isoformat(),
                "expected_harvest_date": expected_harvest.date().isoformat(),
            })
            field_counter += 1
    field_df = pd.DataFrame(fields)

    dates = [start_dt + timedelta(days=i) for i in range(config.n_days)]

    weather_rows = []
    for region in regions:
        phase = rng.uniform(0, 2*np.pi)
        for dt in dates:
            day = (dt - start_dt).days
            seasonal_temp = 30 + 3*np.sin(day / 18 + phase)
            rainfall = max(0, rng.gamma(1.5, 4.0) - rng.uniform(0, 3))
            if rng.random() < 0.55:
                rainfall = 0.0
            forecast = max(0, rainfall + rng.normal(0, 3))
            weather_rows.append({
                "weather_id": f"W-{region[:2].upper()}-{day+1:04d}",
                "region": region,
                "date": dt.date().isoformat(),
                "rainfall_mm": round(float(rainfall), 2),
                "forecast_rainfall_24h_mm": round(float(forecast), 2),
                "min_temp_c": round(float(seasonal_temp - rng.uniform(3, 6)), 2),
                "max_temp_c": round(float(seasonal_temp + rng.uniform(3, 7)), 2),
                "avg_humidity_pct": round(float(np.clip(65 + rainfall*1.4 + rng.normal(0, 8), 35, 98)), 2),
                "wind_speed_kmh": round(float(rng.uniform(2, 25)), 2),
                "evapotranspiration_mm": round(float(np.clip(4.5 + (seasonal_temp-30)*0.15 - rainfall*0.03 + rng.normal(0, 0.7), 1.0, 8.5)), 2),
            })
    weather_df = pd.DataFrame(weather_rows)

    sensor_rows = []
    crop_stage_rows = []
    sat_rows = []
    obs_rows = []

    for _, field in field_df.iterrows():
        region = farm_df.loc[farm_df.farm_id == field.farm_id, "region"].iloc[0]
        planting = datetime.fromisoformat(field.planting_date)
        soil_base = {"clay": 34, "loam": 30, "sandy": 22, "silty": 29}[field.soil_type]
        moisture = soil_base + rng.normal(0, 3)
        ndvi = rng.uniform(0.35, 0.55)

        # Create a small number of field-level disease pressure episodes so the
        # downstream disease-risk target contains low/medium/high examples.
        # These episodes are synthetic and intentionally transparent for audit.
        disease_hotspot = bool(rng.random() < 0.50)
        disease_start_idx = int(rng.integers(25, 55))
        disease_duration = int(rng.integers(24, 42))
        disease_end_idx = disease_start_idx + disease_duration

        for idx, dt in enumerate(dates):
            dap = max(0, (dt - planting).days)
            if dap < 25:
                stage = "seedling"
                water_sens = "medium"
                nutrient_sens = "medium"
            elif dap < 55:
                stage = "vegetative"
                water_sens = "medium"
                nutrient_sens = "high"
            elif dap < 85:
                stage = "flowering"
                water_sens = "high"
                nutrient_sens = "high"
            elif dap < 115:
                stage = "grain_fill"
                water_sens = "high"
                nutrient_sens = "medium"
            else:
                stage = "maturity"
                water_sens = "low"
                nutrient_sens = "low"

            disease_window = (
                disease_hotspot
                and disease_start_idx <= idx <= disease_end_idx
                and stage in ["vegetative", "flowering", "grain_fill"]
            )

            wrow = weather_df[(weather_df.region == region) & (weather_df.date == dt.date().isoformat())].iloc[0]
            rainfall = wrow.rainfall_mm
            et = wrow.evapotranspiration_mm
            moisture = np.clip(moisture + rainfall*0.45 - et*0.55 + rng.normal(0, 2.2), 6, 58)
            humidity = np.clip(wrow.avg_humidity_pct + rng.normal(0, 4), 25, 100)
            air_temp = (wrow.min_temp_c + wrow.max_temp_c)/2 + rng.normal(0, 1.2)
            if disease_window:
                humidity = np.clip(humidity + rng.uniform(6, 14), 25, 100)
            soil_temp = air_temp - rng.uniform(1, 4)
            ph = np.clip({"clay": 6.6, "loam": 6.3, "sandy": 5.8, "silty": 6.5}[field.soil_type] + rng.normal(0, 0.35), 4.3, 8.5)
            ec = np.clip(rng.normal(1.1, 0.4), 0.05, 4.0)
            nitrogen = max(5, rng.normal(48, 12) - dap*0.05)
            status = "normal" if rng.random() > 0.04 else _choice(rng, ["warning", "faulty"])

            sensor_rows.append({
                "sensor_reading_id": f"SR-{field.field_id}-{idx+1:04d}",
                "field_id": field.field_id,
                "timestamp": datetime.combine(dt.date(), datetime.min.time()).replace(hour=8).isoformat(),
                "soil_moisture_pct": round(float(moisture), 2),
                "soil_temperature_c": round(float(soil_temp), 2),
                "air_temperature_c": round(float(air_temp), 2),
                "humidity_pct": round(float(humidity), 2),
                "soil_ph": round(float(ph), 2),
                "ec_ms_cm": round(float(ec), 2),
                "nitrogen_ppm": round(float(nitrogen), 2),
                "sensor_status": status,
            })

            crop_stage_rows.append({
                "crop_stage_id": f"CS-{field.field_id}-{idx+1:04d}",
                "field_id": field.field_id,
                "date": dt.date().isoformat(),
                "days_after_planting": int(dap),
                "crop_stage": stage,
                "water_sensitivity": water_sens,
                "nutrient_sensitivity": nutrient_sens,
            })

            growth_signal = np.clip((dap / 80) if dap < 80 else (1.15 - (dap-80)/160), 0.1, 0.92)
            stress_penalty = max(0, (24 - moisture)/45) + max(0, (35 - nitrogen)/120)
            disease_stress = rng.uniform(0.04, 0.10) if disease_window else 0.0
            ndvi = np.clip(0.25 + 0.62*growth_signal - stress_penalty - disease_stress + rng.normal(0, 0.025), 0.12, 0.90)
            ndwi = np.clip(0.05 + moisture/100 + rng.normal(0, 0.04), -0.2, 0.65)
            canopy = np.clip(ndvi*100 + rng.normal(0, 7), 10, 96)
            veg_status = "good" if ndvi > 0.65 and moisture > 25 else "stressed" if moisture < 22 or ndvi < 0.35 else "moderate"
            cloud = bool(rng.random() < 0.12)
            sat_rows.append({
                "satellite_index_id": f"SI-{field.field_id}-{idx+1:04d}",
                "field_id": field.field_id,
                "date": dt.date().isoformat(),
                "ndvi": round(float(ndvi), 3),
                "ndwi": round(float(ndwi), 3),
                "canopy_cover_pct": round(float(canopy), 2),
                "surface_temperature_c": round(float(air_temp + rng.uniform(1, 6) + (25-moisture)*0.08), 2),
                "cloud_flag": cloud,
                "vegetation_status": veg_status,
            })

            if idx % 5 == 0:
                disease_risk_score = (
                    int(humidity > 80)
                    + int(25 <= air_temp <= 34)
                    + int(ndvi < 0.45)
                    + int(canopy > 70)
                    + int(moisture > 32)
                    + int(disease_window)
                )
                pest_lambda = 0.8 + (stage in ["flowering", "grain_fill"])*0.5 + (1.4 if disease_window else 0.0)
                pest_score = int(np.clip(rng.poisson(pest_lambda), 0, 3))
                if disease_window:
                    pest_score = max(pest_score, 2)
                weed_score = int(np.clip(rng.poisson(0.7 + (stage == "vegetative")*0.7), 0, 3))
                symptom = "none"
                sev = "none"
                if disease_window and rng.random() < 0.95:
                    symptom = _choice(rng, ["leaf_spot", "mildew", "blight"])
                    sev = _choice(rng, ["medium", "high"])
                elif disease_risk_score >= 4 and rng.random() < 0.65:
                    symptom = _choice(rng, ["leaf_spot", "mildew", "blight"])
                    sev = _choice(rng, ["medium", "high"])
                elif disease_risk_score >= 3 and rng.random() < 0.40:
                    symptom = _choice(rng, ["leaf_spot", "mildew"])
                    sev = "low"
                pest_pressure = ["none", "low", "medium", "high"][pest_score]
                weed_pressure = ["none", "low", "medium", "high"][weed_score]
                obs_rows.append({
                    "observation_id": f"OBS-{field.field_id}-{idx+1:04d}",
                    "field_id": field.field_id,
                    "date": dt.date().isoformat(),
                    "observer_role": _choice(rng, ["farmer", "agronomist", "extension_officer"]),
                    "disease_symptom": symptom,
                    "disease_severity": sev,
                    "pest_pressure": pest_pressure,
                    "weed_pressure": weed_pressure,
                    "notes": "synthetic scouting record",
                })

    dfs = {
        "farm": farm_df,
        "field": field_df,
        "weather_daily": weather_df,
        "sensor_reading": pd.DataFrame(sensor_rows),
        "crop_stage": pd.DataFrame(crop_stage_rows),
        "satellite_index": pd.DataFrame(sat_rows),
        "field_observation": pd.DataFrame(obs_rows),
    }
    for name, df in dfs.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    return dfs


if __name__ == "__main__":
    generate_synthetic_data()
    print(f"Synthetic data written to {SYNTHETIC_DIR}")