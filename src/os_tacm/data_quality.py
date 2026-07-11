from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

from .paths import SYNTHETIC_DIR, REPORTS_DIR


def check_range(df: pd.DataFrame, col: str, low: float, high: float) -> int:
    if col not in df.columns:
        return 0
    return int(((df[col] < low) | (df[col] > high)).sum())


def validate_synthetic_data(data_dir: Path = SYNTHETIC_DIR, report_dir: Path = REPORTS_DIR) -> dict:
    """Run lightweight data-quality checks over synthetic CSV files."""
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {"tables": {}, "summary": {"total_issues": 0}}

    for csv_file in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(csv_file)
        issues = {}
        issues["row_count"] = int(len(df))
        issues["missing_cells"] = int(df.isna().sum().sum())
        issues["duplicate_rows"] = int(df.duplicated().sum())

        if csv_file.stem == "sensor_reading":
            issues["soil_moisture_out_of_range"] = check_range(df, "soil_moisture_pct", 0, 100)
            issues["humidity_out_of_range"] = check_range(df, "humidity_pct", 0, 100)
            issues["soil_ph_out_of_range"] = check_range(df, "soil_ph", 3, 10)
            issues["temperature_out_of_range"] = check_range(df, "air_temperature_c", -10, 60)
        elif csv_file.stem == "weather_daily":
            issues["negative_rainfall"] = int((df["rainfall_mm"] < 0).sum())
            issues["humidity_out_of_range"] = check_range(df, "avg_humidity_pct", 0, 100)
        elif csv_file.stem == "satellite_index":
            issues["ndvi_out_of_range"] = check_range(df, "ndvi", -1, 1)
            issues["ndwi_out_of_range"] = check_range(df, "ndwi", -1, 1)

        issue_count = sum(v for k, v in issues.items() if k not in ["row_count"] and isinstance(v, int))
        report["tables"][csv_file.stem] = issues
        report["summary"]["total_issues"] += issue_count

    out = report_dir / "data_quality_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = validate_synthetic_data()
    print(json.dumps(result["summary"], indent=2))
