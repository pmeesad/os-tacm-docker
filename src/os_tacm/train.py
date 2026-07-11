from __future__ import annotations

from pathlib import Path
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from .paths import PROCESSED_DIR, MODELS_DIR, REPORTS_DIR


FEATURE_COLUMNS = [
    "crop", "soil_type", "irrigation_type", "farming_type", "crop_stage", "water_sensitivity", "nutrient_sensitivity",
    "soil_moisture_pct", "soil_moisture_3d_avg", "rainfall_3d_sum_mm", "forecast_rainfall_24h_mm",
    "evapotranspiration_mm", "humidity_pct", "avg_humidity_pct", "air_temperature_c", "soil_temperature_c",
    "soil_ph", "ec_ms_cm", "nitrogen_ppm", "ndvi", "ndwi", "ndvi_7d_change", "canopy_cover_pct",
    "surface_temperature_c", "days_after_planting", "disease_symptom_flag", "pest_pressure_score", "weed_pressure_score"
]
CATEGORICAL_COLUMNS = ["crop", "soil_type", "irrigation_type", "farming_type", "crop_stage", "water_sensitivity", "nutrient_sensitivity"]
NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]


def _utc_now_iso() -> str:
    """Return a timezone-aware UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _build_pipeline(random_state: int = 42) -> Pipeline:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_COLUMNS),
        ("cat", categorical_pipe, CATEGORICAL_COLUMNS),
    ])
    model = RandomForestClassifier(n_estimators=160, max_depth=12, min_samples_leaf=3, random_state=random_state, class_weight="balanced")
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def _feature_importance(pipe: Pipeline) -> pd.DataFrame:
    pre = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    num_names = NUMERIC_COLUMNS
    cat_names = list(pre.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(CATEGORICAL_COLUMNS))
    names = num_names + cat_names
    imp = model.feature_importances_
    return pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False)


def _metrics(
    y_true,
    y_pred,
    y_proba=None,
    classes=None,
    positive_class=None,
    average="weighted",
) -> dict:
    """Compute classification metrics with safe ROC-AUC handling.

    The original implementation used ``y_proba[:, 1]`` for every binary
    task. That is brittle when class ordering changes or when labels are
    strings. This function explicitly maps the requested positive class to
    the estimator's probability column. For multiclass tasks, it reports
    weighted one-vs-rest ROC-AUC when all required classes are present.
    """
    y_true_series = pd.Series(y_true).reset_index(drop=True)
    unique_true = list(pd.unique(y_true_series))
    class_labels = list(classes) if classes is not None else sorted(unique_true)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_labels).tolist(),
        "class_labels": [str(c) for c in class_labels],
        "test_class_distribution": {str(k): int(v) for k, v in y_true_series.value_counts().sort_index().items()},
    }

    if y_proba is None or len(unique_true) < 2:
        return metrics

    try:
        if len(class_labels) == 2:
            pos = positive_class if positive_class is not None else class_labels[-1]
            if pos not in class_labels:
                metrics["roc_auc_note"] = f"Positive class {pos!r} not found in estimator classes."
                return metrics
            pos_col = class_labels.index(pos)
            y_binary = (y_true_series == pos).astype(int)
            if y_binary.nunique() == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_binary, y_proba[:, pos_col]))
                metrics["roc_auc_positive_class"] = str(pos)
        else:
            # Multiclass ROC-AUC requires probability columns in the same order
            # as the supplied labels. It may be unavailable if the test split
            # does not contain every class, so failures are documented rather
            # than allowed to break training.
            metrics["roc_auc_ovr_weighted"] = float(
                roc_auc_score(
                    y_true,
                    y_proba,
                    labels=class_labels,
                    multi_class="ovr",
                    average="weighted",
                )
            )
    except Exception as exc:
        metrics["roc_auc_note"] = f"ROC-AUC not computed: {exc}"

    return metrics

def train_models(feature_path: Path = PROCESSED_DIR / "ml_training_features.csv", model_dir: Path = MODELS_DIR, report_dir: Path = REPORTS_DIR) -> dict:
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(feature_path)
    results = {}

    tasks = {
        "irrigation_need": "irrigation_needed_label",
        "disease_risk": "disease_risk_label",
    }
    for task_name, target in tasks.items():
        X = df[FEATURE_COLUMNS]
        y = df[target]
        stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=stratify)
        pipe = _build_pipeline()
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test) if hasattr(pipe.named_steps["model"], "predict_proba") else None
        model_classes = list(pipe.named_steps["model"].classes_)
        positive_class = 1 if task_name == "irrigation_need" else "high"
        if task_name == "disease_risk" and positive_class not in model_classes and "medium" in model_classes:
            # Fallback for older synthetic datasets that only contain low/medium labels.
            positive_class = "medium"
        metrics = _metrics(
            y_test,
            y_pred,
            y_proba=y_proba,
            classes=model_classes,
            positive_class=positive_class,
        )

        model_version = "v1.0.0"
        model_id = f"MODEL-{task_name.upper().replace('_','-')}-001"
        joblib.dump(pipe, model_dir / f"{task_name}_{model_version}.joblib")
        fi = _feature_importance(pipe).head(25)
        fi.to_csv(report_dir / f"{task_name}_feature_importance.csv", index=False)
        (report_dir / f"{task_name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        model_card = f"""
# Model Card: {task_name}

- Model ID: {model_id}
- Version: {model_version}
- Algorithm: RandomForestClassifier
- Target: {target}
- Training data: `data/processed/ml_training_features.csv`
- Training date: {_utc_now_iso()}
- Intended use: Demonstration of crop-management decision support on synthetic data.
- Out-of-scope use: Production agronomic advisory or real farm deployment.

## Metrics

```json
{json.dumps({k:v for k,v in metrics.items() if k not in ['classification_report','confusion_matrix']}, indent=2)}
```

## Key Caveats

This model was trained on synthetic data generated by transparent rules. It should be used only for OS-TACM demonstration and teaching.
"""
        (report_dir / f"model_card_{task_name}.md").write_text(model_card.strip()+"\n", encoding="utf-8")

        results[task_name] = {
            "model_id": model_id,
            "model_version": model_version,
            "model_path": str(model_dir / f"{task_name}_{model_version}.joblib"),
            "target": target,
            "metrics": metrics,
        }

    registry = []
    for task_name, res in results.items():
        registry.append({
            "model_id": res["model_id"],
            "model_name": f"{task_name}_classifier",
            "model_version": res["model_version"],
            "target_variable": res["target"],
            "algorithm": "RandomForestClassifier",
            "training_date": _utc_now_iso(),
            "training_data_snapshot": "snapshot-2026-07-11",
            "accuracy": res["metrics"].get("accuracy"),
            "f1_score": res["metrics"].get("f1_weighted"),
            "status": "deployed",
            "model_path": res["model_path"],
        })
    registry_df = pd.DataFrame(registry)
    registry_df.to_csv(PROCESSED_DIR / "model_registry.csv", index=False)
    return results


if __name__ == "__main__":
    print(json.dumps(train_models(), indent=2))