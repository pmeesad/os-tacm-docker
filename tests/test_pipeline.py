from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from os_tacm.synthetic import generate_synthetic_data, SyntheticConfig
from os_tacm.data_quality import validate_synthetic_data
from os_tacm.features import build_features


def test_synthetic_generation(tmp_path):
    data = generate_synthetic_data(SyntheticConfig(n_farms=2, fields_per_farm=2, n_days=10), tmp_path)
    assert "farm" in data
    assert len(data["field"]) == 4


def test_feature_building_default():
    generate_synthetic_data(SyntheticConfig(n_farms=2, fields_per_farm=2, n_days=20))
    report = validate_synthetic_data()
    assert "summary" in report
    features = build_features()
    assert "irrigation_needed_label" in features.columns
    assert "disease_risk_label" in features.columns
