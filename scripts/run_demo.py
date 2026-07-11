from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from os_tacm.synthetic import generate_synthetic_data, SyntheticConfig
from os_tacm.data_quality import validate_synthetic_data
from os_tacm.features import build_features
from os_tacm.train import train_models
from os_tacm.recommend import generate_recommendations, create_demo_decisions_and_outcomes


def main():
    print("[1/6] Generating synthetic data...")
    generate_synthetic_data(SyntheticConfig())
    print("[2/6] Running data-quality checks...")
    validate_synthetic_data()
    print("[3/6] Building ML features...")
    features = build_features()
    print(f"      Feature table rows: {len(features)}")
    print("[4/6] Training scikit-learn models...")
    train_models()
    print("[5/6] Generating recommendations...")
    recs = generate_recommendations()
    print(f"      Recommendations: {len(recs)}")
    print("[6/6] Creating demo decision logs and outcomes...")
    create_demo_decisions_and_outcomes()
    print("OS-TACM demo is ready.")


if __name__ == "__main__":
    main()
