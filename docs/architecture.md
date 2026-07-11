# OS-TACM Architecture

## Layered Architecture

| Layer | Purpose | Demo Components |
|---|---|---|
| Data acquisition | Generate synthetic field, sensor, weather, satellite, and observation data | `src/os_tacm/synthetic.py` |
| Data quality and governance | Validate missing values, ranges, duplicates, and metadata assumptions | `src/os_tacm/data_quality.py` |
| Feature engineering | Join and transform data into model-ready features | `src/os_tacm/features.py` |
| AI/ML modeling | Train irrigation and disease-risk models | `src/os_tacm/train.py` |
| Model governance | Save model artifacts, metrics, registry, and model cards | `artifacts/` and `data/processed/model_registry.csv` |
| Decision support | Generate recommendations, explanations, uncertainty flags, and alternatives | `src/os_tacm/recommend.py` |
| Human oversight | Record approvals, revisions, and overrides | `decision_log.csv` and API endpoint |
| Monitoring and audit | Track decisions, outcomes, and sustainability metrics | `outcome.csv` and API audit endpoint |

## Data-to-Decision Flow

```text
synthetic data → validation → feature engineering → scikit-learn model → recommendation → human decision → outcome → audit trail
```

## Trustworthy AI Evidence

Each recommendation stores:

- Data snapshot ID
- Model ID and version
- Confidence score
- Uncertainty flag
- Human-readable reason
- Alternative action
- User decision and override reason
- Outcome and sustainability metrics
