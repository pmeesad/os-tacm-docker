# OS-TACM Docker

**Open-Source Trustworthy AI Crop Management Reference Implementation**

OS-TACM is a demonstration project for trustworthy AI-based crop-management decision support. It shows a reproducible path from synthetic farm data to data-quality checks, feature engineering, scikit-learn model training, recommendation generation, human decision logging, outcome tracking, and audit evidence.

This repository is a companion implementation for the framework **Open-Source Trustworthy AI Crop Management (OS-TACM)**.

## What This Project Demonstrates

- Synthetic crop-management data generation
- Pandas-based ETL and feature engineering
- Data-quality checks and validation reports
- scikit-learn machine-learning pipelines
- Irrigation-need prediction
- Disease-risk classification
- Farmer-readable recommendation generation
- Human approval / override decision logging
- Outcome and sustainability evidence
- FastAPI recommendation service
- Docker Compose reference stack
- Optional PostgreSQL/PostGIS, MinIO, MLflow, and Superset services

## Demo Scenario

The main scenario is **AI-supported irrigation and disease-risk decision support**. The system uses synthetic soil sensor readings, weather forecasts, crop-stage data, satellite indicators, and field observations to generate recommendations such as:

> Irrigate within 24 hours because root-zone moisture is below threshold, no rainfall is forecast, and the crop is in a water-sensitive stage.

Each recommendation includes a confidence score, explanation, uncertainty flag, alternative action, model version, data snapshot, and audit trail.

## Quick Start: Local Python

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/run_demo.py
uvicorn api.app.main:app --reload --host 0.0.0.0 --port 8000
```

Open:

- API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## Quick Start: Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

API docs will be available at:

```text
http://localhost:8000/docs
```

Optional services:

- PostgreSQL/PostGIS: `localhost:5432`
- MinIO: `http://localhost:9001`
- MLflow: `http://localhost:5000`
- Superset: `http://localhost:8088` if enabled in compose profile

## Main Pipeline

```text
Synthetic data
  ↓
Pandas validation and feature engineering
  ↓
scikit-learn model training
  ↓
Model artifacts and model cards
  ↓
Recommendation generation
  ↓
Human decision log
  ↓
Outcome and sustainability evidence
  ↓
Audit trail
```

## Repository Structure

```text
os-tacm-docker/
├── api/                    # FastAPI app
├── artifacts/              # Trained models, metrics, reports
├── data/                   # Synthetic and processed CSV data
├── database/               # SQL schema and load scripts
├── docs/                   # Architecture, data dictionary, governance notes
├── scripts/                # Demo and utility scripts
├── src/os_tacm/            # Python package for OS-TACM pipeline
├── tests/                  # Basic tests
├── docker-compose.yml
└── README.md
```

## Disclaimer

This project is for research, teaching, and demonstration only. It is not a production agronomic advisory system. Recommendations are generated from synthetic data and simplified rules/models.
