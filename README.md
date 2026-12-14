# Astronomical Object Classification (MLOps Pipeline)

End-to-end MLOps system for the photometric classification of celestial objects (**GALAXY**, **STAR**, **QSO**) from Sloan Digital Sky Survey (SDSS) observations.

The project implements a modular, production-oriented pipeline covering automated data ingestion, temporal holdout simulation, astrophysical feature engineering, spatial group-aware cross-validation, Optuna hyperparameter optimization, MLflow experiment tracking and model registry, drift & performance monitoring with automated retraining triggers, and a FastAPI inference service.

---

## Architecture Overview

```
Raw SDSS Data (Kaggle)
   │
   ▼
[1. make-datasets]
   ├─ KaggleDownloader (schema & length validation)
   ├─ TimeBasedSplitter (MJD temporal split -> training + holdout + daily batches)
   └─ Stateless Cleaning & Astrophysical Feature Engineering (u-g, g-r, r-i, i-z)
   │
   ▼
[2. optimization / training]
   ├─ Spatial Group Split (GroupShuffleSplit / StratifiedGroupKFold on field_ID)
   ├─ Stateful Preprocessing & Resampling (Standard/Robust/MinMax + SMOTE/Undersampling)
   ├─ Optuna Multi-Model Search (LogReg, RF, ExtraTrees, XGBoost, LightGBM, CatBoost, SVC, SGD, Dense NN)
   └─ MLflow Tracking & Model Registry (metrics, confusion matrix, feature importance, label encoder)
   │
   ▼
[3. monitoring]
   ├─ AstroDriftDetector (KS-test feature drift, prediction drift, target drift)
   ├─ Performance Tracker (delta vs. baseline & severity alarms)
   └─ AstroRetrainingPolicy (consecutive critical threshold, catastrophic drop, cooldown)
   │
   ▼
[4. api / prediction]
   ├─ FastAPI REST Service (/health, /predict/single_record, /predict/multi_record, /predict/csv)
   └─ Batch & Streaming CLI Inference
```

---

## Project Structure

```text
├── configs/
│   ├── data.yaml                  # Ingestion, split, and target encoding parameters
│   ├── monitoring.yaml            # Drift detection, performance tracking, retraining policy
│   ├── optuna.yaml                # Optuna study configuration
│   ├── preprocessing.yaml         # Anomaly values, color indices, scaling columns
│   ├── random_seed.yaml           # Reproducibility seeds
│   ├── schemas_api.yaml           # FastAPI server & payload validation bounds
│   ├── paths.py                   # Centralized DataPathConfig
│   ├── pipeline_config.py         # Typed dataclasses for pipeline configurations
│   ├── pipeline_loader.py         # YAML configuration loaders
│   └── search_space_models/       # Per-model Optuna hyperparameter search spaces
├── src/
│   ├── api/                       # FastAPI app, schemas, and dependency injection
│   ├── data/                      # Ingestion, holdout split, cleaning, loader, resampling, retraining collector
│   ├── features/                  # Feature engineering transformers
│   ├── models/                    # Sklearn, GBDT, and Keras/SciKeras model wrappers & factory
│   ├── monitoring/                # Drift detector, performance tracker, retraining policy, pipeline
│   ├── optimization/              # Optuna search orchestration and MLflow logging
│   ├── predict/                   # AstroPredict wrapper, batch and streaming prediction
│   ├── training/                  # Cross-validation, training pipeline, target encoding
│   └── utils/                     # Logging, metrics, figures, CSV validation, type checking
├── tests/
│   ├── unit/                      # Unit tests organized by module
│   └── integration/               # End-to-end pipeline, monitoring, and API integration tests
├── main.py                        # Unified CLI orchestrator
├── Dockerfile                     # Production container image
├── docker-compose.yml             # API + MLflow UI multi-container setup
├── pyproject.toml                 # Ruff, Mypy, and Pytest configuration
└── requirements.txt               # Python dependencies
```

---

## Quick Start

### 1. Local Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. CLI Pipeline Execution (`main.py`)

All pipeline stages are orchestrated through `main.py --mode <stage>`:

| Mode | Command | Description |
| :--- | :--- | :--- |
| `make-datasets` | `python main.py --mode make-datasets` | Downloads raw data, performs temporal holdout split (`MJD`), generates daily batches, and builds the cleaned processed dataset. |
| `optimization` | `python main.py --mode optimization` | Runs Optuna hyperparameter optimization across configured models and logs the best model to MLflow. |
| `training` | `python main.py --mode training` | Interactive CLI to train a specific model with default or custom hyperparameters. |
| `monitoring` | `python main.py --mode monitoring` | Evaluates feature/prediction/target drift and performance on daily batches (`--batch day_1.csv` optional) and triggers retraining consolidation if needed. |
| `prediction` | `python main.py --mode prediction --dataset_path path/to/file.csv` | Runs batch inference using the registered MLflow model (`--model_name` optional). |
| `single-prediction` | `python main.py --mode single-prediction` | Interactive CLI inference for a single observation. |
| `api` | `python main.py --mode api` | Starts the FastAPI inference server on `0.0.0.0:8080`. |

---

## FastAPI Inference Service

When running in `api` mode, interactive OpenAPI documentation is available at `http://localhost:8080/docs`.

### Endpoints

- **`GET /health`** — Returns service health and loaded MLflow model metadata (`model_name`, `model_version`).
- **`POST /predict/single_record`** — Classifies a single photometric observation (`u`, `g`, `r`, `i`, `z`, `redshift`, plus optional SDSS metadata).
- **`POST /predict/multi_record`** — Vectorized batch classification (`batch_list` of 1 to 1000 observations).
- **`POST /predict/csv`** — Accepts a `.csv` file upload and streams back `<filename>_predicted.csv` enriched with `prediction`, `proba_prediction`, and `prediction_timestamp`.

Example single-record request:

```bash
curl -X POST "http://localhost:8080/predict/single_record" \
  -H "Content-Type: application/json" \
  -d '{
    "u": 22.67751,
    "g": 24.06153,
    "r": 22.13861,
    "i": 20.92139,
    "z": 20.1441,
    "redshift": 0.5875528
  }'
```

---

## Docker Usage

Build and start the API server and MLflow Tracking UI using Docker Compose:

```bash
docker compose up --build
```

- **FastAPI Inference API:** `http://localhost:8080` (`/docs` for Swagger UI, `/health` for healthcheck)
- **MLflow Tracking UI:** `http://localhost:5001`

To run a specific pipeline stage inside the container:

```bash
docker compose run --rm api python main.py --mode monitoring
```

---

## Testing & Code Quality

### Run Tests

```bash
# Full unit & integration test suite
pytest tests/ -v

# Unit tests only
pytest tests/unit/ -v

# Integration tests only
pytest tests/integration/ -v
```

### Linting & Formatting

```bash
ruff check src/ tests/ configs/
ruff format --check src/ tests/ configs/
mypy src/
```
