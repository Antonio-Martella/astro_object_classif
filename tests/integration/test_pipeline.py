import io
import json
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import LabelEncoder

from configs.paths import DataPathConfig
from configs.pipeline_config import (
    CleanPreprocessingConfig,
    PreprocessingConfig,
    RetrainingPolicyConfig,
    SplitHoldoutConfig,
    SplitTrainingConfig,
)
from src.api.dependencies import get_predictor
from src.api.main import app
from src.data.data_loader import load_and_split_data
from src.data.holdout_split_data import SplitProductionSimulation
from src.data.preprocessing import ProcessedDataSaver, build_stateless_cleaning_pipeline
from src.monitoring.retraining_policy import AstroRetrainingPolicy
from src.predict.predictor import AstroPredict
from src.training.train import fit_and_evaluate_model


@pytest.fixture
def synthetic_sdss_dataset():
    """
    Create a realistic synthetic SDSS astronomical dataset with multiple field_IDs,
    MJD timestamps, photometric bands (u, g, r, i, z), redshift, and balanced classes.
    """
    rng = np.random.default_rng(42)
    n_rows = 60
    classes = ["GALAXY", "STAR", "QSO"]
    y_labels = [classes[i % 3] for i in range(n_rows)]

    df = pd.DataFrame(
        {
            "obj_ID": np.arange(1000, 1000 + n_rows, dtype=float),
            "alpha": rng.uniform(0, 360, size=n_rows),
            "delta": rng.uniform(-90, 90, size=n_rows),
            "u": rng.uniform(16.0, 24.0, size=n_rows),
            "g": rng.uniform(15.5, 23.5, size=n_rows),
            "r": rng.uniform(15.0, 23.0, size=n_rows),
            "i": rng.uniform(14.8, 22.5, size=n_rows),
            "z": rng.uniform(14.5, 22.0, size=n_rows),
            "run_ID": rng.integers(100, 500, size=n_rows),
            "rerun_ID": np.full(n_rows, 301),
            "cam_col": rng.integers(1, 7, size=n_rows),
            "field_ID": np.repeat(np.arange(1, 13), 5),
            "spec_obj_ID": np.arange(5000, 5000 + n_rows, dtype=float),
            "class": y_labels,
            "redshift": np.where(
                np.array(y_labels) == "STAR",
                rng.uniform(-0.001, 0.002, size=n_rows),
                np.where(
                    np.array(y_labels) == "GALAXY",
                    rng.uniform(0.05, 0.6, size=n_rows),
                    rng.uniform(0.8, 3.0, size=n_rows),
                ),
            ),
            "plate": rng.integers(1000, 9000, size=n_rows),
            "MJD": np.linspace(55000, 59000, n_rows).astype(int),
            "fiber_ID": rng.integers(1, 1000, size=n_rows),
        }
    )
    # Inject one instrumental anomaly (-9999) in training portion to verify cleaning
    df.loc[0, "u"] = -9999.0
    return df


@pytest.fixture
def integration_configs(tmp_path):
    """
    Provide isolated DataPathConfig and pipeline configs inside tmp_path.
    """
    data_dir = tmp_path / "data"
    raw_path = data_dir / "raw" / "Star_Classification.csv"
    raw_meta = data_dir / "raw" / "Star_Classification_metadata.json"
    train_path = data_dir / "interim" / "training_dataset.csv"
    interim_meta = data_dir / "interim" / "interim_dataset_metadata.json"
    prod_path = data_dir / "production" / "holdout_dataset.csv"
    prod_meta = data_dir / "production" / "holdout_dataset_metadata.json"
    daily_dir = data_dir / "production" / "daily_batches"
    daily_meta = daily_dir / "daily_batches_metadata.json"
    processed_path = data_dir / "processed" / "processed_data.csv"
    processed_meta = data_dir / "processed" / "processed_data_metadata.json"
    cleaner_path = tmp_path / "models" / "cleaner_pipeline.pkl"

    path_config = DataPathConfig(
        raw_data_dir=raw_path.parent,
        raw_data_path=raw_path,
        raw_data_metadata=raw_meta,
        interim_dir=train_path.parent,
        split_training_path=train_path,
        split_interim_metadata_path=interim_meta,
        production_dir=prod_path.parent,
        split_production_path=prod_path,
        split_production_metadata_path=prod_meta,
        split_daily_batches_path=daily_dir,
        split_daily_batches_metadata_path=daily_meta,
        processed_dir=processed_path.parent,
        processed_data=processed_path,
        processed_data_metadata=processed_meta,
        cleaner_pipeline=cleaner_path,
        mlflow_db_path=tmp_path / "mlflow.db",
    )

    split_holdout_cfg = SplitHoldoutConfig(daily_split_batch_size=6, holdout_split=0.2, ref_col="MJD")
    clean_cfg = CleanPreprocessingConfig(
        anomaly_values=[-9999],
        new_features=[["u", "g"], ["g", "r"], ["r", "i"], ["i", "z"]],
        columns_to_hold=["u-g", "g-r", "r", "r-i", "i-z", "redshift"],
    )
    preprocess_cfg = PreprocessingConfig(
        columns_to_scale=["r", "redshift", "u-g", "g-r", "r-i", "i-z"],
    )
    split_train_cfg = SplitTrainingConfig(
        col_group="field_ID",
        train_split=0.75,
        target_column="class",
        random_seed=42,
    )

    return path_config, split_holdout_cfg, clean_cfg, preprocess_cfg, split_train_cfg


class TestDataAndTrainingPipelineIntegration:
    def test_end_to_end_split_clean_load_and_train(
        self, tmp_path, monkeypatch, synthetic_sdss_dataset, integration_configs
    ):
        """
        Integration test verifying the full data-to-training pipeline:
        1. Time-based holdout split + daily batch generation (SplitProductionSimulation)
        2. Stateless cleaning and astrophysical feature engineering (build_stateless_cleaning_pipeline)
        3. Spatial group-aware train/test splitting (load_and_split_data)
        4. Model pipeline fitting and evaluation (fit_and_evaluate_model)
        """
        monkeypatch.setattr("src.data.preprocessing.PROJECT_ROOT", tmp_path)
        path_config, split_holdout_cfg, clean_cfg, preprocess_cfg, split_train_cfg = integration_configs

        # 1. Save raw dataset & run SplitProductionSimulation
        path_config.raw_data_path.parent.mkdir(parents=True, exist_ok=True)
        synthetic_sdss_dataset.to_csv(path_config.raw_data_path, index=False)

        sim = SplitProductionSimulation(data_path_config=path_config, split_config=split_holdout_cfg)
        df_train_raw = sim.execute()

        assert path_config.split_training_path.exists()
        assert path_config.split_production_path.exists()
        assert len(list(path_config.split_daily_batches_path.glob("day_*.csv"))) == 2

        # 2. Run stateless cleaning pipeline & save processed dataset
        cleaning_pipeline = build_stateless_cleaning_pipeline(clean_cfg, verbose=False)
        X_cleaned = cleaning_pipeline.fit_transform(df_train_raw.drop(columns=["class", "field_ID"]))
        df_processed = X_cleaned.copy()
        df_processed["class"] = df_train_raw.loc[X_cleaned.index, "class"]
        df_processed["field_ID"] = df_train_raw.loc[X_cleaned.index, "field_ID"]

        # Row 0 had u=-9999 -> AnomalyHandler converts sentinel to NaN (and u-g becomes NaN)
        assert pd.isna(df_processed.loc[0, "u-g"])
        assert all(col in df_processed.columns for col in clean_cfg.columns_to_hold)

        saver = ProcessedDataSaver(path_config)
        saver.save(df_processed.dropna())
        assert path_config.processed_data.exists()

        # 3. Load and split spatially by field_ID
        X_train, X_test, y_train, y_test, groups_train, groups_test = load_and_split_data(
            data_path=path_config,
            split_config=split_train_cfg,
        )
        assert set(groups_train).isdisjoint(set(groups_test))
        assert len(X_train) > 0 and len(X_test) > 0

        # 4. Fit & evaluate real model pipeline
        le = LabelEncoder()
        y_train_enc = pd.Series(le.fit_transform(y_train), index=y_train.index, name="class")
        y_test_enc = pd.Series(le.transform(y_test), index=y_test.index, name="class")

        pipeline, metrics = fit_and_evaluate_model(
            model_name="logreg",
            X_train=X_train,
            X_test=X_test,
            y_train_encoded=y_train_enc,
            y_test_encoded=y_test_enc,
            preprocess_config=preprocess_cfg,
            custom_params={"max_iter": 200},
            resampling_strategy=None,
            scaler_strategy="standard",
            label_encoder=le,
        )

        assert "accuracy" in metrics
        assert "f1_macro" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0
        preds = pipeline.predict(X_test)
        assert len(preds) == len(X_test)


class TestMonitoringPolicyIntegration:
    def test_multi_day_consecutive_critical_and_cooldown_sequence(self):
        """
        Integration test verifying multi-day state accumulation in AstroRetrainingPolicy:
        Day 1: CRITICAL (1/2 consecutive) -> no retraining
        Day 2: CRITICAL (2/2 consecutive) -> retraining triggered!
        Day 3: CRITICAL during cooldown -> held by cooldown!
        """
        policy = AstroRetrainingPolicy(
            retraining_policy_config=RetrainingPolicyConfig(
                metric_to_monitor="f1_macro",
                consecutive_critical_threshold=2,
                catastrophic_drop_threshold=0.30,
                max_drift_ratio=0.5,
                cooldown_batches=2,
            )
        )
        healthy_drift = {
            "features_drift": {
                "drift_ratio": 0.0,
                "drifted_features_count": 0,
                "total_features_count": 6,
                "drifted_features": [],
            },
            "prediction_drift": {"prediction_drift_detected": False},
            "true_target_drift": {"target_drift_detected": False},
        }
        critical_perf = {
            "alarm": {"severity": "CRITICAL"},
            "delta_vs_baseline": {"f1_macro": {"relative_drop_pct": 0.10}},
        }

        past_report: dict = {}

        # Day 1
        policy.evaluate("day_1.csv", {"day_1.csv": healthy_drift}, {"day_1.csv": critical_perf}, past_report)
        assert past_report["day_1.csv"]["performance"]["consecutive_critical_count"] == 1
        assert past_report["day_1.csv"]["decision"]["retraining"] is False

        # Day 2 -> hits threshold 2 -> triggers retraining
        policy.evaluate("day_2.csv", {"day_2.csv": healthy_drift}, {"day_2.csv": critical_perf}, past_report)
        assert past_report["day_2.csv"]["performance"]["consecutive_critical_count"] == 2
        assert past_report["day_2.csv"]["decision"]["retraining"] is True
        assert past_report["day_2.csv"]["decision"]["action"] == "RETRAINING"

        # Day 3 -> inside cooldown window -> held
        policy.evaluate("day_3.csv", {"day_3.csv": healthy_drift}, {"day_3.csv": critical_perf}, past_report)
        assert past_report["day_3.csv"]["cooldown"]["in_cooldown"] is True
        assert past_report["day_3.csv"]["decision"]["retraining"] is False
        assert past_report["day_3.csv"]["decision"]["action"] == "COOLDOWN_HOLD"


class TestApiEndToEndIntegration:
    def test_api_predict_with_real_fitted_pipeline(self, tmp_path, synthetic_sdss_dataset, integration_configs):
        """
        Integration test wiring a real fitted cleaning + ML pipeline inside AstroPredict
        and serving predictions through FastAPI TestClient endpoints (/health, /predict/single_record, /predict/csv).
        """
        path_config, _, clean_cfg, preprocess_cfg, _ = integration_configs

        # Prepare metadata files required by AstroPredict.__init__
        path_config.raw_data_metadata.parent.mkdir(parents=True, exist_ok=True)
        path_config.raw_data_metadata.write_text(
            json.dumps({"columns": synthetic_sdss_dataset.columns.tolist()}), encoding="utf-8"
        )
        path_config.processed_data_metadata.parent.mkdir(parents=True, exist_ok=True)
        path_config.processed_data_metadata.write_text(
            json.dumps({"columns": clean_cfg.columns_to_hold}), encoding="utf-8"
        )

        # Fit real cleaning + ML pipeline on synthetic data
        clean_df = synthetic_sdss_dataset.iloc[1:].copy()  # exclude -9999 row
        cleaning_pipe = build_stateless_cleaning_pipeline(clean_cfg, verbose=False)
        X_feat = cleaning_pipe.fit_transform(clean_df.drop(columns=["class", "field_ID"]))
        le = LabelEncoder()
        y_enc = pd.Series(le.fit_transform(clean_df["class"]), index=X_feat.index)

        ml_pipeline, _ = fit_and_evaluate_model(
            model_name="logreg",
            X_train=X_feat,
            X_test=X_feat,
            y_train_encoded=y_enc,
            y_test_encoded=y_enc,
            preprocess_config=preprocess_cfg,
            custom_params={"max_iter": 200},
            resampling_strategy=None,
            scaler_strategy="standard",
            label_encoder=le,
        )

        encoder_file = tmp_path / "label_encoder.json"
        encoder_file.write_text(json.dumps({"classes": le.classes_.tolist()}), encoding="utf-8")
        mock_version = MagicMock()
        mock_version.run_id = "integration_run"

        with (
            patch("mlflow.set_tracking_uri"),
            patch("src.predict.predictor.MlflowClient") as mock_client_cls,
            patch("mlflow.sklearn.load_model", return_value=ml_pipeline),
            patch("mlflow.artifacts.download_artifacts", return_value=str(encoder_file)),
            patch("src.predict.predictor.load_cleaning_preprocessing_config", return_value=clean_cfg),
        ):
            mock_client_cls.return_value.get_latest_versions.return_value = [mock_version]
            predictor = AstroPredict(model_name="Classification_Astro_Model", model_version="1", data_path=path_config)

        app.dependency_overrides[get_predictor] = lambda: predictor
        try:
            with TestClient(app) as client:
                health = client.get("/health")
                assert health.status_code == 200
                assert health.json()["status"] == "healthy"

                single_resp = client.post(
                    "/predict/single_record",
                    json={"u": 21.5, "g": 20.1, "r": 19.3, "i": 18.8, "z": 18.4, "redshift": 0.45},
                )
                assert single_resp.status_code == 200
                assert single_resp.json()["prediction"] in {"GALAXY", "QSO", "STAR"}
                assert 0.0 <= single_resp.json()["proba_prediction"] <= 1.0

                csv_bytes = b"u,g,r,i,z,redshift\n21.5,20.1,19.3,18.8,18.4,0.45\n18.0,17.5,17.0,16.8,16.7,0.0001\n"
                csv_resp = client.post(
                    "/predict/csv",
                    files={"file": ("batch.csv", io.BytesIO(csv_bytes), "text/csv")},
                )
                assert csv_resp.status_code == 200
                pred_df = pd.read_csv(io.StringIO(csv_resp.text))
                assert len(pred_df) == 2
                assert set(pred_df["prediction"]).issubset({"GALAXY", "QSO", "STAR"})
        finally:
            app.dependency_overrides.clear()
