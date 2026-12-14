import json
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from configs.paths import DataPathConfig
from src.predict.predictor import AstroPredict


@pytest.fixture
def predictor_with_mocks(tmp_path):
    """
    Create an AstroPredict instance with mocked MLflow artifacts and metadata files in tmp_path.
    """
    encoder_path = tmp_path / "label_encoder.json"
    encoder_path.write_text(json.dumps({"classes": ["GALAXY", "QSO", "STAR"]}), encoding="utf-8")

    processed_meta = tmp_path / "processed_metadata.json"
    processed_meta.write_text(json.dumps({"columns": ["u", "g", "r", "i", "z", "redshift"]}), encoding="utf-8")

    raw_meta = tmp_path / "raw_metadata.json"
    raw_meta.write_text(
        json.dumps({"columns": ["u", "g", "r", "i", "z", "redshift", "class", "field_ID"]}),
        encoding="utf-8",
    )

    data_path = MagicMock(spec=DataPathConfig)
    data_path.mlflow_db_path = tmp_path / "mlflow.db"
    data_path.processed_data_metadata = processed_meta
    data_path.raw_data_metadata = raw_meta

    mock_pipeline = MagicMock()
    mock_pipeline.predict.return_value = np.array([0, 2])
    mock_pipeline.predict_proba.return_value = np.array([[0.9, 0.05, 0.05], [0.1, 0.1, 0.8]])

    mock_cleaning = MagicMock()
    mock_cleaning.transform.side_effect = lambda df: df

    mock_version = MagicMock()
    mock_version.run_id = "run_123"

    with (
        patch("src.predict.predictor.mlflow.set_tracking_uri"),
        patch("src.predict.predictor.MlflowClient") as mock_client_cls,
        patch("src.predict.predictor.mlflow.sklearn.load_model", return_value=mock_pipeline),
        patch("src.predict.predictor.mlflow.artifacts.download_artifacts", return_value=str(encoder_path)),
        patch("src.predict.predictor.build_stateless_cleaning_pipeline", return_value=mock_cleaning),
    ):
        mock_client = mock_client_cls.return_value
        mock_client.get_latest_versions.return_value = [mock_version]

        predictor = AstroPredict(model_name="Test_Model", model_version="1", data_path=data_path)
        return predictor


class TestAstroPredictInit:
    @pytest.mark.parametrize(
        "param_name, bad_value",
        [
            ("model_name", 123),
            ("model_version", 1),
            ("data_path", "invalid_path"),
            ("verbose", "yes"),
        ],
    )
    def test_init_invalid_types_raises_typeerror(self, param_name, bad_value):
        """
        Test that AstroPredict.__init__ raises TypeError when passed invalid parameter types.
        """
        kwargs = {
            "model_name": "Classification_Astro_Model",
            "model_version": "latest",
            "data_path": None,
            "verbose": False,
        }
        kwargs[param_name] = bad_value

        with pytest.raises(TypeError):
            AstroPredict(**kwargs)


class TestAstroPredictMethods:
    def test_validate_and_sanitize_drops_target_and_group(self, predictor_with_mocks):
        """
        Test that _validate_and_sanitize drops 'class' and 'field_ID' columns from input DataFrame.
        """
        df = pd.DataFrame(
            {
                "u": [20.0],
                "g": [19.0],
                "r": [18.5],
                "i": [18.0],
                "z": [17.8],
                "redshift": [0.2],
                "class": ["GALAXY"],
                "field_ID": [101],
            }
        )

        sanitized = predictor_with_mocks._validate_and_sanitize(df)

        assert "class" not in sanitized.columns
        assert "field_ID" not in sanitized.columns
        assert list(sanitized.columns) == ["u", "g", "r", "i", "z", "redshift"]

    def test_validate_and_sanitize_unknown_column_raises_valueerror(self, predictor_with_mocks):
        """
        Test that _validate_and_sanitize raises ValueError when unexpected columns are present.
        """
        df = pd.DataFrame({"unknown_col": [1.0]})

        with pytest.raises(ValueError, match="do not match those of the original dataset"):
            predictor_with_mocks._validate_and_sanitize(df)

    def test_predict_invalid_type_raises_typeerror(self, predictor_with_mocks):
        """
        Test that predict() raises TypeError when X is not a pandas DataFrame.
        """
        with pytest.raises(TypeError):
            predictor_with_mocks.predict([[1, 2, 3]])

    def test_predict_returns_decoded_predictions_and_probabilities(self, predictor_with_mocks):
        """
        Test that predict() returns the input DataFrame enriched with decoded predictions and probabilities.
        """
        df = pd.DataFrame(
            {
                "u": [20.0, 21.0],
                "g": [19.0, 20.0],
                "r": [18.5, 19.5],
                "i": [18.0, 19.0],
                "z": [17.8, 18.8],
                "redshift": [0.2, 0.01],
            }
        )

        result = predictor_with_mocks.predict(df)

        assert list(result["prediction"]) == ["GALAXY", "STAR"]
        assert result["proba_prediction"].tolist() == pytest.approx([0.9, 0.8])
        assert "prediction_timestamp" in result.columns

    def test_metrics_best_model_raises_when_no_versions(self, predictor_with_mocks):
        """
        Test that metrics_best_model() raises ValueError when no registered model versions exist.
        """
        predictor_with_mocks.client.get_latest_versions.return_value = []

        with pytest.raises(ValueError, match="No versions found"):
            predictor_with_mocks.metrics_best_model()
