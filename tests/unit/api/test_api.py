import io
from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import get_predictor
from src.api.main import app
from src.predict.predictor import AstroPredict


@pytest.fixture
def valid_observation_payload():
    """
    Valid single astronomical observation payload matching AstroObservationInput schema.
    """
    return {
        "u": 21.5,
        "g": 20.1,
        "r": 19.3,
        "i": 18.8,
        "z": 18.4,
        "redshift": 0.45,
        "class": "GALAXY",
    }


@pytest.fixture
def mock_predictor():
    """
    Mock AstroPredict instance for API endpoint unit tests.
    """
    predictor = MagicMock(spec=AstroPredict)
    predictor.model_name = "Classification_Astro_Model"
    predictor.model_version = "1"
    return predictor


@pytest.fixture
def client(mock_predictor):
    """
    FastAPI TestClient with dependency override for get_predictor.
    """
    app.dependency_overrides[get_predictor] = lambda: mock_predictor
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class TestHealthEndpoint:
    def test_health_check_returns_healthy(self, client):
        """
        Test that GET /health returns 200 and healthy status when predictor is loaded.
        """
        response = client.get("/health")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True
        assert body["model_name"] == "Classification_Astro_Model"
        assert body["model_version"] == "1"


class TestPredictSingleEndpoint:
    def test_predict_single_success(self, client, mock_predictor, valid_observation_payload):
        """
        Test that POST /predict/single_record returns a valid PredictionOutput on valid input.
        """
        mock_predictor.predict.return_value = pd.DataFrame(
            {
                "prediction": ["GALAXY"],
                "proba_prediction": [0.94],
            }
        )

        response = client.post("/predict/single_record", json=valid_observation_payload)

        assert response.status_code == 200
        body = response.json()
        assert body["prediction"] == "GALAXY"
        assert body["proba_prediction"] == pytest.approx(0.94)
        assert body["actual_class"] == "GALAXY"
        assert body["model_name"] == "Classification_Astro_Model"
        assert body["model_version"] == "1"
        mock_predictor.predict.assert_called_once()

    def test_predict_single_invalid_payload_returns_422(self, client):
        """
        Test that POST /predict/single_record returns 422 when required fields are missing or out of range.
        """
        response = client.post("/predict/single_record", json={"u": 9999.0})

        assert response.status_code == 422

    def test_predict_single_internal_error_returns_500(self, client, mock_predictor, valid_observation_payload):
        """
        Test that POST /predict/single_record returns 500 when predictor raises an exception.
        """
        mock_predictor.predict.side_effect = RuntimeError("Model inference failed")

        response = client.post("/predict/single_record", json=valid_observation_payload)

        assert response.status_code == 500
        assert "Internal error during prediction" in response.json()["detail"]


class TestPredictBatchEndpoint:
    def test_predict_batch_success(self, client, mock_predictor, valid_observation_payload):
        """
        Test that POST /predict/multi_record returns predictions for all items in the batch.
        """
        obs_2 = {**valid_observation_payload, "class": "STAR"}
        mock_predictor.predict.return_value = pd.DataFrame(
            {
                "prediction": ["GALAXY", "STAR"],
                "proba_prediction": [0.91, 0.88],
            }
        )

        response = client.post(
            "/predict/multi_record",
            json={"batch_list": [valid_observation_payload, obs_2]},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["total_processed"] == 2
        assert len(body["predictions"]) == 2
        assert body["predictions"][0]["prediction"] == "GALAXY"
        assert body["predictions"][1]["prediction"] == "STAR"

    def test_predict_batch_empty_list_returns_422(self, client):
        """
        Test that POST /predict/multi_record returns 422 when batch_list is empty.
        """
        response = client.post("/predict/multi_record", json={"batch_list": []})

        assert response.status_code == 422


class TestPredictCsvEndpoint:
    def test_predict_csv_success(self, client, mock_predictor):
        """
        Test that POST /predict/csv returns a downloadable CSV with predictions.
        """
        input_csv = "u,g,r,i,z,redshift\n21.5,20.1,19.3,18.8,18.4,0.45\n"
        mock_predictor.predict.return_value = pd.DataFrame(
            {
                "u": [21.5],
                "g": [20.1],
                "r": [19.3],
                "i": [18.8],
                "z": [18.4],
                "redshift": [0.45],
                "prediction": ["GALAXY"],
                "proba_prediction": [0.95],
            }
        )

        response = client.post(
            "/predict/csv",
            files={"file": ("observations.csv", io.BytesIO(input_csv.encode("utf-8")), "text/csv")},
        )

        assert response.status_code == 200
        assert "text/csv" in response.headers["content-type"]
        assert "observations_predicted.csv" in response.headers["content-disposition"]
        assert "GALAXY" in response.text

    def test_predict_csv_non_csv_file_returns_400(self, client):
        """
        Test that POST /predict/csv returns 400 when a non-CSV file is uploaded.
        """
        response = client.post(
            "/predict/csv",
            files={"file": ("observations.txt", io.BytesIO(b"hello"), "text/plain")},
        )

        assert response.status_code == 400
        assert "only files with the .csv extension" in response.json()["detail"]
