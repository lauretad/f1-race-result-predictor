"""API contract tests using deterministic synthetic historical data."""

import json

import pytest
from fastapi.testclient import TestClient
from scripts.generate_ci_dataset import save_dataset
from src import driver_stats, prediction_api_v2
from src.historical_stats_v2 import HistoricalStatsEngine
from src.inference_features_v2 import InferenceFeatureEngine
from src.prediction_api import app
from src.race_prediction_v2 import RacePredictionEngineV2

# ==================================================
# FIXTURES
# ==================================================


@pytest.fixture(scope="module")
def synthetic_data_path(tmp_path_factory):
    output = tmp_path_factory.mktemp("ci_data") / "synthetic_f1.csv"

    save_dataset(output)

    return output


@pytest.fixture(scope="module")
def synthetic_engine(synthetic_data_path):
    historical_engine = HistoricalStatsEngine(
        data_path=synthetic_data_path,
    )

    feature_engine = InferenceFeatureEngine(
        historical_engine=historical_engine,
    )

    return RacePredictionEngineV2(
        feature_engine=feature_engine,
    )


@pytest.fixture
def client(monkeypatch, synthetic_data_path, synthetic_engine):
    monkeypatch.setattr(
        driver_stats,
        "DATA_PATH",
        synthetic_data_path,
    )

    monkeypatch.setattr(
        prediction_api_v2,
        "get_prediction_engine",
        lambda: synthetic_engine,
    )

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def v1_payload():
    return {
        "participants": [
            {
                "driver_name": "Max Verstappen",
                "grid": 1,
                "best_qualifying_time": 89.2,
            },
            {
                "driver_name": "Lando Norris",
                "grid": 2,
                "best_qualifying_time": 89.4,
            },
            {
                "driver_name": "Charles Leclerc",
                "grid": 3,
                "best_qualifying_time": 89.6,
            },
            {
                "driver_name": "Oscar Piastri",
                "grid": 4,
                "best_qualifying_time": 89.8,
            },
        ]
    }


@pytest.fixture
def v2_payload():
    return {
        "season": 2027,
        "round_number": 1,
        "circuit_id": "albert_park",
        "hypothetical": True,
        "full_field_confirmed": False,
        "participants": [
            {
                "driver_id": "max_verstappen",
                "driver_name": "Max Verstappen",
                "constructor_id": "red_bull",
                "grid": 1,
                "best_qualifying_time": 89.2,
            },
            {
                "driver_id": "norris",
                "driver_name": "Lando Norris",
                "constructor_id": "mclaren",
                "grid": 2,
                "best_qualifying_time": 89.4,
            },
            {
                "driver_id": "leclerc",
                "driver_name": "Charles Leclerc",
                "constructor_id": "ferrari",
                "grid": 3,
                "best_qualifying_time": 89.6,
            },
            {
                "driver_id": "test_rookie",
                "driver_name": "Test Rookie",
                "constructor_id": "test_constructor",
                "grid": 0,
                "best_qualifying_time": None,
            },
        ],
    }


# ==================================================
# 1. API V1 CONTRACT TESTS
# ==================================================


def test_v1_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == ("F1 Race Result Predictor API")


def test_v1_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_v1_synthetic_drivers(client):
    response = client.get("/drivers")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 6
    assert len(data["drivers"]) == 6
    assert "Max Verstappen" in data["drivers"]


def test_v1_synthetic_driver_stats(client):
    response = client.get("/drivers/Max%20Verstappen/stats")

    assert response.status_code == 200

    stats = response.json()["statistics"]

    assert stats["driver_avg_finish"] == pytest.approx(3.9)
    assert stats["driver_last_3_avg"] == pytest.approx(4.0)
    assert stats["driver_previous_points"] >= 0


def test_v1_unknown_driver(client):
    response = client.get("/drivers/Unknown%20Driver/stats")

    assert response.status_code == 404


def test_v1_single_prediction(client):
    payload = {
        "grid": 1,
        "best_qualifying_time": 89.2,
        "driver_avg_finish": 3.9,
        "driver_last_3_avg": 4.0,
        "driver_last_3_points_avg": 12.0,
        "driver_previous_points": 100.0,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]
    assert 0 <= data["top_3_probability"] <= 1
    assert data["model"] == "Random Forest"


def test_v1_race_prediction(client, v1_payload):
    response = client.post(
        "/predict-race",
        json=v1_payload,
    )

    assert response.status_code == 200

    data = response.json()
    rankings = data["driver_rankings"]

    assert data["total_participants"] == 4
    assert len(rankings) == 4
    assert len(data["podium_candidates"]) == 3

    scores = [driver["top_3_probability"] for driver in rankings]

    assert all(0 <= score <= 1 for score in scores)
    assert scores == sorted(scores, reverse=True)

    assert data["podium_candidates"] == rankings[:3]


def test_v1_duplicate_drivers(client, v1_payload):
    v1_payload["participants"][1]["driver_name"] = "Max Verstappen"

    response = client.post(
        "/predict-race",
        json=v1_payload,
    )

    assert response.status_code == 400


def test_v1_invalid_grid(client, v1_payload):
    v1_payload["participants"][0]["grid"] = 0

    response = client.post(
        "/predict-race",
        json=v1_payload,
    )

    assert response.status_code == 422


# ==================================================
# 2. API V2 CONTRACT TESTS
# ==================================================


def test_v2_health(client):
    response = client.get("/v2/health")

    assert response.status_code == 200

    data = response.json()

    assert data["model_loaded"] is True
    assert data["model_version"] == "2.0.0"
    assert data["feature_count"] == 13


def test_v2_model_info(client):
    response = client.get("/v2/model-info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "Logistic Regression"
    assert data["prediction_strategy"] == "top_3_ranking"
    assert len(data["features"]) == 13


def test_v2_synthetic_metadata(client):
    response = client.get("/v2/data-info")

    assert response.status_code == 200

    data = response.json()

    assert data["total_records"] == 60
    assert data["total_races"] == 10
    assert data["latest_season"] == 2026
    assert data["latest_round"] == 5


@pytest.mark.parametrize(
    "endpoint,key,expected_total",
    [
        ("/v2/drivers", "drivers", 6),
        ("/v2/constructors", "constructors", 4),
        ("/v2/circuits", "circuits", 5),
    ],
)
def test_v2_reference_data(
    client,
    endpoint,
    key,
    expected_total,
):
    response = client.get(endpoint)

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == expected_total
    assert len(data[key]) == expected_total


def test_v2_race_prediction(client, v2_payload):
    response = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert response.status_code == 200

    data = response.json()
    rankings = data["driver_rankings"]

    assert data["total_participants"] == 4
    assert len(rankings) == 4
    assert len(data["podium_candidates"]) == 3

    scores = [driver["prediction_score"] for driver in rankings]

    assert all(0 <= score <= 1 for score in scores)
    assert scores == sorted(scores, reverse=True)

    assert [driver["prediction_rank"] for driver in rankings] == [1, 2, 3, 4]

    assert data["podium_candidates"] == rankings[:3]


def test_v2_reproducibility(client, v2_payload):
    first = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    second = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()


def test_v2_participant_order_invariance(client, v2_payload):
    first = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    v2_payload["participants"].reverse()

    second = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()


def test_v2_rookie_prediction(client, v2_payload):
    response = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert response.status_code == 200

    data = response.json()

    rookie = next(
        driver
        for driver in data["driver_rankings"]
        if driver["driver_id"] == "test_rookie"
    )

    assert rookie["best_qualifying_time"] is None
    assert rookie["qualifying_rank"] is None
    assert 0 <= rookie["prediction_score"] <= 1

    assert any("no historical driver data" in warning for warning in data["warnings"])


def test_v2_all_qualifying_missing(client, v2_payload):
    for participant in v2_payload["participants"]:
        participant["best_qualifying_time"] = None

    response = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["podium_candidates"]) == 3

    assert all(driver["qualifying_rank"] is None for driver in data["driver_rankings"])


def test_v2_multiple_pit_lane_starts(client, v2_payload):
    v2_payload["participants"][0]["grid"] = 0

    response = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert response.status_code == 200

    rankings = response.json()["driver_rankings"]

    assert sum(driver["grid"] == 0 for driver in rankings) == 2


def test_v2_duplicate_drivers(client, v2_payload):
    v2_payload["participants"][1]["driver_id"] = "max_verstappen"

    response = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert response.status_code == 400


def test_v2_duplicate_positive_grid(client, v2_payload):
    v2_payload["participants"][1]["grid"] = 1

    response = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert response.status_code == 400


@pytest.mark.parametrize("invalid_grid", [-1, 31, 1.5, True])
def test_v2_invalid_grid(client, v2_payload, invalid_grid):
    v2_payload["participants"][0]["grid"] = invalid_grid

    response = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert response.status_code == 422


def test_v2_historical_race_rejected(client, v2_payload):
    v2_payload["season"] = 2026

    response = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert response.status_code == 400


def test_v2_unconfirmed_field(client, v2_payload):
    v2_payload["hypothetical"] = False
    v2_payload["full_field_confirmed"] = False

    response = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert response.status_code == 400


def test_v2_json_serialization(client, v2_payload):
    response = client.post(
        "/v2/predict-race",
        json=v2_payload,
    )

    assert response.status_code == 200

    assert json.dumps(
        response.json(),
        allow_nan=False,
    )
