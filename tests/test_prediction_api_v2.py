
from copy import deepcopy
import json

import pytest
from fastapi.testclient import TestClient

from src.prediction_api import app

from tests.test_inference_features_v2_manual import (
    PARTICIPANTS,
)


# ==================================================
# FIXTURES
# ==================================================

@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():

    return {

        "season": 2027,

        "round_number": 1,

        "circuit_id": "albert_park",

        "hypothetical": True,

        "full_field_confirmed": False,

        "participants": deepcopy(PARTICIPANTS),
    }


# ==================================================
# 1. HEALTH AND METADATA
# ==================================================

def test_health_v2(client):

    response = client.get("/v2/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_version"] == "2.0.0"
    assert data["feature_count"] == 13


def test_model_info_v2(client):

    response = client.get("/v2/model-info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "Logistic Regression"
    assert len(data["features"]) == 13
    assert data["prediction_strategy"] == "top_3_ranking"
    assert data["decision_threshold"] is None
    assert data["training_records"] == 3964


def test_data_info_v2(client):

    response = client.get("/v2/data-info")

    assert response.status_code == 200

    data = response.json()

    assert data["total_records"] == 3964
    assert data["total_races"] == 196
    assert data["latest_season"] == 2026


# ==================================================
# 2. REFERENCE DATA ENDPOINTS
# ==================================================

def test_drivers_v2(client):

    response = client.get("/v2/drivers")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 46
    assert len(data["drivers"]) == 46

    driver_ids = [
        driver["driver_id"]
        for driver in data["drivers"]
    ]

    assert len(driver_ids) == len(set(driver_ids))
    assert "max_verstappen" in driver_ids


def test_constructors_v2(client):

    response = client.get("/v2/constructors")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 18

    constructor_ids = [
        constructor["constructor_id"]
        for constructor in data["constructors"]
    ]

    assert len(constructor_ids) == 18
    assert len(set(constructor_ids)) == 18
    assert "red_bull" in constructor_ids


def test_circuits_v2(client):

    response = client.get("/v2/circuits")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 33

    circuit_ids = [
        circuit["circuit_id"]
        for circuit in data["circuits"]
    ]

    assert len(circuit_ids) == 33
    assert len(set(circuit_ids)) == 33
    assert "albert_park" in circuit_ids


# ==================================================
# 3. PREDICTION TESTS
# ==================================================

def test_valid_race_prediction(client, valid_payload):

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model_version"] == "2.0.0"
    assert data["total_participants"] == 6
    assert len(data["driver_rankings"]) == 6
    assert len(data["podium_candidates"]) == 3
    assert data["hypothetical"] is True


def test_expected_prediction_scores(
    client,
    valid_payload,
):

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 200

    expected = {

        "max_verstappen": 0.939874,
        "norris": 0.868637,
        "piastri": 0.827546,
        "leclerc": 0.737709,
        "russell": 0.634336,
        "test_rookie": 0.496725,
    }

    rankings = response.json()["driver_rankings"]

    for driver in rankings:

        assert driver["prediction_score"] == pytest.approx(

            expected[driver["driver_id"]],

            abs=1e-6,
            rel=0,
        )


def test_prediction_ranking_order(
    client,
    valid_payload,
):

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 200

    rankings = response.json()["driver_rankings"]

    scores = [
        driver["prediction_score"]
        for driver in rankings
    ]

    assert scores == sorted(scores, reverse=True)

    assert all(0 <= score <= 1 for score in scores)

    assert [
        driver["prediction_rank"]
        for driver in rankings
    ] == list(range(1, 7))


def test_exactly_three_podium_candidates(
    client,
    valid_payload,
):

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["podium_candidates"]) == 3

    assert data["podium_candidates"] == (
        data["driver_rankings"][:3]
    )

    assert sum(

        driver["podium_candidate"]

        for driver in data["driver_rankings"]

    ) == 3


def test_prediction_reproducibility(
    client,
    valid_payload,
):

    first = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    second = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json() == second.json()


def test_participant_order_invariance(
    client,
    valid_payload,
):

    first = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    valid_payload["participants"].reverse()

    second = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json() == second.json()


# ==================================================
# 4. INPUT VALIDATION
# ==================================================

def test_insufficient_participants(
    client,
    valid_payload,
):

    valid_payload["participants"] = (
        valid_payload["participants"][:2]
    )

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 422


def test_too_many_participants(
    client,
    valid_payload,
):

    valid_payload["participants"] = [

        {
            "driver_id": f"driver_{i}",
            "constructor_id": "red_bull",
            "grid": 0,
            "best_qualifying_time": 90.0,
        }

        for i in range(31)
    ]

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "invalid_grid",
    [-1, 31, 1.5, True],
)
def test_invalid_grid(
    client,
    valid_payload,
    invalid_grid,
):

    valid_payload["participants"][0]["grid"] = (
        invalid_grid
    )

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 422


def test_invalid_qualifying_time(
    client,
    valid_payload,
):

    valid_payload["participants"][0][
        "best_qualifying_time"
    ] = -10

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 422


def test_missing_required_field(
    client,
    valid_payload,
):

    del valid_payload["participants"][0]["driver_id"]

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 422


# ==================================================
# 5. BUSINESS RULES
# ==================================================

def test_duplicate_drivers(
    client,
    valid_payload,
):

    valid_payload["participants"][1]["driver_id"] = (
        valid_payload["participants"][0]["driver_id"]
    )

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 400
    assert "Duplicate drivers" in response.json()["detail"]


def test_duplicate_grid_positions(
    client,
    valid_payload,
):

    valid_payload["participants"][1]["grid"] = 1

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 400

    assert "Duplicate grid positions" in (
        response.json()["detail"]
    )


def test_historical_race_rejected(
    client,
    valid_payload,
):

    valid_payload["season"] = 2026

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 400

    assert "Historical race predictions" in (
        response.json()["detail"]
    )


def test_unconfirmed_race_field(
    client,
    valid_payload,
):

    valid_payload["hypothetical"] = False
    valid_payload["full_field_confirmed"] = False

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 400


def test_confirmed_race_field(
    client,
    valid_payload,
):

    valid_payload["hypothetical"] = False
    valid_payload["full_field_confirmed"] = True

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 200

    assert response.json()["full_field_confirmed"] is True


# ==================================================
# 6. EDGE CASES
# ==================================================

def test_rookie_and_missing_data(
    client,
    valid_payload,
):

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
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

    assert any(

        "no historical driver data" in warning

        for warning in data["warnings"]
    )


def test_multiple_pit_lane_starts(
    client,
    valid_payload,
):

    valid_payload["participants"][0]["grid"] = 0

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 200

    rankings = response.json()["driver_rankings"]

    assert sum(

        driver["grid"] == 0

        for driver in rankings

    ) == 2


def test_all_qualifying_times_missing(
    client,
    valid_payload,
):

    for participant in valid_payload["participants"]:

        participant["best_qualifying_time"] = None

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["podium_candidates"]) == 3

    assert all(

        driver["qualifying_rank"] is None

        for driver in data["driver_rankings"]
    )

    assert any(

        "No qualifying times are available" in warning

        for warning in data["warnings"]
    )


def test_incomplete_history_warning(
    client,
    valid_payload,
):

    valid_payload["round_number"] = 10

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 200

    assert any(

        "Historical data may be incomplete" in warning

        for warning in response.json()["warnings"]
    )


def test_json_serialization(
    client,
    valid_payload,
):

    response = client.post(
        "/v2/predict-race",
        json=valid_payload,
    )

    assert response.status_code == 200

    serialized = json.dumps(

        response.json(),

        allow_nan=False,
    )

    assert serialized

