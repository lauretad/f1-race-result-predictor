
from fastapi.testclient import TestClient

from src.prediction_api import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "F1 Race Result Predictor API"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model_exists"] is True
    assert data["config_exists"] is True
    assert data["model_loaded"] is True


def test_valid_prediction():
    payload = {
        "grid": 1,
        "best_qualifying_time": 90.5,
        "driver_avg_finish": 3.5,
        "driver_last_3_avg": 2.3,
        "driver_last_3_points_avg": 20.0,
        "driver_previous_points": 250.0
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]
    assert data["result"] in ["Top 3", "Not Top 3"]
    assert 0 <= data["top_3_probability"] <= 1
    assert data["decision_threshold"] == 0.5
    assert data["model"] == "Random Forest"


def test_invalid_grid():
    payload = {
        "grid": 0,
        "best_qualifying_time": 90.5,
        "driver_avg_finish": 3.5,
        "driver_last_3_avg": 2.3,
        "driver_last_3_points_avg": 20.0,
        "driver_previous_points": 250.0
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_input():
    payload = {
        "grid": 1,
        "best_qualifying_time": 90.5,
        "driver_avg_finish": 3.5
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_drivers_endpoint():
    response = client.get("/drivers")

    assert response.status_code == 200

    data = response.json()

    assert isinstance(data["drivers"], list)
    assert data["total"] > 0
    assert data["total"] == len(data["drivers"])
    assert len(data["drivers"]) == len(set(data["drivers"]))
    assert "Max Verstappen" in data["drivers"]


def test_driver_statistics():
    response = client.get("/drivers/Max%20Verstappen/stats")

    assert response.status_code == 200

    data = response.json()

    assert data["driver"] == "Max Verstappen"

    stats = data["statistics"]

    assert "driver_avg_finish" in stats
    assert "driver_last_3_avg" in stats
    assert "driver_last_3_points_avg" in stats
    assert "driver_previous_points" in stats

    assert stats["driver_avg_finish"] >= 1
    assert stats["driver_last_3_avg"] >= 1
    assert stats["driver_last_3_points_avg"] >= 0
    assert stats["driver_previous_points"] >= 0


def test_unknown_driver():
    response = client.get("/drivers/Unknown%20Driver/stats")

    assert response.status_code == 404


def test_driver_name_with_special_characters():
    response = client.get("/drivers/Nico%20H%C3%BClkenberg/stats")

    assert response.status_code == 200
    assert response.json()["driver"] == "Nico Hülkenberg"


def test_prediction_with_real_driver_statistics():
    stats_response = client.get(
        "/drivers/Max%20Verstappen/stats"
    )

    assert stats_response.status_code == 200

    stats = stats_response.json()["statistics"]

    payload = {
        "grid": 1,
        "best_qualifying_time": 90.5,
        **stats
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]
    assert 0 <= data["top_3_probability"] <= 1

    expected_prediction = int(
        data["top_3_probability"] >= data["decision_threshold"]
    )

    assert data["prediction"] == expected_prediction


def create_race_payload():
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


def test_valid_race_prediction():

    payload = create_race_payload()

    response = client.post(
        "/predict-race",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model"] == "Random Forest"
    assert data["decision_threshold"] == 0.5
    assert data["total_participants"] == 4
    assert len(data["driver_rankings"]) == 4
    assert len(data["podium_candidates"]) == 3

    rankings = data["driver_rankings"]

    probabilities = [
        driver["top_3_probability"]
        for driver in rankings
    ]

    assert all(
        0 <= probability <= 1
        for probability in probabilities
    )

    assert probabilities == sorted(
        probabilities,
        reverse=True,
    )

    assert [
        driver["probability_rank"]
        for driver in rankings
    ] == [1, 2, 3, 4]

    assert sum(
        driver["podium_candidate"]
        for driver in rankings
    ) == 3

    assert data["podium_candidates"] == rankings[:3]

    assert {
        driver["driver_name"]
        for driver in rankings
    } == {
        driver["driver_name"]
        for driver in payload["participants"]
    }


def test_race_with_insufficient_drivers():

    payload = create_race_payload()

    payload["participants"] = payload["participants"][:2]

    response = client.post(
        "/predict-race",
        json=payload,
    )

    assert response.status_code == 422


def test_race_with_duplicate_drivers():

    payload = create_race_payload()

    payload["participants"][1]["driver_name"] = (
        "Max Verstappen"
    )

    response = client.post(
        "/predict-race",
        json=payload,
    )

    assert response.status_code == 400
    assert "Duplicate drivers" in response.json()["detail"]


def test_race_with_duplicate_grid_positions():

    payload = create_race_payload()

    payload["participants"][1]["grid"] = 1

    response = client.post(
        "/predict-race",
        json=payload,
    )

    assert response.status_code == 400

    assert "Duplicate grid positions" in (
        response.json()["detail"]
    )


def test_race_with_invalid_grid():

    payload = create_race_payload()

    payload["participants"][0]["grid"] = 0

    response = client.post(
        "/predict-race",
        json=payload,
    )

    assert response.status_code == 422


def test_race_with_invalid_qualifying_time():

    payload = create_race_payload()

    payload["participants"][0]["best_qualifying_time"] = -10

    response = client.post(
        "/predict-race",
        json=payload,
    )

    assert response.status_code == 422


def test_race_with_unknown_driver():

    payload = create_race_payload()

    payload["participants"][0]["driver_name"] = (
        "Unknown Driver"
    )

    response = client.post(
        "/predict-race",
        json=payload,
    )

    assert response.status_code == 400
    assert "Driver not found" in response.json()["detail"]


def test_race_with_missing_input():

    payload = create_race_payload()

    del payload["participants"][0]["best_qualifying_time"]

    response = client.post(
        "/predict-race",
        json=payload,
    )

    assert response.status_code == 422
