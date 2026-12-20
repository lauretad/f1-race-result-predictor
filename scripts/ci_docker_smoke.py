"""Automated smoke tests for the isolated Docker CI environment."""

import argparse
import json
import math
from urllib.request import Request, urlopen

API_URL = "http://127.0.0.1:18000"
DASHBOARD_URL = "http://127.0.0.1:18501"

ENDPOINTS = (
    "/",
    "/health",
    "/drivers",
    "/v2/health",
    "/v2/model-info",
    "/v2/data-info",
    "/v2/drivers",
    "/v2/constructors",
    "/v2/circuits",
)

DRIVERS = (
    ("max_verstappen", "Max Verstappen", "red_bull", 1, 89.2),
    ("norris", "Lando Norris", "mclaren", 2, 89.4),
    ("leclerc", "Charles Leclerc", "ferrari", 3, 89.6),
    ("piastri", "Oscar Piastri", "mclaren", 4, 89.8),
    ("russell", "George Russell", "mercedes", 5, 90.0),
    ("test_rookie", "Test Rookie", "test_constructor", 0, None),
)


def check(condition, message):
    """Fail immediately when a smoke test condition is false."""
    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def request_json(base_url, endpoint, payload=None):
    """Execute an HTTP request and return its JSON response."""
    body = None

    if payload is not None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")

    request = Request(
        f"{base_url.rstrip('/')}{endpoint}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )

    with urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"{endpoint}: HTTP {response.status}")

        return json.loads(response.read().decode("utf-8"))


def validate_scores(rankings, score_key):
    """Validate score range and descending order."""
    scores = [driver[score_key] for driver in rankings]

    check(
        all(
            type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1
            for score in scores
        ),
        "Prediction scores are finite and within [0, 1]",
    )

    check(
        scores == sorted(scores, reverse=True),
        "Prediction scores are sorted correctly",
    )


def test_health(api_url, dashboard_url):
    """Verify backend and frontend health."""
    health = request_json(api_url, "/v2/health")

    check(health["status"] == "ok", "Backend health")
    check(health["model_loaded"] is True, "Model loaded")
    check(health["model_version"] == "2.0.0", "Model version")
    check(health["feature_count"] == 13, "Model feature count")

    with urlopen(
        f"{dashboard_url.rstrip('/')}/_stcore/health",
        timeout=30,
    ) as response:
        check(
            response.status == 200 and response.read().decode("utf-8").strip() == "ok",
            "Dashboard health",
        )


def test_dataset(api_url):
    """Ensure that CI uses synthetic historical data."""
    metadata = request_json(api_url, "/v2/data-info")

    expected = {
        "total_records": 60,
        "total_races": 10,
        "total_drivers": 6,
        "total_constructors": 4,
        "total_circuits": 5,
        "latest_season": 2026,
        "latest_round": 5,
    }

    for key, value in expected.items():
        check(
            metadata[key] == value,
            f"Synthetic dataset {key}: {value}",
        )


def test_endpoints(api_url):
    """Verify public GET endpoints."""
    for endpoint in ENDPOINTS:
        request_json(api_url, endpoint)
        print(f"[PASS] GET {endpoint}")


def test_prediction_v2(api_url):
    """Verify V2 inference, ranking and edge-case handling."""
    participants = [
        {
            "driver_id": driver_id,
            "driver_name": name,
            "constructor_id": constructor,
            "grid": grid,
            "best_qualifying_time": qualifying,
        }
        for driver_id, name, constructor, grid, qualifying in DRIVERS
    ]

    payload = {
        "season": 2027,
        "round_number": 1,
        "circuit_id": "albert_park",
        "hypothetical": True,
        "full_field_confirmed": False,
        "participants": participants,
    }

    result = request_json(api_url, "/v2/predict-race", payload)

    rankings = result["driver_rankings"]
    podium = result["podium_candidates"]

    check(
        result["model_version"] == "2.0.0",
        "V2 model version",
    )
    check(
        result["model_name"] == "Logistic Regression",
        "V2 model name",
    )
    check(
        result["prediction_strategy"] == "top_3_ranking",
        "V2 prediction strategy",
    )
    check(
        result["score_type"] == "uncalibrated_class_probability",
        "V2 score type",
    )
    check(
        result["season"] == 2027
        and result["round"] == 1
        and result["circuit_id"] == "albert_park",
        "V2 race metadata",
    )
    check(
        result["hypothetical"] is True and result["full_field_confirmed"] is False,
        "V2 hypothetical scenario",
    )
    check(
        result["total_participants"] == 6 and len(rankings) == 6,
        "V2 complete participant rankings",
    )
    check(len(podium) == 3, "V2 exactly three podium candidates")

    ranked_ids = [driver["driver_id"] for driver in rankings]
    expected_ids = {driver["driver_id"] for driver in participants}

    check(
        len(set(ranked_ids)) == 6 and set(ranked_ids) == expected_ids,
        "V2 unique and correct driver IDs",
    )
    check(
        [driver["prediction_rank"] for driver in rankings] == list(range(1, 7)),
        "V2 sequential ranking",
    )
    check(
        [driver["driver_id"] for driver in podium] == ranked_ids[:3],
        "V2 podium ranking consistency",
    )
    check(
        [driver["podium_candidate"] for driver in rankings]
        == [True, True, True, False, False, False],
        "V2 podium flags",
    )

    validate_scores(rankings, "prediction_score")

    rookie = next(driver for driver in rankings if driver["driver_id"] == "test_rookie")

    check(
        rookie["grid"] == 0
        and rookie["best_qualifying_time"] is None
        and rookie["qualifying_rank"] is None,
        "V2 rookie and missing qualifying handling",
    )
    check(
        result["historical_data"]["total_records"] == 60
        and result["historical_data"]["total_races"] == 10,
        "V2 synthetic historical data",
    )

    warnings = " ".join(result["warnings"]).lower()

    for expected_warning in (
        "hypothetical",
        "missing qualifying",
        "no historical driver data",
        "no historical constructor data",
        "pit lane",
    ):
        check(
            expected_warning in warnings,
            f"V2 warning: {expected_warning}",
        )

    check(
        bool(result["disclaimer"].strip()),
        "V2 prediction disclaimer",
    )

    repeated = request_json(api_url, "/v2/predict-race", payload)

    check(
        repeated["driver_rankings"] == rankings,
        "V2 prediction reproducibility",
    )


def test_prediction_v1(api_url):
    """Verify backward compatibility with the V1 API."""
    participants = [
        {
            "driver_name": name,
            "grid": grid,
            "best_qualifying_time": qualifying,
        }
        for _, name, _, grid, qualifying in DRIVERS[:4]
    ]

    result = request_json(
        api_url,
        "/predict-race",
        {"participants": participants},
    )

    rankings = result["driver_rankings"]
    podium = result["podium_candidates"]

    check(result["model"] == "Random Forest", "V1 model name")
    check(
        result["total_participants"] == 4 and len(rankings) == 4,
        "V1 complete participant rankings",
    )
    check(len(podium) == 3, "V1 exactly three podium candidates")

    names = [driver["driver_name"] for driver in rankings]

    check(
        len(set(names)) == 4
        and set(names) == {driver["driver_name"] for driver in participants},
        "V1 unique and correct driver names",
    )
    check(
        [driver["probability_rank"] for driver in rankings] == [1, 2, 3, 4],
        "V1 sequential ranking",
    )
    check(
        [driver["driver_name"] for driver in podium] == names[:3],
        "V1 podium ranking consistency",
    )

    validate_scores(rankings, "top_3_probability")


def main():
    parser = argparse.ArgumentParser(description="Run Docker CI smoke tests.")
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--dashboard-url", default=DASHBOARD_URL)
    args = parser.parse_args()

    print("=" * 65)
    print("DOCKER CI SMOKE TEST")
    print("=" * 65)

    test_health(args.api_url, args.dashboard_url)
    test_dataset(args.api_url)
    test_endpoints(args.api_url)
    test_prediction_v2(args.api_url)
    test_prediction_v1(args.api_url)

    print("=" * 65)
    print("ALL DOCKER CI SMOKE TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
