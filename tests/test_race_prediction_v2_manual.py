
import json

from src.race_prediction_v2 import (
    RacePredictionEngineV2,
)

from tests.test_inference_features_v2_manual import (
    PARTICIPANTS,
)


def main():

    engine = RacePredictionEngineV2()

    print("=" * 80)
    print("RACE PREDICTION ENGINE V2")
    print("=" * 80)

    # ----------------------------------------------
    # TEST 1: PREDICT FUTURE RACE
    # ----------------------------------------------

    result = engine.predict_race(

        participants=PARTICIPANTS,

        season=2027,

        round_number=1,

        circuit_id="albert_park",

        hypothetical=True,
    )

    print("\n1. MODEL INFORMATION")

    for key in [

        "model_version",
        "model_name",
        "prediction_strategy",
        "score_type",
        "total_participants",
    ]:

        print(f"{key}: {result[key]}")

    assert result["model_version"] == "2.0.0"

    assert result["total_participants"] == 6

    print("[PASS] Model configuration")

    # ----------------------------------------------
    # TEST 2: PODIUM CANDIDATES
    # ----------------------------------------------

    print("\n2. PODIUM CANDIDATES")

    for driver in result["podium_candidates"]:

        print(

            f"{driver['prediction_rank']}. "

            f"{driver['driver_name']:22} "

            f"Score: "
            f"{driver['prediction_score']:.6f}"
        )

    assert len(
        result["podium_candidates"]
    ) == 3

    assert all(

        driver["podium_candidate"]

        for driver in result["podium_candidates"]
    )

    print("[PASS] Exactly 3 podium candidates")

    # ----------------------------------------------
    # TEST 3: FULL RACE RANKING
    # ----------------------------------------------

    print("\n3. FULL RACE RANKING")

    rankings = result["driver_rankings"]

    for driver in rankings:

        print(

            f"{driver['prediction_rank']:2}. "

            f"{driver['driver_name']:22} "

            f"Grid: {driver['grid']:2} | "

            f"Score: "
            f"{driver['prediction_score']:.6f} | "

            f"Podium: "
            f"{driver['podium_candidate']}"
        )

    scores = [

        driver["prediction_score"]

        for driver in rankings
    ]

    assert scores == sorted(
        scores,
        reverse=True,
    )

    assert all(
        0 <= score <= 1
        for score in scores
    )

    assert [

        driver["prediction_rank"]

        for driver in rankings

    ] == list(
        range(1, len(rankings) + 1)
    )

    assert sum(

        driver["podium_candidate"]

        for driver in rankings

    ) == 3

    print("[PASS] Ranking order")
    print("[PASS] Prediction score range")

    # ----------------------------------------------
    # TEST 4: DATA QUALITY WARNINGS
    # ----------------------------------------------

    print("\n4. DATA QUALITY WARNINGS")

    for warning in result["warnings"]:

        print(f"- {warning}")

    assert result["warnings"]

    print("[PASS] Data quality warnings")

    # ----------------------------------------------
    # TEST 5: JSON SERIALIZATION
    # ----------------------------------------------

    print("\n5. JSON SERIALIZATION")

    json_output = json.dumps(

        result,

        indent=4,

        allow_nan=False,
    )

    assert json_output

    rookie = next(

        driver

        for driver in rankings

        if driver["driver_id"] == "test_rookie"
    )

    assert rookie[
        "best_qualifying_time"
    ] is None

    assert rookie[
        "qualifying_rank"
    ] is None

    print("[PASS] JSON-safe response")
    print("[PASS] Missing values serialized as null")

    # ----------------------------------------------
    # TEST 6: HISTORICAL PREDICTION REJECTION
    # ----------------------------------------------

    print("\n6. HISTORICAL PREDICTION REJECTION")

    try:

        engine.predict_race(

            participants=PARTICIPANTS,

            season=2026,

            round_number=5,

            circuit_id="albert_park",

            hypothetical=True,
        )

    except ValueError as error:

        assert (
            "Historical race predictions"
            in str(error)
        )

        print(f"Expected error: {error}")

        print("[PASS] Historical race rejected")

    else:

        raise AssertionError(
            "Historical prediction was not rejected."
        )

    # ----------------------------------------------
    # TEST 7: FULL FIELD CONFIRMATION
    # ----------------------------------------------

    print("\n7. FULL FIELD CONFIRMATION")

    try:

        engine.predict_race(

            participants=PARTICIPANTS,

            season=2027,

            round_number=1,

            circuit_id="albert_park",
        )

    except ValueError as error:

        assert (
            "all race participants"
            in str(error)
        )

        print(f"Expected error: {error}")

        print("[PASS] Unconfirmed race field rejected")

    else:

        raise AssertionError(
            "Unconfirmed race field was accepted."
        )

    # ----------------------------------------------
    # TEST 8: REPRODUCIBILITY
    # ----------------------------------------------

    print("\n8. PREDICTION REPRODUCIBILITY")

    repeated_result = engine.predict_race(

        participants=PARTICIPANTS,

        season=2027,

        round_number=1,

        circuit_id="albert_park",

        hypothetical=True,
    )

    assert result == repeated_result

    print("[PASS] Repeated predictions are identical")

    print("\n" + "=" * 80)

    print(
        "ALL RACE PREDICTION V2 TESTS PASSED!"
    )

    print("=" * 80)


if __name__ == "__main__":
    main()
