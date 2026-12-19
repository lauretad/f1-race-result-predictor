
import math

from src.historical_stats_v2 import (
    HistoricalStatsEngine,
    HISTORICAL_FEATURES,
)


def print_features(features):

    for name, value in features.items():

        print(f"{name:30} {value:.6f}")


def main():

    engine = HistoricalStatsEngine()

    print("=" * 80)
    print("HISTORICAL STATISTICS ENGINE V2")
    print("=" * 80)

    print("\n1. DATASET METADATA")

    metadata = engine.get_metadata()

    for key, value in metadata.items():

        print(f"{key}: {value}")

    # ----------------------------------------------
    # TEST 1: FUTURE RACE
    # ----------------------------------------------

    print("\n2. FUTURE RACE - MAX VERSTAPPEN")

    future_features = engine.get_features(
        driver_id="max_verstappen",
        constructor_id="red_bull",
        circuit_id="albert_park",
        season=2027,
        round_number=1,
    )

    print_features(future_features)

    assert list(future_features) == (
        HISTORICAL_FEATURES
    )

    assert future_features[
        "driver_season_points"
    ] == 0

    assert math.isnan(
        future_features[
            "driver_season_avg_finish"
        ]
    )

    assert math.isfinite(
        future_features["driver_avg_finish"]
    )

    print("[PASS] Future season features")

    # ----------------------------------------------
    # TEST 2: HISTORICAL RACE
    # ----------------------------------------------

    print("\n3. HISTORICAL RACE - 2026 ROUND 5")

    historical_features = engine.get_features(
        driver_id="max_verstappen",
        constructor_id="red_bull",
        circuit_id="albert_park",
        season=2026,
        round_number=5,
    )

    print_features(historical_features)

    history = engine.get_history(
        season=2026,
        round_number=5,
    )

    assert (
        (history["season"] < 2026)
        |
        (
            (history["season"] == 2026)
            &
            (history["round"] < 5)
        )
    ).all()

    print(
        "[PASS] Current and future races excluded"
    )

    # ----------------------------------------------
    # TEST 3: NEW DRIVER
    # ----------------------------------------------

    print("\n4. NEW DRIVER - NO HISTORY")

    rookie_features = engine.get_features(
        driver_id="test_rookie",
        constructor_id="red_bull",
        circuit_id="albert_park",
        season=2027,
        round_number=1,
    )

    print_features(rookie_features)

    assert math.isnan(
        rookie_features["driver_avg_finish"]
    )

    assert math.isnan(
        rookie_features["driver_last_3_avg"]
    )

    assert math.isnan(
        rookie_features["driver_last_5_avg"]
    )

    assert math.isnan(
        rookie_features[
            "driver_last_5_podium_rate"
        ]
    )

    assert math.isnan(
        rookie_features[
            "driver_circuit_avg_finish"
        ]
    )

    assert rookie_features[
        "driver_season_points"
    ] == 0

    assert math.isfinite(
        rookie_features[
            "constructor_last_5_avg"
        ]
    )

    print("[PASS] Rookie driver handled correctly")

    # ----------------------------------------------
    # TEST 4: FIRST RACE IN DATASET
    # ----------------------------------------------

    print("\n5. FIRST RACE - EMPTY HISTORY")

    first_race_features = engine.get_features(
        driver_id="max_verstappen",
        constructor_id="red_bull",
        circuit_id="albert_park",
        season=2018,
        round_number=1,
    )

    print_features(first_race_features)

    for name, value in first_race_features.items():

        if name == "driver_season_points":

            assert value == 0

        else:

            assert math.isnan(value)

    print("[PASS] Empty history handled correctly")

    print("\n" + "=" * 80)
    print("ALL HISTORICAL STATS SMOKE TESTS PASSED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
