
import math

import numpy as np

from src.inference_features_v2 import (
    InferenceFeatureEngine,
)


PARTICIPANTS = [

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
        "driver_id": "piastri",
        "driver_name": "Oscar Piastri",
        "constructor_id": "mclaren",
        "grid": 4,
        "best_qualifying_time": 89.8,
    },

    {
        "driver_id": "russell",
        "driver_name": "George Russell",
        "constructor_id": "mercedes",
        "grid": 5,
        "best_qualifying_time": 90.0,
    },

    {
        "driver_id": "test_rookie",
        "driver_name": "Test Rookie",
        "constructor_id": "test_constructor",
        "grid": 0,
        "best_qualifying_time": None,
    },
]


def main():

    engine = InferenceFeatureEngine()

    print("=" * 80)
    print("INFERENCE FEATURE ENGINE V2")
    print("=" * 80)

    race_df = engine.build_features(

        participants=PARTICIPANTS,

        season=2027,

        round_number=1,

        circuit_id="albert_park",
    )

    model_input = engine.get_model_input(
        race_df
    )

    # ----------------------------------------------
    # TEST 1: FEATURE STRUCTURE
    # ----------------------------------------------

    print("\n1. FEATURE STRUCTURE")

    print(f"Participants: {len(race_df)}")
    print(f"Model input shape: {model_input.shape}")

    assert model_input.shape == (6, 13)

    assert list(model_input.columns) == (
        engine.features
    )

    print("[PASS] Feature count and order")

    # ----------------------------------------------
    # TEST 2: QUALIFYING FEATURES
    # ----------------------------------------------

    print("\n2. QUALIFYING FEATURES")

    qualifying_columns = [

        "driver_name",
        "grid",
        "best_qualifying_time",
        "qualifying_gap_to_fastest",
        "qualifying_gap_percentage",
        "qualifying_rank",
        "qualifying_missing",
    ]

    print(
        race_df[qualifying_columns]
        .to_string(index=False)
    )

    verstappen = race_df.loc[
        race_df["driver_id"] == "max_verstappen"
    ].iloc[0]

    norris = race_df.loc[
        race_df["driver_id"] == "norris"
    ].iloc[0]

    assert verstappen["qualifying_rank"] == 1

    assert verstappen[
        "qualifying_gap_to_fastest"
    ] == 0

    assert norris["qualifying_rank"] == 2

    assert np.isclose(
        norris["qualifying_gap_to_fastest"],
        0.2,
    )

    assert np.isclose(
        norris["qualifying_gap_percentage"],
        0.2 / 89.2 * 100,
    )

    print("[PASS] Relative qualifying features")

    # ----------------------------------------------
    # TEST 3: HISTORICAL FEATURES
    # ----------------------------------------------

    print("\n3. HISTORICAL FEATURES")

    historical_columns = [

        "driver_name",
        "driver_avg_finish",
        "driver_last_3_avg",
        "driver_last_5_avg",
        "driver_last_5_podium_rate",
        "driver_season_avg_finish",
        "driver_season_points",
        "constructor_last_5_avg",
        "driver_circuit_avg_finish",
    ]

    print(
        race_df[historical_columns]
        .to_string(index=False)
    )

    assert (
        race_df["driver_season_points"] == 0
    ).all()

    assert race_df[
        "driver_season_avg_finish"
    ].isna().all()

    assert np.isclose(
        verstappen["driver_last_5_avg"],
        1.8,
    )

    assert np.isclose(
        verstappen["driver_last_5_podium_rate"],
        0.8,
    )

    print("[PASS] Historical features")

    # ----------------------------------------------
    # TEST 4: MISSING DATA AND PIT LANE
    # ----------------------------------------------

    print("\n4. ROOKIE AND MISSING DATA")

    rookie = race_df.loc[
        race_df["driver_id"] == "test_rookie"
    ].iloc[0]

    assert rookie["grid"] == 0

    assert rookie["qualifying_missing"] == 1

    for feature in [

        "qualifying_gap_to_fastest",
        "qualifying_gap_percentage",
        "qualifying_rank",
        "driver_avg_finish",
        "driver_last_5_avg",
        "constructor_last_5_avg",
        "driver_circuit_avg_finish",
    ]:

        assert math.isnan(
            rookie[feature]
        )

    print("[PASS] Rookie driver")
    print("[PASS] Missing qualifying time")
    print("[PASS] Unknown constructor")
    print("[PASS] Pit lane start")

    # ----------------------------------------------
    # TEST 5: MODEL INPUT
    # ----------------------------------------------

    print("\n5. FINAL MODEL INPUT")

    print(
        model_input.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    assert not np.isinf(
        model_input.to_numpy(dtype=float)
    ).any()

    print("[PASS] No infinite values")

    print("\nMISSING VALUES:")

    print(
        model_input.isna().sum().to_string()
    )

    print("\n" + "=" * 80)
    print("ALL INFERENCE FEATURE TESTS PASSED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
