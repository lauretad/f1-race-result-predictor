
import json
from pathlib import Path

import joblib
import pandas as pd

from src.race_prediction import predict_race


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "final_random_forest_pipeline.joblib"
)

CONFIG_PATH = (
    BASE_DIR / "models" / "final_model_config.json"
)


def main():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    model = joblib.load(MODEL_PATH)

    participants = [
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
        {
            "driver_name": "George Russell",
            "grid": 5,
            "best_qualifying_time": 90.0,
        },
        {
            "driver_name": "Lewis Hamilton",
            "grid": 6,
            "best_qualifying_time": 90.2,
        },
    ]

    results = predict_race(
        participants=participants,
        model=model,
        features=config["features"],
        threshold=config["decision_threshold"],
    )

    results_df = pd.DataFrame(results)

    print("=" * 80)
    print("RACE PREDICTION - MANUAL TEST")
    print("=" * 80)

    print(f"\nTotal participants: {len(participants)}")
    print(f"Total predictions: {len(results)}")

    print("\nFULL DRIVER RANKING:\n")
    print(results_df.to_string(index=False))

    print("\nPREDICTED PODIUM CANDIDATES:\n")

    podium = results_df[results_df["podium_candidate"]]

    for _, row in podium.iterrows():

        print(
            f"Rank {row['probability_rank']}: "
            f"{row['driver_name']} | "
            f"Probability: "
            f"{row['top_3_probability'] * 100:.2f}%"
        )

    # Validate batch prediction results

    assert len(results) == len(participants)

    assert results_df["top_3_probability"].between(0, 1).all()

    assert results_df["top_3_probability"].is_monotonic_decreasing

    assert results_df["podium_candidate"].sum() == 3

    assert results_df["driver_name"].is_unique

    assert results_df["probability_rank"].tolist() == list(
        range(1, len(participants) + 1)
    )

    assert set(results_df["driver_name"]) == {
        participant["driver_name"]
        for participant in participants
    }

    print("\n" + "=" * 80)
    print("RACE PREDICTION SMOKE TEST PASSED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
