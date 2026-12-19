
import math

import pandas as pd

from src.driver_stats import get_driver_stats


def predict_race(participants, model, features, threshold):

    if len(participants) < 3:
        raise ValueError(
            "At least 3 drivers are required."
        )

    driver_names = [
        participant["driver_name"]
        for participant in participants
    ]

    if len(driver_names) != len(set(driver_names)):
        raise ValueError(
            "Duplicate drivers are not allowed."
        )

    grid_positions = [
        participant["grid"]
        for participant in participants
    ]

    if len(grid_positions) != len(set(grid_positions)):
        raise ValueError(
            "Duplicate grid positions are not allowed."
        )

    records = []

    for participant in participants:

        driver_name = participant["driver_name"]
        grid = participant["grid"]
        qualifying_time = participant["best_qualifying_time"]

        if not 1 <= grid <= 30:
            raise ValueError(
                f"Invalid grid position for {driver_name}."
            )

        if not math.isfinite(qualifying_time) or qualifying_time <= 0:
            raise ValueError(
                f"Invalid qualifying time for {driver_name}."
            )

        stats = get_driver_stats(driver_name)

        record = {
            "driver_name": driver_name,
            "grid": grid,
            "best_qualifying_time": qualifying_time,
            **stats,
        }

        records.append(record)

    race_df = pd.DataFrame(records)

    input_df = race_df[features]

    probabilities = model.predict_proba(input_df)[:, 1]

    race_df["top_3_probability"] = probabilities

    race_df["prediction"] = (
        race_df["top_3_probability"] >= threshold
    ).astype(int)

    race_df = race_df.sort_values(
        by=["top_3_probability", "grid"],
        ascending=[False, True],
    ).reset_index(drop=True)

    race_df["probability_rank"] = race_df.index + 1

    race_df["podium_candidate"] = (
        race_df["probability_rank"] <= 3
    )

    race_df["top_3_probability"] = (
        race_df["top_3_probability"].round(4)
    )

    return race_df[
        [
            "probability_rank",
            "driver_name",
            "grid",
            "best_qualifying_time",
            "top_3_probability",
            "prediction",
            "podium_candidate",
        ]
    ].to_dict(orient="records")
