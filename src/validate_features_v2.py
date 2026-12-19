
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

V1_PATH = BASE_DIR / "data/processed/f1_features.csv"
V2_PATH = BASE_DIR / "data/processed/f1_features_v2.csv"

KEYS = ["season", "round", "driver_id"]


def check(condition, message):

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def same_value(actual, expected):

    return bool(
        np.isclose(
            actual,
            expected,
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )
    )


# --------------------------------------------------
# 1. DATASET INTEGRITY
# --------------------------------------------------

def validate_structure(v1, v2):

    print("\n1. DATASET INTEGRITY")

    check(
        len(v1) == len(v2),
        "Original row count preserved",
    )

    check(
        len(v2.columns) == len(v1.columns) + 10,
        "Exactly 10 new features added",
    )

    check(
        not v2.duplicated(KEYS).any(),
        "No duplicate race-driver records",
    )

    original = v1.sort_values(KEYS).reset_index(drop=True)

    updated = (
        v2[original.columns]
        .sort_values(KEYS)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        original,
        updated,
        check_dtype=False,
    )

    print("[PASS] All original V1 values preserved")

    check(
        v2["top_3"].sum() == v1["top_3"].sum(),
        "Target distribution preserved",
    )


# --------------------------------------------------
# 2. QUALIFYING FEATURES
# --------------------------------------------------

def validate_qualifying(df):

    print("\n2. QUALIFYING FEATURE VALIDATION")

    check(
        df["qualifying_gap_to_fastest"]
        .dropna().ge(0).all(),
        "Qualifying gaps are non-negative",
    )

    check(
        df["qualifying_gap_percentage"]
        .dropna().ge(0).all(),
        "Relative qualifying gaps are non-negative",
    )

    check(
        df["qualifying_rank"]
        .dropna().ge(1).all(),
        "Qualifying ranks start from 1",
    )

    expected_missing = (
        df["best_qualifying_time"]
        .isna()
        .astype(int)
    )

    check(
        df["qualifying_missing"]
        .eq(expected_missing).all(),
        "Missing qualifying indicator is correct",
    )

    for (season, round_number), race in df.groupby(
        ["season", "round"]
    ):

        valid = race.dropna(
            subset=["best_qualifying_time"]
        )

        if valid.empty:
            continue

        fastest = valid["best_qualifying_time"].min()

        if fastest <= 0:
            raise AssertionError(
                f"Invalid qualifying time: "
                f"{season}, round {round_number}"
            )

        expected_gap = (
            valid["best_qualifying_time"] - fastest
        )

        expected_percentage = (
            expected_gap / fastest
        ) * 100

        expected_rank = valid[
            "best_qualifying_time"
        ].rank(method="min")

        np.testing.assert_allclose(
            valid["qualifying_gap_to_fastest"],
            expected_gap,
        )

        np.testing.assert_allclose(
            valid["qualifying_gap_percentage"],
            expected_percentage,
        )

        np.testing.assert_allclose(
            valid["qualifying_rank"],
            expected_rank,
        )

    print("[PASS] Qualifying calculations verified for all races")


# --------------------------------------------------
# 3. HISTORICAL FEATURE VALIDATION
# --------------------------------------------------

def validate_driver_history(df):

    print("\n3. DRIVER HISTORY VALIDATION")

    validated = 0

    for _, history in df.groupby("driver_id"):

        history = history.sort_values(
            ["season", "round"]
        ).reset_index(drop=True)

        for i, row in history.iterrows():

            previous = history.iloc[:i]

            last_five = previous.tail(5)

            current_season = previous[
                previous["season"] == row["season"]
            ]

            circuit_history = previous[
                previous["circuit_id"] == row["circuit_id"]
            ]

            expected = {
                "driver_last_5_avg":
                    last_five["position"].mean(),

                "driver_last_5_podium_rate":
                    last_five["top_3"].mean(),

                "driver_season_avg_finish":
                    current_season["position"].mean(),

                "driver_season_points":
                    current_season["points"].sum(),

                "driver_circuit_avg_finish":
                    circuit_history["position"].mean(),
            }

            for feature, expected_value in expected.items():

                if not same_value(
                    row[feature],
                    expected_value,
                ):

                    raise AssertionError(
                        f"Historical feature mismatch: "
                        f"{feature}, "
                        f"{row['driver_name']}, "
                        f"{row['season']}, "
                        f"round {row['round']}. "
                        f"Actual={row[feature]}, "
                        f"Expected={expected_value}"
                    )

                validated += 1

    print(
        f"[PASS] {validated} historical driver "
        "feature values independently verified"
    )


# --------------------------------------------------
# 4. CONSTRUCTOR HISTORY
# --------------------------------------------------

def validate_constructor_history(df):

    print("\n4. CONSTRUCTOR HISTORY VALIDATION")

    validated = 0

    for constructor, history in df.groupby(
        "constructor_id"
    ):

        previous_race_averages = []

        race_groups = history.groupby(
            ["season", "round"],
            sort=True,
        )

        for (season, round_number), race in race_groups:

            recent = previous_race_averages[-5:]

            expected = (
                pd.Series(recent, dtype=float).mean()
                if recent else np.nan
            )

            for actual in race["constructor_last_5_avg"]:

                if not same_value(actual, expected):

                    raise AssertionError(
                        f"Constructor feature mismatch: "
                        f"{constructor}, {season}, "
                        f"round {round_number}"
                    )

                validated += 1

            # Add the current race only after validation.

            previous_race_averages.append(
                race["position"].mean()
            )

    print(
        f"[PASS] {validated} constructor "
        "feature values independently verified"
    )


# --------------------------------------------------
# 5. FEATURE RANGE VALIDATION
# --------------------------------------------------

def validate_ranges(df):

    print("\n5. FEATURE RANGE VALIDATION")

    check(
        df["driver_last_5_podium_rate"]
        .dropna().between(0, 1).all(),
        "Podium rates are between 0 and 1",
    )

    check(
        df["driver_season_points"].ge(0).all(),
        "Season points are non-negative",
    )

    check(
        df["driver_last_5_avg"]
        .dropna().ge(1).all(),
        "Driver average positions are valid",
    )

    check(
        df["constructor_last_5_avg"]
        .dropna().ge(1).all(),
        "Constructor average positions are valid",
    )

    check(
        df["driver_circuit_avg_finish"]
        .dropna().ge(1).all(),
        "Circuit average positions are valid",
    )


# --------------------------------------------------
# 6. OUTLIER INSPECTION
# --------------------------------------------------

def inspect_outliers(df):

    print("\n6. QUALIFYING OUTLIER INSPECTION")

    columns = [
        "season",
        "round",
        "race_name",
        "driver_name",
        "grid",
        "q1",
        "q2",
        "q3",
        "best_qualifying_time",
        "qualifying_gap_to_fastest",
        "qualifying_gap_percentage",
    ]

    outliers = df.nlargest(
        10,
        "qualifying_gap_percentage",
    )

    print(
        outliers[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\nRecords with qualifying gap above 10%:")

    print(
        int(
            (df["qualifying_gap_percentage"] > 10)
            .sum()
        )
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    v1 = pd.read_csv(V1_PATH)
    v2 = pd.read_csv(V2_PATH)

    v2 = v2.sort_values(
        KEYS
    ).reset_index(drop=True)

    print("=" * 80)
    print("FEATURE ENGINEERING V2 VALIDATION")
    print("=" * 80)

    validate_structure(v1, v2)

    validate_qualifying(v2)

    validate_driver_history(v2)

    validate_constructor_history(v2)

    validate_ranges(v2)

    inspect_outliers(v2)

    print("\n" + "=" * 80)
    print("ALL FEATURE V2 VALIDATION CHECKS PASSED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
