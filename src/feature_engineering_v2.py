
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "processed" / "f1_features.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed" / "f1_features_v2.csv"
)

RACE_KEYS = ["season", "round"]

NEW_FEATURES = [
    "qualifying_gap_to_fastest",
    "qualifying_gap_percentage",
    "qualifying_rank",
    "qualifying_missing",
    "driver_last_5_avg",
    "driver_last_5_podium_rate",
    "driver_season_avg_finish",
    "driver_season_points",
    "constructor_last_5_avg",
    "driver_circuit_avg_finish",
]


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

def load_data():

    df = pd.read_csv(INPUT_PATH)

    df["race_date"] = pd.to_datetime(
        df["race_date"]
    )

    df = df.sort_values(
        ["season", "round", "driver_id"]
    ).reset_index(drop=True)

    if df.duplicated(
        ["season", "round", "driver_id"]
    ).any():

        raise ValueError(
            "Duplicate race-driver records found."
        )

    return df


# --------------------------------------------------
# 2. RELATIVE QUALIFYING FEATURES
# --------------------------------------------------

def add_qualifying_features(df):

    race_groups = df.groupby(RACE_KEYS)

    fastest_time = race_groups[
        "best_qualifying_time"
    ].transform("min")

    df["qualifying_gap_to_fastest"] = (
        df["best_qualifying_time"] - fastest_time
    )

    df["qualifying_gap_percentage"] = (
        df["qualifying_gap_to_fastest"]
        / fastest_time.where(fastest_time > 0)
    ) * 100

    df["qualifying_rank"] = race_groups[
        "best_qualifying_time"
    ].rank(
        method="min",
        ascending=True,
        na_option="keep",
    )

    df["qualifying_missing"] = (
        df["best_qualifying_time"].isna()
    ).astype(int)

    return df


# --------------------------------------------------
# 3. RECENT DRIVER PERFORMANCE
# --------------------------------------------------

def add_driver_form_features(df):

    driver_groups = df.groupby(
        "driver_id",
        sort=False,
    )

    df["driver_last_5_avg"] = (
        driver_groups["position"].transform(
            lambda s: (
                s.shift(1)
                .rolling(5, min_periods=1)
                .mean()
            )
        )
    )

    df["driver_last_5_podium_rate"] = (
        driver_groups["top_3"].transform(
            lambda s: (
                s.shift(1)
                .rolling(5, min_periods=1)
                .mean()
            )
        )
    )

    return df


# --------------------------------------------------
# 4. CURRENT SEASON PERFORMANCE
# --------------------------------------------------

def add_season_features(df):

    season_groups = df.groupby(
        ["season", "driver_id"],
        sort=False,
    )

    df["driver_season_avg_finish"] = (
        season_groups["position"].transform(
            lambda s: (
                s.shift(1)
                .expanding()
                .mean()
            )
        )
    )

    df["driver_season_points"] = (
        season_groups["points"].transform(
            lambda s: (
                s.shift(1)
                .fillna(0)
                .cumsum()
            )
        )
    )

    return df


# --------------------------------------------------
# 5. RECENT CONSTRUCTOR PERFORMANCE
# --------------------------------------------------

def add_constructor_features(df):

    constructor_races = (
        df.groupby(
            ["season", "round", "constructor_id"],
            as_index=False,
        )
        .agg(
            constructor_race_avg_finish=(
                "position",
                "mean",
            )
        )
    )

    constructor_races = constructor_races.sort_values(
        ["season", "round", "constructor_id"]
    ).reset_index(drop=True)

    constructor_groups = constructor_races.groupby(
        "constructor_id",
        sort=False,
    )

    constructor_races["constructor_last_5_avg"] = (
        constructor_groups[
            "constructor_race_avg_finish"
        ].transform(
            lambda s: (
                s.shift(1)
                .rolling(5, min_periods=1)
                .mean()
            )
        )
    )

    df = df.merge(
        constructor_races[
            [
                "season",
                "round",
                "constructor_id",
                "constructor_last_5_avg",
            ]
        ],
        on=[
            "season",
            "round",
            "constructor_id",
        ],
        how="left",
        validate="many_to_one",
    )

    return df


# --------------------------------------------------
# 6. CIRCUIT-SPECIFIC DRIVER PERFORMANCE
# --------------------------------------------------

def add_circuit_features(df):

    circuit_groups = df.groupby(
        ["driver_id", "circuit_id"],
        sort=False,
    )

    df["driver_circuit_avg_finish"] = (
        circuit_groups["position"].transform(
            lambda s: (
                s.shift(1)
                .expanding()
                .mean()
            )
        )
    )

    return df


# --------------------------------------------------
# 7. MAIN PIPELINE
# --------------------------------------------------

def main():

    df = load_data()

    original_rows = len(df)
    original_columns = len(df.columns)

    df = add_qualifying_features(df)

    df = add_driver_form_features(df)

    df = add_season_features(df)

    df = add_constructor_features(df)

    df = df.sort_values(
        ["season", "round", "driver_id"]
    ).reset_index(drop=True)

    df = add_circuit_features(df)

    assert len(df) == original_rows

    assert len(df.columns) == (
        original_columns + len(NEW_FEATURES)
    )

    assert not df.duplicated(
        ["season", "round", "driver_id"]
    ).any()

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("=" * 80)
    print("FEATURE ENGINEERING V2")
    print("=" * 80)

    print(f"\nOriginal rows: {original_rows}")
    print(f"Final rows: {len(df)}")

    print(f"\nOriginal columns: {original_columns}")
    print(f"Final columns: {len(df.columns)}")

    print(f"\nNew features: {len(NEW_FEATURES)}")

    print("\nNEW FEATURE STATISTICS:\n")

    print(
        df[NEW_FEATURES]
        .describe()
        .T
        .to_string()
    )

    print("\nMISSING VALUES:\n")

    missing_summary = pd.DataFrame({
        "missing_count": df[NEW_FEATURES].isna().sum(),
        "missing_percentage": (
            df[NEW_FEATURES].isna().mean() * 100
        ),
    })

    print(
        missing_summary.to_string(
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print("\nTARGET DISTRIBUTION:\n")
    print(df["top_3"].value_counts())

    print(f"\nSaved to: {OUTPUT_PATH}")

    print("\nFEATURE ENGINEERING V2 COMPLETED!")


if __name__ == "__main__":
    main()
