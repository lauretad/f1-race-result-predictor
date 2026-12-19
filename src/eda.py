
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def load_data():
    df = pd.read_csv(PROCESSED / "f1_merged.csv")

    df["race_date"] = pd.to_datetime(df["race_date"])

    return df


def dataset_overview(df):
    print("\n" + "=" * 50)
    print("1. DATASET OVERVIEW")
    print("=" * 50)

    print("Total records:", len(df))
    print("Seasons:", df["season"].nunique())
    print("Unique races:", df[["season", "round"]].drop_duplicates().shape[0])
    print("Unique drivers:", df["driver_id"].nunique())
    print("Unique constructors:", df["constructor_id"].nunique())

    print("\nDate range:")
    print(df["race_date"].min(), "to", df["race_date"].max())


def season_analysis(df):
    print("\n" + "=" * 50)
    print("2. SEASON ANALYSIS")
    print("=" * 50)

    summary = df.groupby("season").agg(
        race_records=("driver_id", "count"),
        races=("round", "nunique"),
        drivers=("driver_id", "nunique"),
        constructors=("constructor_id", "nunique"),
        total_points=("points", "sum")
    )

    print(summary.to_string())


def driver_analysis(df):
    print("\n" + "=" * 50)
    print("3. TOP 10 DRIVERS")
    print("=" * 50)

    drivers = df.groupby("driver_name").agg(
        wins=("position", lambda x: (x == 1).sum()),
        podiums=("position", lambda x: (x <= 3).sum()),
        points=("points", "sum"),
        races=("position", "count")
    )

    drivers = drivers.sort_values(
        by=["wins", "podiums", "points"],
        ascending=False
    )

    print(drivers.head(10).to_string())


def constructor_analysis(df):
    print("\n" + "=" * 50)
    print("4. TOP CONSTRUCTORS")
    print("=" * 50)

    constructors = df.groupby("constructor_name").agg(
        wins=("position", lambda x: (x == 1).sum()),
        podiums=("position", lambda x: (x <= 3).sum()),
        points=("points", "sum")
    )

    constructors = constructors.sort_values(
        by=["points", "wins"],
        ascending=False
    )

    print(constructors.head(10).to_string())


def grid_analysis(df):
    print("\n" + "=" * 50)
    print("5. GRID POSITION ANALYSIS")
    print("=" * 50)

    valid = df[
        (df["grid"] > 0) &
        (df["position"] > 0)
    ].copy()

    valid["positions_gained"] = (
        valid["grid"] - valid["position"]
    )

    print("Records included:", len(valid))
    print(
        "Average starting position:",
        round(valid["grid"].mean(), 2)
    )
    print(
        "Average finishing position:",
        round(valid["position"].mean(), 2)
    )
    print(
        "Average positions gained:",
        round(valid["positions_gained"].mean(), 2)
    )

    print("\nAverage finish by starting position:")

    grid_summary = valid.groupby("grid").agg(
        average_finish=("position", "mean"),
        race_records=("position", "count")
    )

    print(grid_summary.head(15).round(2).to_string())


def qualifying_analysis(df):
    print("\n" + "=" * 50)
    print("6. QUALIFYING ANALYSIS")
    print("=" * 50)

    for column in ["q1", "q2", "q3"]:
        valid = df[column].dropna()

        print(f"\n{column.upper()}:")
        print("Available times:", len(valid))
        print("Average seconds:", round(valid.mean(), 3))
        print("Fastest seconds:", round(valid.min(), 3))
        print("Slowest seconds:", round(valid.max(), 3))


def main():
    df = load_data()

    dataset_overview(df)
    season_analysis(df)
    driver_analysis(df)
    constructor_analysis(df)
    grid_analysis(df)
    qualifying_analysis(df)

    print("\nExploratory Data Analysis completed successfully!")


if __name__ == "__main__":
    main()
