
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def main():
    race = pd.read_csv(RAW / "race_results.csv")
    quali = pd.read_csv(RAW / "qualifying_results.csv")

    keys = ["season", "round", "driver_id"]

    # Find unmatched driver records
    comparison = race[keys].merge(
        quali[keys],
        on=keys,
        how="outer",
        indicator=True
    )

    missing_quali = comparison[
        comparison["_merge"] == "left_only"
    ]

    missing_race = comparison[
        comparison["_merge"] == "right_only"
    ]

    print("\n1. RACE RESULTS WITHOUT QUALIFYING")

    details = missing_quali.merge(
        race,
        on=keys,
        how="left"
    )

    print(
        details[
            keys + ["race_name", "driver_name",
                    "constructor_name", "grid", "status"]
        ].to_string(index=False)
    )

    print("\n2. QUALIFYING WITHOUT RACE RESULTS")

    details = missing_race.merge(
        quali,
        on=keys,
        how="left"
    )

    print(
        details[
            keys + ["race_name", "driver_name",
                    "constructor_name", "position",
                    "q1", "q2", "q3"]
        ].to_string(index=False)
    )

    print("\n3. QUALIFYING SESSION MISSING VALUES")

    for column in ["q1", "q2", "q3"]:
        print(f"\n{column.upper()} missing by season:")

        print(
            quali.groupby("season")[column]
            .apply(lambda x: x.isna().sum())
            .to_string()
        )

    print("\n4. DATASET DATE RANGE")

    print("First race:", race["race_date"].min())
    print("Last race: ", race["race_date"].max())

    print("\n5. QUALIFYING WITHOUT Q1")

    print(
        quali[quali["q1"].isna()][
            ["season", "round", "driver_name", "q1", "q2", "q3"]
        ].head(20).to_string(index=False)
    )

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
