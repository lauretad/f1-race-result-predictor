
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def main():
    race = pd.read_csv(RAW / "race_results.csv")
    qualifying = pd.read_csv(RAW / "qualifying_results.csv")
    merged = pd.read_csv(PROCESSED / "f1_merged.csv")
    merged["race_date"] = pd.to_datetime(merged["race_date"])

    keys = ["season", "round", "driver_id"]

    print("\n1. ROW COUNT")
    print("Original race rows:", len(race))
    print("Merged rows:", len(merged))
    print("Rows preserved:", len(race) == len(merged))

    print("\n2. DUPLICATE CHECK")
    duplicates = merged.duplicated(subset=keys).sum()
    print("Duplicate race-driver records:", duplicates)

    print("\n3. QUALIFYING MATCH")
    qualifying_keys = qualifying[keys].drop_duplicates()

    comparison = race[keys].merge(
        qualifying_keys,
        on=keys,
        how="left",
        indicator=True
    )

    matched = (comparison["_merge"] == "both").sum()
    unmatched = (comparison["_merge"] == "left_only").sum()

    print("Matched qualifying records:", matched)
    print("Without qualifying records:", unmatched)

    print("\n4. QUALIFYING TIME CHECK")
    for column in ["q1", "q2", "q3"]:
        values = pd.to_numeric(merged[column], errors="coerce")

        print(f"\n{column.upper()}")
        print("Missing:", values.isna().sum())
        print("Minimum seconds:", values.min())
        print("Maximum seconds:", values.max())

    print("\n5. DATA TYPES")
    print(merged[["season", "round", "race_date", "q1", "q2", "q3"]].dtypes)

    print("\n6. FINAL VALIDATION")
    print("Rows preserved:", len(race) == len(merged))
    print("No duplicate keys:", duplicates == 0)
    print("Correct number of columns:", len(merged.columns) == 21)
    print("\nValidation completed.")


if __name__ == "__main__":
    main()
