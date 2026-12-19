
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def load_data():
    race = pd.read_csv(RAW / "race_results.csv")
    qualifying = pd.read_csv(RAW / "qualifying_results.csv")

    return race, qualifying


def clean_data(race, qualifying):
    # Convert dates
    race["race_date"] = pd.to_datetime(race["race_date"])
    qualifying["race_date"] = pd.to_datetime(
        qualifying["race_date"]
    )

    # Convert qualifying times to numeric seconds
    for column in ["q1", "q2", "q3"]:
        qualifying[column] = pd.to_timedelta(
            "00:" + qualifying[column],
            errors="coerce"
        ).dt.total_seconds()

    return race, qualifying



def merge_data(race, qualifying):
    keys = ["season", "round", "driver_id"]

    # Remove empty qualifying columns from race results
    race = race.drop(columns=["q1", "q2", "q3"])

    # Merge race results with qualifying times
    merged = race.merge(
        qualifying[keys + ["q1", "q2", "q3"]],
        on=keys,
        how="left",
        validate="one_to_one"
    )

    return merged

def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    race, qualifying = load_data()

    race, qualifying = clean_data(
        race, qualifying
    )

    merged = merge_data(race, qualifying)

    output = PROCESSED / "f1_merged.csv"
    merged.to_csv(output, index=False)

    print("ETL completed successfully!")
    print(f"Rows: {len(merged)}")
    print(f"Columns: {len(merged.columns)}")
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
