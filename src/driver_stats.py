
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "f1_merged.csv"


def load_race_data():
    df = pd.read_csv(DATA_PATH)

    df["position"] = pd.to_numeric(
        df["position"], errors="coerce"
    )

    df["points"] = pd.to_numeric(
        df["points"], errors="coerce"
    )

    df = df.sort_values(
        ["season", "round", "driver_id"]
    ).reset_index(drop=True)

    return df


def get_driver_names():
    df = load_race_data()

    return sorted(
        df["driver_name"].dropna().unique().tolist()
    )


def get_driver_stats(driver_name):
    df = load_race_data()

    driver_data = df[
        df["driver_name"] == driver_name
    ].copy()

    if driver_data.empty:
        raise ValueError(f"Driver not found: {driver_name}")

    positions = driver_data["position"]
    points = driver_data["points"]

    stats = {
        "driver_avg_finish": float(positions.mean()),
        "driver_last_3_avg": float(
            positions.tail(3).mean()
        ),
        "driver_last_3_points_avg": float(
            points.tail(3).mean()
        ),
        "driver_previous_points": float(
            points.fillna(0).sum()
        ),
    }

    return stats
