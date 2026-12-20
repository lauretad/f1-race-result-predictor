"""Generate deterministic synthetic race data for CI testing."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OUTPUT = ROOT / "tests" / "fixtures" / "synthetic_f1.csv"

PRODUCTION_DATA = ROOT / "data" / "processed" / "f1_merged.csv"

SEASONS = [2025, 2026]

DRIVERS = [
    ("max_verstappen", "VER", "Max Verstappen", "red_bull", "Red Bull"),
    ("norris", "NOR", "Lando Norris", "mclaren", "McLaren"),
    ("leclerc", "LEC", "Charles Leclerc", "ferrari", "Ferrari"),
    ("piastri", "PIA", "Oscar Piastri", "mclaren", "McLaren"),
    ("russell", "RUS", "George Russell", "mercedes", "Mercedes"),
    ("hamilton", "HAM", "Lewis Hamilton", "ferrari", "Ferrari"),
]

CIRCUITS = [
    ("albert_park", "Synthetic Circuit A"),
    ("synthetic_b", "Synthetic Circuit B"),
    ("synthetic_c", "Synthetic Circuit C"),
    ("synthetic_d", "Synthetic Circuit D"),
    ("synthetic_e", "Synthetic Circuit E"),
]

POINTS = [25.0, 18.0, 15.0, 12.0, 10.0, 8.0]


def generate_dataset() -> pd.DataFrame:
    """Create synthetic race records without external API calls."""

    records = []

    for season in SEASONS:
        for round_number, circuit in enumerate(CIRCUITS, start=1):
            circuit_id, circuit_name = circuit

            race_date = date(season, 3, 1) + timedelta(days=(round_number - 1) * 14)

            for index, driver in enumerate(DRIVERS):
                (
                    driver_id,
                    driver_code,
                    driver_name,
                    constructor_id,
                    constructor_name,
                ) = driver

                position = (index + round_number + season - 2025) % len(DRIVERS) + 1

                grid = index + 1

                qualifying_time = 89.0 + index * 0.25 + round_number * 0.1

                q1 = round(qualifying_time + 0.3, 3)
                q2 = round(qualifying_time + 0.1, 3)
                q3 = round(qualifying_time, 3)

                # Synthetic pit-lane start.
                if round_number == 3 and index == 5:
                    grid = 0

                # Synthetic missing qualifying data.
                if round_number == 4 and index == 5:
                    q1 = None
                    q2 = None
                    q3 = None

                records.append(
                    {
                        "season": season,
                        "round": round_number,
                        "race_name": f"Synthetic Race {round_number}",
                        "race_date": race_date.isoformat(),
                        "circuit_id": circuit_id,
                        "circuit_name": circuit_name,
                        "country": "Synthetic Country",
                        "driver_id": driver_id,
                        "driver_code": driver_code,
                        "driver_name": driver_name,
                        "constructor_id": constructor_id,
                        "constructor_name": constructor_name,
                        "position": position,
                        "grid": grid,
                        "points": POINTS[position - 1],
                        "status": "Finished",
                        "laps": 58,
                        "fastest_lap_rank": float(position),
                        "q1": q1,
                        "q2": q2,
                        "q3": q3,
                    }
                )

    return pd.DataFrame(records)


def save_dataset(output_path: Path) -> pd.DataFrame:
    """Save synthetic data without overwriting production data."""

    output_path = output_path.resolve()

    if output_path == PRODUCTION_DATA.resolve():
        raise ValueError("Refusing to overwrite the production dataset.")

    df = generate_dataset()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic F1 data for CI testing."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    df = save_dataset(args.output)

    print("=" * 60)
    print("SYNTHETIC CI DATASET GENERATED")
    print("=" * 60)

    print(f"Output: {args.output.resolve()}")
    print(f"Records: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Seasons: {df['season'].nunique()}")
    print(f"Drivers: {df['driver_id'].nunique()}")
    print(f"Constructors: {df['constructor_id'].nunique()}")
    print(f"Circuits: {df['circuit_id'].nunique()}")

    print(
        "Races:",
        df[["season", "round"]].drop_duplicates().shape[0],
    )

    print(f"Pit-lane starts: {(df['grid'] == 0).sum()}")
    print(f"Missing qualifying records: {df['q1'].isna().sum()}")

    print(
        "Duplicate records:",
        df.duplicated(["season", "round", "driver_id"]).sum(),
    )


if __name__ == "__main__":
    main()
