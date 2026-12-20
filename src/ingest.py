"""Download race and qualifying data from Jolpica and save normalized CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.api import JolpicaClient

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def flatten_races(
    races: list[dict[str, Any]], season: int, result_key: str
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    for race in races:
        circuit = race.get("Circuit", {})
        location = circuit.get("Location", {})
        for item in race.get(result_key, []):
            driver = item.get("Driver", {})
            constructor = item.get("Constructor", {})
            records.append(
                {
                    "season": int(race.get("season", season)),
                    "round": int(race.get("round", 0)),
                    "race_name": race.get("raceName"),
                    "race_date": race.get("date"),
                    "circuit_id": circuit.get("circuitId"),
                    "circuit_name": circuit.get("circuitName"),
                    "country": location.get("country"),
                    "driver_id": driver.get("driverId"),
                    "driver_code": driver.get("code"),
                    "driver_name": " ".join(
                        x
                        for x in [driver.get("givenName"), driver.get("familyName")]
                        if x
                    ),
                    "constructor_id": constructor.get("constructorId"),
                    "constructor_name": constructor.get("name"),
                    "position": item.get("position"),
                    "grid": item.get("grid"),
                    "points": item.get("points"),
                    "status": item.get("status"),
                    "laps": item.get("laps"),
                    "fastest_lap_rank": (item.get("FastestLap") or {}).get("rank"),
                    "q1": item.get("Q1"),
                    "q2": item.get("Q2"),
                    "q3": item.get("Q3"),
                }
            )
    return records


def download(start_year: int, end_year: int) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    client = JolpicaClient()
    result_rows: list[dict[str, Any]] = []
    qualifying_rows: list[dict[str, Any]] = []

    for season in range(start_year, end_year + 1):
        print(f"Downloading {season} race results...")
        try:
            races = client.get_season_table(season, "results")
            result_rows.extend(flatten_races(races, season, "Results"))
            print(
                f"  race-result records: {sum(len(r.get('Results', [])) for r in races)}"
            )
        except Exception as exc:
            print(f"  WARNING: results for {season} could not be downloaded: {exc}")

        print(f"Downloading {season} qualifying...")
        try:
            races = client.get_season_table(season, "qualifying")
            qualifying_rows.extend(flatten_races(races, season, "QualifyingResults"))
            print(
                f"  qualifying records: {sum(len(r.get('QualifyingResults', [])) for r in races)}"
            )
        except Exception as exc:
            print(f"  WARNING: qualifying for {season} could not be downloaded: {exc}")

    results_df = pd.DataFrame(result_rows)
    qualifying_df = pd.DataFrame(qualifying_rows)

    if not results_df.empty:
        results_df.to_csv(RAW_DIR / "race_results.csv", index=False)
    if not qualifying_df.empty:
        qualifying_df.to_csv(RAW_DIR / "qualifying_results.csv", index=False)

    print("\\nIngestion complete.")
    print(f"Race result rows: {len(results_df):,}")
    print(f"Qualifying rows:  {len(qualifying_df):,}")
    print(f"Files saved to:   {RAW_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download historical F1 data from Jolpica."
    )
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2026)
    args = parser.parse_args()

    if args.start_year > args.end_year:
        parser.error("--start-year must be less than or equal to --end-year")

    download(args.start_year, args.end_year)


if __name__ == "__main__":
    main()
