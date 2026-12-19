
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    results = pd.read_csv(RAW_DIR / "race_results.csv")
    qualifying = pd.read_csv(
        RAW_DIR / "qualifying_results.csv"
    )

    return results, qualifying


def missing_values_report(df, name):
    report = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_percentage": (
            df.isna().mean().values * 100
        ).round(2),
    })

    report["dataset"] = name

    return report


def duplicate_report(df, name):
    exact_duplicates = int(df.duplicated().sum())

    # One driver should have one result per race.
    duplicate_keys = int(
        df.duplicated(
            subset=["season", "round", "driver_id"]
        ).sum()
    )

    return {
        "dataset": name,
        "exact_duplicates": exact_duplicates,
        "duplicate_race_driver_keys": duplicate_keys,
    }


def season_report(results, qualifying):
    race_summary = (
        results.groupby("season")
        .agg(
            race_result_records=("driver_id", "size"),
            races=("round", "nunique"),
            drivers=("driver_id", "nunique"),
            constructors=("constructor_id", "nunique"),
        )
    )

    qualifying_summary = (
        qualifying.groupby("season")
        .agg(
            qualifying_records=("driver_id", "size"),
            qualifying_races=("round", "nunique"),
            qualifying_drivers=("driver_id", "nunique"),
        )
    )

    report = race_summary.join(
        qualifying_summary,
        how="outer"
    ).fillna(0)

    report["record_difference"] = (
        report["race_result_records"]
        - report["qualifying_records"]
    )

    return report.reset_index()


def compare_race_drivers(results, qualifying):
    result_keys = results[
        ["season", "round", "driver_id"]
    ].drop_duplicates()

    qualifying_keys = qualifying[
        ["season", "round", "driver_id"]
    ].drop_duplicates()

    comparison = result_keys.merge(
        qualifying_keys,
        on=["season", "round", "driver_id"],
        how="outer",
        indicator=True,
    )

    missing_qualifying = comparison[
        comparison["_merge"] == "left_only"
    ].copy()

    missing_race_results = comparison[
        comparison["_merge"] == "right_only"
    ].copy()

    return missing_qualifying, missing_race_results


def main():
    print("=" * 55)
    print("F1 DATA QUALITY REPORT")
    print("=" * 55)

    results, qualifying = load_data()

    print("\n1. DATASET OVERVIEW")
    print(f"Race Results: {len(results):,} rows")
    print(f"Qualifying:   {len(qualifying):,} rows")

    print("\n2. MISSING VALUES")

    missing = pd.concat([
        missing_values_report(results, "race_results"),
        missing_values_report(qualifying, "qualifying"),
    ], ignore_index=True)

    print(
        missing[missing["missing_count"] > 0]
        .to_string(index=False)
    )

    print("\n3. DUPLICATE RECORDS")

    duplicates = pd.DataFrame([
        duplicate_report(results, "race_results"),
        duplicate_report(qualifying, "qualifying"),
    ])

    print(duplicates.to_string(index=False))

    print("\n4. DATA TYPES")
    print(results.dtypes.to_string())

    print("\n5. SEASON COVERAGE")

    seasons = season_report(results, qualifying)

    print(seasons.to_string(index=False))

    print("\n6. DRIVER AND RACE MATCHING")

    missing_q, missing_r = compare_race_drivers(
        results, qualifying
    )

    print(
        "Drivers with race results but no qualifying record:",
        len(missing_q)
    )

    print(
        "Drivers with qualifying but no race result:",
        len(missing_r)
    )

    # Save reports
    missing.to_csv(
        PROCESSED_DIR / "missing_values_report.csv",
        index=False
    )

    duplicates.to_csv(
        PROCESSED_DIR / "duplicates_report.csv",
        index=False
    )

    seasons.to_csv(
        PROCESSED_DIR / "season_coverage_report.csv",
        index=False
    )

    missing_q.to_csv(
        PROCESSED_DIR / "missing_qualifying_records.csv",
        index=False
    )

    missing_r.to_csv(
        PROCESSED_DIR / "missing_race_records.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print("QUALITY REPORT COMPLETED")
    print(f"Reports saved in: {PROCESSED_DIR}")
    print("=" * 55)


if __name__ == "__main__":
    main()
