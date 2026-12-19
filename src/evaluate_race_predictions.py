
from pathlib import Path

import pandas as pd

from src.walk_forward_validation import (
    create_random_forest,
    SELECTED_FEATURES,
    TARGET,
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "f1_features.csv"
)

REPORT_DIR = BASE_DIR / "reports"

TEST_SEASONS = range(2022, 2027)


# --------------------------------------------------
# RACE-LEVEL METRICS
# --------------------------------------------------

def calculate_race_metrics(actual, predicted):

    actual = set(actual)
    predicted = set(predicted)

    hits = len(actual.intersection(predicted))

    return {
        "podium_hits": hits,
        "precision_at_3": hits / len(predicted),
        "recall_at_3": hits / len(actual),
        "exact_podium_match": int(actual == predicted),
        "at_least_2_correct": int(hits >= 2),
        "at_least_1_correct": int(hits >= 1),
    }


# --------------------------------------------------
# EVALUATE INDIVIDUAL RACE
# --------------------------------------------------

def evaluate_race(race_df):

    actual_podium = (
        race_df.loc[
            race_df[TARGET] == 1,
            "driver_id",
        ].tolist()
    )

    if len(actual_podium) != 3:
        raise ValueError(
            "Race must contain exactly 3 actual podium drivers."
        )

    if race_df["driver_id"].duplicated().any():
        raise ValueError(
            "Duplicate drivers found in race."
        )

    # Machine Learning ranking

    model_ranking = race_df.sort_values(
        by=["top_3_probability", "driver_id"],
        ascending=[False, True],
    )

    model_podium = (
        model_ranking.head(3)["driver_id"].tolist()
    )

    # Starting grid baseline
    # Grid 0 represents a non-standard starting position.

    grid_ranking = race_df.copy()

    grid_ranking["baseline_grid"] = (
        grid_ranking["grid"].where(
            grid_ranking["grid"] > 0,
            float("inf"),
        )
    )

    grid_ranking = grid_ranking.sort_values(
        by=["baseline_grid", "driver_id"],
        ascending=[True, True],
    )

    grid_podium = (
        grid_ranking.head(3)["driver_id"].tolist()
    )

    return [
        {
            "strategy": "Random Forest - 6 features",
            **calculate_race_metrics(
                actual_podium,
                model_podium,
            ),
        },
        {
            "strategy": "Grid Baseline",
            **calculate_race_metrics(
                actual_podium,
                grid_podium,
            ),
        },
    ]


# --------------------------------------------------
# SUMMARY METRICS
# --------------------------------------------------

def summarize_results(results_df, group_columns):

    return (
        results_df.groupby(group_columns)
        .agg(
            total_races=("podium_hits", "size"),
            average_podium_hits=("podium_hits", "mean"),
            precision_at_3=("precision_at_3", "mean"),
            recall_at_3=("recall_at_3", "mean"),
            exact_podium_match=("exact_podium_match", "mean"),
            at_least_2_correct=("at_least_2_correct", "mean"),
            at_least_1_correct=("at_least_1_correct", "mean"),
        )
        .reset_index()
    )


# --------------------------------------------------
# WALK-FORWARD EVALUATION
# --------------------------------------------------

def main():

    df = pd.read_csv(DATA_PATH)

    results = []
    skipped_races = []

    print("=" * 80)
    print("RACE-LEVEL WALK-FORWARD EVALUATION")
    print("=" * 80)

    for test_season in TEST_SEASONS:

        train = df[
            df["season"] < test_season
        ].copy()

        test = df[
            df["season"] == test_season
        ].copy()

        if train.empty or test.empty:
            print(f"Skipping season {test_season}")
            continue

        model = create_random_forest()

        model.fit(
            train[SELECTED_FEATURES],
            train[TARGET],
        )

        test["top_3_probability"] = (
            model.predict_proba(
                test[SELECTED_FEATURES]
            )[:, 1]
        )

        race_groups = test.groupby(
            ["season", "round"]
        )

        print(f"\nTEST SEASON: {test_season}")
        print(f"Training records: {len(train)}")
        print(f"Testing records: {len(test)}")
        print(f"Total races: {race_groups.ngroups}")

        for (season, round_number), race_df in race_groups:

            race_name = race_df["race_name"].iloc[0]

            try:
                race_results = evaluate_race(race_df)

            except ValueError as error:

                skipped_races.append({
                    "season": season,
                    "round": round_number,
                    "race_name": race_name,
                    "reason": str(error),
                })

                print(
                    f"Skipped {race_name}: {error}"
                )

                continue

            for result in race_results:

                results.append({
                    "season": season,
                    "round": round_number,
                    "race_name": race_name,
                    "participants": len(race_df),
                    **result,
                })

    if not results:
        raise RuntimeError(
            "No valid race evaluation results."
        )

    results_df = pd.DataFrame(results)

    seasonal_summary = summarize_results(
        results_df,
        ["season", "strategy"],
    )

    overall_summary = summarize_results(
        results_df,
        ["strategy"],
    )

    overall_summary = overall_summary.sort_values(
        "average_podium_hits",
        ascending=False,
    )

    hit_distribution = pd.crosstab(
        results_df["strategy"],
        results_df["podium_hits"],
    ).reindex(
        columns=[0, 1, 2, 3],
        fill_value=0,
    )

    # Compare strategies race by race

    paired_results = results_df.pivot(
        index=["season", "round"],
        columns="strategy",
        values="podium_hits",
    )

    difference = (
        paired_results["Random Forest - 6 features"]
        - paired_results["Grid Baseline"]
    )

    comparison = pd.DataFrame([{
        "model_wins": int((difference > 0).sum()),
        "baseline_wins": int((difference < 0).sum()),
        "ties": int((difference == 0).sum()),
        "average_hit_improvement": difference.mean(),
    }])

    # --------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        REPORT_DIR / "race_level_evaluation.csv",
        index=False,
    )

    seasonal_summary.to_csv(
        REPORT_DIR / "race_level_seasonal_summary.csv",
        index=False,
    )

    overall_summary.to_csv(
        REPORT_DIR / "race_level_overall_summary.csv",
        index=False,
    )

    comparison.to_csv(
        REPORT_DIR / "race_level_baseline_comparison.csv",
        index=False,
    )

    pd.DataFrame(
        skipped_races,
        columns=[
            "season",
            "round",
            "race_name",
            "reason",
        ],
    ).to_csv(
        REPORT_DIR / "race_level_skipped_races.csv",
        index=False,
    )

    report_path = (
        REPORT_DIR / "race_level_evaluation.txt"
    )

    sections = {
        "RESULTS BY SEASON": seasonal_summary,
        "OVERALL PERFORMANCE": overall_summary,
        "PODIUM HIT DISTRIBUTION": hit_distribution,
        "MODEL VS GRID BASELINE": comparison,
    }

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "RACE-LEVEL WALK-FORWARD EVALUATION\n"
        )

        file.write("=" * 80 + "\n")

        for title, table in sections.items():

            formatted = table.to_string(
                index=(title == "PODIUM HIT DISTRIBUTION"),
                float_format=lambda x: f"{x:.4f}",
            )

            print("\n" + "=" * 80)
            print(title)
            print("=" * 80)
            print(formatted)

            file.write(f"\n\n{title}\n\n")
            file.write(formatted)

        file.write(
            f"\n\nSkipped races: {len(skipped_races)}\n"
        )

    print(f"\nSkipped races: {len(skipped_races)}")
    print(f"Report saved: {report_path}")

    print("\nRACE-LEVEL EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
