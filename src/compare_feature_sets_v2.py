
from pathlib import Path

import pandas as pd

from src.walk_forward_validation import (
    create_random_forest,
    SELECTED_FEATURES,
    ALL_FEATURES,
    TARGET,
)

from src.feature_engineering_v2 import NEW_FEATURES

from src.evaluate_race_predictions import (
    calculate_race_metrics,
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data/processed/f1_features_v2.csv"
)

REPORT_DIR = BASE_DIR / "reports"

TEST_SEASONS = range(2022, 2027)


# --------------------------------------------------
# FEATURE SETS
# --------------------------------------------------

FEATURE_SETS = {

    "A - V1 Selected": SELECTED_FEATURES,

    "B - Relative Qualifying": [
        "grid",
        "qualifying_gap_to_fastest",
        "qualifying_gap_percentage",
        "qualifying_rank",
        "qualifying_missing",
    ],

    "C - Driver Form": [
        "grid",
        "driver_avg_finish",
        "driver_last_3_avg",
        "driver_last_5_avg",
        "driver_last_5_podium_rate",
        "driver_season_avg_finish",
        "driver_season_points",
    ],

    "D - Driver Constructor Circuit": [
        "grid",
        "driver_avg_finish",
        "driver_last_3_avg",
        "driver_last_5_avg",
        "driver_last_5_podium_rate",
        "driver_season_avg_finish",
        "driver_season_points",
        "constructor_avg_finish",
        "constructor_last_5_avg",
        "driver_circuit_avg_finish",
    ],

    "E - V2 Selected": [
        "grid",
        "qualifying_gap_to_fastest",
        "qualifying_gap_percentage",
        "qualifying_rank",
        "qualifying_missing",
        "driver_avg_finish",
        "driver_last_3_avg",
        "driver_last_5_avg",
        "driver_last_5_podium_rate",
        "driver_season_avg_finish",
        "driver_season_points",
        "constructor_last_5_avg",
        "driver_circuit_avg_finish",
    ],

    "F - V2 All Features": (
        ALL_FEATURES + NEW_FEATURES
    ),
}


# --------------------------------------------------
# RACE EVALUATION
# --------------------------------------------------

def evaluate_rankings(test, strategy, feature_count):

    results = []

    for (season, round_number), race in test.groupby(
        ["season", "round"]
    ):

        actual = race.loc[
            race[TARGET] == 1,
            "driver_id",
        ].tolist()

        if len(actual) != 3:
            raise ValueError(
                f"Invalid podium: {season}, "
                f"round {round_number}"
            )

        if race["driver_id"].duplicated().any():
            raise ValueError(
                "Duplicate drivers found."
            )

        predicted = (
            race.sort_values(
                ["ranking_score", "driver_id"],
                ascending=[False, True],
            )
            .head(3)["driver_id"]
            .tolist()
        )

        metrics = calculate_race_metrics(
            actual,
            predicted,
        )

        results.append({
            "season": season,
            "round": round_number,
            "race_name": race["race_name"].iloc[0],
            "strategy": strategy,
            "feature_count": feature_count,
            **metrics,
        })

    return results


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

def summarize(results, groups):

    return (
        results.groupby(groups)
        .agg(
            total_races=("podium_hits", "size"),
            average_podium_hits=("podium_hits", "mean"),
            precision_at_3=("precision_at_3", "mean"),
            exact_podium_match=("exact_podium_match", "mean"),
            at_least_2_correct=("at_least_2_correct", "mean"),
        )
        .reset_index()
        .sort_values(
            "precision_at_3",
            ascending=False,
        )
    )


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    df = pd.read_csv(DATA_PATH)

    results = []

    print("=" * 80)
    print("FEATURE SET COMPARISON V2")
    print("=" * 80)

    for name, features in FEATURE_SETS.items():

        missing = set(features) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name}: Missing features {missing}"
            )

        if len(features) != len(set(features)):
            raise ValueError(
                f"{name}: Duplicate features"
            )

        print(f"{name}: {len(features)} features")

    for test_season in TEST_SEASONS:

        train = df[
            df["season"] < test_season
        ].copy()

        test = df[
            df["season"] == test_season
        ].copy()

        if train.empty or test.empty:
            raise ValueError(
                f"Missing data for season {test_season}"
            )

        print("\n" + "=" * 80)
        print(f"TEST SEASON: {test_season}")
        print("=" * 80)

        # Grid baseline

        baseline = test.copy()

        baseline["ranking_score"] = (
            -baseline["grid"].where(
                baseline["grid"] > 0,
                float("inf"),
            )
        )

        baseline_results = evaluate_rankings(
            baseline,
            "Grid Baseline",
            1,
        )

        results.extend(baseline_results)

        baseline_precision = pd.DataFrame(
            baseline_results
        )["precision_at_3"].mean()

        print(
            f"Grid Baseline: "
            f"Precision@3={baseline_precision:.4f}"
        )

        # Machine learning experiments

        for name, features in FEATURE_SETS.items():

            model = create_random_forest()

            model.fit(
                train[features],
                train[TARGET],
            )

            scored = test.copy()

            scored["ranking_score"] = (
                model.predict_proba(
                    scored[features]
                )[:, 1]
            )

            experiment_results = evaluate_rankings(
                scored,
                name,
                len(features),
            )

            results.extend(experiment_results)

            experiment_df = pd.DataFrame(
                experiment_results
            )

            precision = experiment_df[
                "precision_at_3"
            ].mean()

            exact_match = experiment_df[
                "exact_podium_match"
            ].mean()

            print(
                f"{name}: "
                f"Precision@3={precision:.4f}, "
                f"Exact Match={exact_match:.4f}, "
                f"vs Baseline="
                f"{precision - baseline_precision:+.4f}"
            )

    results_df = pd.DataFrame(results)

    overall = summarize(
        results_df,
        ["strategy", "feature_count"],
    )

    seasonal = summarize(
        results_df,
        ["season", "strategy", "feature_count"],
    )

    baseline_precision = overall.loc[
        overall["strategy"] == "Grid Baseline",
        "precision_at_3",
    ].iloc[0]

    overall["improvement_vs_baseline_pp"] = (
        overall["precision_at_3"]
        - baseline_precision
    ) * 100

    stability = (
        seasonal.groupby("strategy")
        ["precision_at_3"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )

    # Paired comparison against baseline

    paired = results_df.pivot(
        index=["season", "round"],
        columns="strategy",
        values="podium_hits",
    )

    comparisons = []

    for strategy in FEATURE_SETS:

        difference = (
            paired[strategy]
            - paired["Grid Baseline"]
        )

        comparisons.append({
            "strategy": strategy,
            "wins": int((difference > 0).sum()),
            "losses": int((difference < 0).sum()),
            "ties": int((difference == 0).sum()),
            "average_hit_improvement": difference.mean(),
        })

    comparison_df = pd.DataFrame(comparisons)

    # Save reports

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        REPORT_DIR / "feature_sets_v2_race_results.csv",
        index=False,
    )

    overall.to_csv(
        REPORT_DIR / "feature_sets_v2_overall.csv",
        index=False,
    )

    seasonal.to_csv(
        REPORT_DIR / "feature_sets_v2_seasonal.csv",
        index=False,
    )

    stability.to_csv(
        REPORT_DIR / "feature_sets_v2_stability.csv",
        index=False,
    )

    comparison_df.to_csv(
        REPORT_DIR / "feature_sets_v2_baseline.csv",
        index=False,
    )

    sections = {
        "OVERALL PERFORMANCE": overall,
        "SEASONAL PERFORMANCE": seasonal,
        "PERFORMANCE STABILITY": stability,
        "PAIRED BASELINE COMPARISON": comparison_df,
    }

    report_path = (
        REPORT_DIR / "feature_sets_v2_comparison.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        for title, table in sections.items():

            formatted = table.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )

            print("\n" + "=" * 80)
            print(title)
            print("=" * 80)
            print(formatted)

            file.write(f"\n{title}\n")
            file.write("=" * 80 + "\n")
            file.write(formatted + "\n")

    print(f"\nReport saved: {report_path}")

    print(
        "\nFEATURE SET COMPARISON V2 COMPLETED!"
    )


if __name__ == "__main__":
    main()
