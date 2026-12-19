
from pathlib import Path

import pandas as pd

from src.pairwise_ranker import PairwiseRanker

from src.compare_feature_sets_v2 import (
    FEATURE_SETS,
    evaluate_rankings,
    summarize,
)

from src.walk_forward_validation import (
    create_logistic_regression,
    create_random_forest,
    TARGET,
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data/processed/f1_features_v2.csv"
)

REPORT_DIR = BASE_DIR / "reports"

FEATURES = FEATURE_SETS["E - V2 Selected"]

TEST_SEASONS = range(2022, 2027)


def main():

    df = pd.read_csv(DATA_PATH)

    results = []

    print("=" * 80)
    print("PAIRWISE RANKING EVALUATION")
    print("=" * 80)

    for test_season in TEST_SEASONS:

        train = df[
            df["season"] < test_season
        ].copy()

        test = df[
            df["season"] == test_season
        ].copy()

        if train.empty or test.empty:

            raise ValueError(
                f"Missing data for {test_season}"
            )

        print("\n" + "=" * 80)
        print(f"TEST SEASON: {test_season}")
        print("=" * 80)

        print(f"Training records: {len(train)}")
        print(f"Testing records: {len(test)}")

        strategies = []

        # ------------------------------------------
        # GRID BASELINE
        # ------------------------------------------

        baseline_scores = (
            -test["grid"].where(
                test["grid"] > 0,
                float("inf"),
            )
        )

        strategies.append((
            "Grid Baseline",
            baseline_scores,
            1,
        ))

        # ------------------------------------------
        # LOGISTIC REGRESSION
        # ------------------------------------------

        logistic = create_logistic_regression()

        logistic.fit(
            train[FEATURES],
            train[TARGET],
        )

        strategies.append((
            "Logistic Regression V2",
            logistic.predict_proba(
                test[FEATURES]
            )[:, 1],
            len(FEATURES),
        ))

        # ------------------------------------------
        # RANDOM FOREST
        # ------------------------------------------

        forest = create_random_forest()

        forest.fit(
            train[FEATURES],
            train[TARGET],
        )

        strategies.append((
            "Random Forest V2",
            forest.predict_proba(
                test[FEATURES]
            )[:, 1],
            len(FEATURES),
        ))

        # ------------------------------------------
        # PAIRWISE RANKER
        # ------------------------------------------

        ranker = PairwiseRanker(FEATURES)

        ranker.fit(train)

        print(
            f"Training pairs: "
            f"{ranker.training_pairs}"
        )

        strategies.append((
            "Pairwise Ranker V2",
            ranker.predict_scores(test),
            len(FEATURES),
        ))

        # ------------------------------------------
        # RACE-LEVEL EVALUATION
        # ------------------------------------------

        for name, scores, feature_count in strategies:

            scored = test.copy()

            scored["ranking_score"] = scores

            race_results = evaluate_rankings(
                scored,
                name,
                feature_count,
            )

            results.extend(race_results)

            race_df = pd.DataFrame(
                race_results
            )

            precision = race_df[
                "precision_at_3"
            ].mean()

            exact_match = race_df[
                "exact_podium_match"
            ].mean()

            print(
                f"{name}: "
                f"Precision@3={precision:.4f}, "
                f"Exact Match={exact_match:.4f}"
            )

    # ----------------------------------------------
    # PERFORMANCE SUMMARY
    # ----------------------------------------------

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

    # ----------------------------------------------
    # PAIRED COMPARISON
    # ----------------------------------------------

    paired = results_df.pivot(
        index=["season", "round"],
        columns="strategy",
        values="podium_hits",
    )

    comparisons = []

    for strategy in [
        "Logistic Regression V2",
        "Random Forest V2",
        "Pairwise Ranker V2",
    ]:

        for reference in [
            "Grid Baseline",
            "Logistic Regression V2",
        ]:

            if strategy == reference:
                continue

            difference = (
                paired[strategy]
                - paired[reference]
            )

            comparisons.append({
                "strategy": strategy,
                "reference": reference,
                "wins": int((difference > 0).sum()),
                "losses": int((difference < 0).sum()),
                "ties": int((difference == 0).sum()),
                "average_hit_improvement":
                    difference.mean(),
            })

    comparison_df = pd.DataFrame(comparisons)

    hit_distribution = pd.crosstab(
        results_df["strategy"],
        results_df["podium_hits"],
    ).reindex(
        columns=[0, 1, 2, 3],
        fill_value=0,
    )

    # ----------------------------------------------
    # SAVE REPORTS
    # ----------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        REPORT_DIR / "pairwise_race_results.csv",
        index=False,
    )

    overall.to_csv(
        REPORT_DIR / "pairwise_overall.csv",
        index=False,
    )

    seasonal.to_csv(
        REPORT_DIR / "pairwise_seasonal.csv",
        index=False,
    )

    stability.to_csv(
        REPORT_DIR / "pairwise_stability.csv",
        index=False,
    )

    comparison_df.to_csv(
        REPORT_DIR / "pairwise_comparison.csv",
        index=False,
    )

    hit_distribution.to_csv(
        REPORT_DIR / "pairwise_hit_distribution.csv"
    )

    sections = {
        "OVERALL PERFORMANCE": overall,
        "SEASONAL PERFORMANCE": seasonal,
        "PERFORMANCE STABILITY": stability,
        "PAIRED COMPARISON": comparison_df,
        "PODIUM HIT DISTRIBUTION": hit_distribution,
    }

    report_path = (
        REPORT_DIR / "pairwise_evaluation.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        for title, table in sections.items():

            formatted = table.to_string(
                index=(
                    title == "PODIUM HIT DISTRIBUTION"
                ),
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

    print("\nPAIRWISE EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
