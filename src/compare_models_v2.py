
from pathlib import Path

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)

from src.walk_forward_validation import (
    create_logistic_regression,
    create_random_forest,
    TARGET,
)

from src.compare_feature_sets_v2 import (
    FEATURE_SETS,
    evaluate_rankings,
    summarize,
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data/processed/f1_features_v2.csv"
)

REPORT_DIR = BASE_DIR / "reports"

TEST_SEASONS = range(2022, 2027)

FEATURES = FEATURE_SETS["E - V2 Selected"]


# --------------------------------------------------
# 1. MODEL DEFINITIONS
# --------------------------------------------------

def create_extra_trees():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),

        ("model", ExtraTreesClassifier(
            n_estimators=500,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def create_gradient_boosting():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),

        ("model", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=42,
        )),
    ])


def create_hist_gradient_boosting():

    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )


MODEL_FACTORIES = {
    "Logistic Regression V2":
        create_logistic_regression,

    "Random Forest V2":
        create_random_forest,

    "Extra Trees V2":
        create_extra_trees,

    "Gradient Boosting V2":
        create_gradient_boosting,

    "HistGradientBoosting V2":
        create_hist_gradient_boosting,
}


# --------------------------------------------------
# 2. WALK-FORWARD MODEL COMPARISON
# --------------------------------------------------

def main():

    df = pd.read_csv(DATA_PATH)

    results = []

    print("=" * 80)
    print("ADVANCED MODEL COMPARISON V2")
    print("=" * 80)

    print(f"\nSelected features: {len(FEATURES)}")

    for feature in FEATURES:
        print(f" - {feature}")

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

        # ------------------------------------------
        # GRID BASELINE
        # ------------------------------------------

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
            f"\nGrid Baseline: "
            f"Precision@3={baseline_precision:.4f}"
        )

        # ------------------------------------------
        # MACHINE LEARNING MODELS
        # ------------------------------------------

        for name, factory in MODEL_FACTORIES.items():

            model = factory()

            model.fit(
                train[FEATURES],
                train[TARGET],
            )

            scored = test.copy()

            scored["ranking_score"] = (
                model.predict_proba(
                    scored[FEATURES]
                )[:, 1]
            )

            model_results = evaluate_rankings(
                scored,
                name,
                len(FEATURES),
            )

            results.extend(model_results)

            model_df = pd.DataFrame(
                model_results
            )

            precision = model_df[
                "precision_at_3"
            ].mean()

            exact_match = model_df[
                "exact_podium_match"
            ].mean()

            print(
                f"{name}: "
                f"Precision@3={precision:.4f}, "
                f"Exact Match={exact_match:.4f}, "
                f"vs Baseline="
                f"{precision - baseline_precision:+.4f}"
            )

    # --------------------------------------------------
    # 3. OVERALL AND SEASONAL RESULTS
    # --------------------------------------------------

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

    # --------------------------------------------------
    # 4. PAIRED BASELINE COMPARISON
    # --------------------------------------------------

    paired = results_df.pivot(
        index=["season", "round"],
        columns="strategy",
        values="podium_hits",
    )

    comparisons = []

    for strategy in MODEL_FACTORIES:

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

    comparison_df = pd.DataFrame(
        comparisons
    ).sort_values(
        "average_hit_improvement",
        ascending=False,
    )

    # --------------------------------------------------
    # 5. PODIUM HIT DISTRIBUTION
    # --------------------------------------------------

    hit_distribution = pd.crosstab(
        results_df["strategy"],
        results_df["podium_hits"],
    ).reindex(
        columns=[0, 1, 2, 3],
        fill_value=0,
    )

    # --------------------------------------------------
    # 6. SAVE REPORTS
    # --------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        REPORT_DIR / "model_comparison_v2_race_results.csv",
        index=False,
    )

    overall.to_csv(
        REPORT_DIR / "model_comparison_v2_overall.csv",
        index=False,
    )

    seasonal.to_csv(
        REPORT_DIR / "model_comparison_v2_seasonal.csv",
        index=False,
    )

    stability.to_csv(
        REPORT_DIR / "model_comparison_v2_stability.csv",
        index=False,
    )

    comparison_df.to_csv(
        REPORT_DIR / "model_comparison_v2_baseline.csv",
        index=False,
    )

    hit_distribution.to_csv(
        REPORT_DIR / "model_comparison_v2_hit_distribution.csv"
    )

    sections = {
        "OVERALL PERFORMANCE": overall,
        "SEASONAL PERFORMANCE": seasonal,
        "PERFORMANCE STABILITY": stability,
        "PAIRED BASELINE COMPARISON": comparison_df,
        "PODIUM HIT DISTRIBUTION": hit_distribution,
    }

    report_path = (
        REPORT_DIR / "model_comparison_v2.txt"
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

    print(
        "\nADVANCED MODEL COMPARISON V2 COMPLETED!"
    )


if __name__ == "__main__":
    main()
