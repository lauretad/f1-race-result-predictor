from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed/f1_features.csv")
REPORT_DIR = Path("reports")

TARGET = "top_3"
THRESHOLD = 0.50

ALL_FEATURES = [
    "season",
    "round",
    "grid",
    "grid_is_zero",
    "best_qualifying_time",
    "driver_avg_finish",
    "driver_last_3_avg",
    "driver_last_3_points_avg",
    "driver_previous_points",
    "constructor_avg_finish",
]

SELECTED_FEATURES = [
    "grid",
    "best_qualifying_time",
    "driver_avg_finish",
    "driver_last_3_avg",
    "driver_last_3_points_avg",
    "driver_previous_points",
]


def create_logistic_regression():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def create_random_forest():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=500,
                    max_depth=None,
                    min_samples_split=4,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
    }


def main():
    df = pd.read_csv(DATA_PATH)

    results = []

    test_seasons = range(2022, 2027)

    print("=" * 70)
    print("WALK-FORWARD VALIDATION")
    print("=" * 70)

    for test_season in test_seasons:
        train = df[df["season"] < test_season].copy()
        test = df[df["season"] == test_season].copy()

        if train.empty or test.empty:
            print(f"Skipping season {test_season}: missing data")
            continue

        y_train = train[TARGET]
        y_test = test[TARGET]

        print(f"\nTRAIN: 2018-{test_season - 1}")
        print(f"TEST: {test_season}")
        print(f"Training records: {len(train)}")
        print(f"Test records: {len(test)}")
        print(f"Actual Top 3: {int(y_test.sum())}")

        experiments = [
            (
                "Logistic Regression - 10 features",
                create_logistic_regression(),
                ALL_FEATURES,
            ),
            (
                "Random Forest - 10 features",
                create_random_forest(),
                ALL_FEATURES,
            ),
            (
                "Random Forest - 6 features",
                create_random_forest(),
                SELECTED_FEATURES,
            ),
        ]

        for name, model, features in experiments:
            metrics = evaluate(
                model,
                train[features],
                test[features],
                y_train,
                y_test,
            )

            results.append(
                {
                    "test_season": test_season,
                    "training_records": len(train),
                    "test_records": len(test),
                    "model": name,
                    "threshold": THRESHOLD,
                    **metrics,
                }
            )

            print(
                f"{name}: "
                f"F1={metrics['f1']:.4f}, "
                f"Precision={metrics['precision']:.4f}, "
                f"Recall={metrics['recall']:.4f}, "
                f"ROC-AUC={metrics['roc_auc']:.4f}"
            )

    comparison = pd.DataFrame(results)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORT_DIR / "walk_forward_validation.csv"
    txt_path = REPORT_DIR / "walk_forward_validation.txt"

    comparison.to_csv(csv_path, index=False)

    summary = (
        comparison.groupby("model")[
            ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        ]
        .mean()
        .sort_values("f1", ascending=False)
    )

    with open(txt_path, "w", encoding="utf-8") as file:
        file.write("WALK-FORWARD VALIDATION RESULTS\n")
        file.write("=" * 70 + "\n\n")
        file.write("RESULTS BY SEASON\n\n")
        file.write(comparison.to_string(index=False))
        file.write("\n\nAVERAGE PERFORMANCE BY MODEL\n\n")
        file.write(summary.to_string())
        file.write("\n")

    print("\n" + "=" * 70)
    print("AVERAGE PERFORMANCE BY MODEL")
    print("=" * 70)
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

    print(f"\nCSV saved: {csv_path}")
    print(f"Report saved: {txt_path}")
    print("\nWALK-FORWARD VALIDATION COMPLETED!")


if __name__ == "__main__":
    main()
