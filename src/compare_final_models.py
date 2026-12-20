from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("data/processed/f1_features.csv")
REPORT_DIR = Path("reports")
MODEL_DIR = Path("models")

TARGET = "top_3"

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


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------


def load_data():
    df = pd.read_csv(DATA_PATH)

    train = df[df["season"] <= 2025].copy()
    test = df[df["season"] == 2026].copy()

    X_train_all = train[ALL_FEATURES]
    X_test_all = test[ALL_FEATURES]

    X_train_selected = train[SELECTED_FEATURES]
    X_test_selected = test[SELECTED_FEATURES]

    y_train = train[TARGET]
    y_test = test[TARGET]

    print("=" * 60)
    print("FINAL MODEL COMPARISON - SEASON 2026")
    print("=" * 60)
    print(f"Training records: {len(train)}")
    print(f"Test records: {len(test)}")
    print(f"Actual Top 3 records: {y_test.sum()}")

    return (
        X_train_all,
        X_test_all,
        X_train_selected,
        X_test_selected,
        y_train,
        y_test,
    )


# --------------------------------------------------
# MODEL PIPELINES
# --------------------------------------------------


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


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------


def evaluate_model(name, pipeline, X_train, X_test, y_train, y_test, threshold):

    print(f"\nTraining: {name}")

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    results = {
        "model": name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }

    return results


# --------------------------------------------------
# MAIN
# --------------------------------------------------


def main():

    (
        X_train_all,
        X_test_all,
        X_train_selected,
        X_test_selected,
        y_train,
        y_test,
    ) = load_data()

    logistic_threshold = float(
        (MODEL_DIR / "decision_threshold.txt").read_text().strip()
    )

    rf_threshold = float(
        (MODEL_DIR / "random_forest_threshold.txt").read_text().strip()
    )

    selected_rf_threshold = float(
        (MODEL_DIR / "selected_random_forest_threshold.txt").read_text().strip()
    )

    experiments = [
        (
            "Logistic Regression - 10 features",
            create_logistic_regression(),
            X_train_all,
            X_test_all,
            0.50,
        ),
        (
            "Logistic Regression - 10 features",
            create_logistic_regression(),
            X_train_all,
            X_test_all,
            logistic_threshold,
        ),
        (
            "Random Forest - 10 features",
            create_random_forest(),
            X_train_all,
            X_test_all,
            0.50,
        ),
        (
            "Random Forest - 10 features",
            create_random_forest(),
            X_train_all,
            X_test_all,
            rf_threshold,
        ),
        (
            "Random Forest - 6 features",
            create_random_forest(),
            X_train_selected,
            X_test_selected,
            0.50,
        ),
        (
            "Random Forest - 6 features",
            create_random_forest(),
            X_train_selected,
            X_test_selected,
            selected_rf_threshold,
        ),
    ]

    results = []

    for name, pipeline, X_train, X_test, threshold in experiments:
        result = evaluate_model(
            name,
            pipeline,
            X_train,
            X_test,
            y_train,
            y_test,
            threshold,
        )

        results.append(result)

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="f1",
        ascending=False,
    ).reset_index(drop=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORT_DIR / "final_model_comparison.csv"
    txt_path = REPORT_DIR / "final_model_comparison.txt"

    comparison.to_csv(csv_path, index=False)

    with open(txt_path, "w", encoding="utf-8") as file:
        file.write("FINAL MODEL COMPARISON - SEASON 2026\n")
        file.write("=" * 70 + "\n\n")
        file.write(comparison.to_string(index=False, float_format="%.4f"))
        file.write("\n\n")

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    display_columns = [
        "model",
        "threshold",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nConfusion Matrix Counts")
    print(
        comparison[
            [
                "model",
                "threshold",
                "true_positives",
                "false_positives",
                "true_negatives",
                "false_negatives",
            ]
        ].to_string(index=False)
    )

    print(f"\nCSV saved: {csv_path}")
    print(f"Report saved: {txt_path}")
    print("\nFINAL MODEL COMPARISON COMPLETED!")


if __name__ == "__main__":
    main()
