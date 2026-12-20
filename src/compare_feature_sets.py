from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/processed/f1_features.csv")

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

GRID_ONLY = ["grid"]

SELECTED_FEATURES = [
    "grid",
    "best_qualifying_time",
    "driver_avg_finish",
    "driver_last_3_avg",
    "driver_last_3_points_avg",
    "driver_previous_points",
]

TARGET = "top_3"

df = pd.read_csv(DATA_PATH)

train_df = df[df["season"] <= 2024].copy()
val_df = df[df["season"] == 2025].copy()

y_train = train_df[TARGET]
y_val = val_df[TARGET]

feature_sets = {
    "Model A - All features": ALL_FEATURES,
    "Model B - Grid only": GRID_ONLY,
    "Model C - Selected features": SELECTED_FEATURES,
}

results = []

print("=" * 65)
print("RANDOM FOREST - FEATURE SET COMPARISON")
print("=" * 65)

print(f"Training records: {len(train_df)}")
print(f"Validation records: {len(val_df)}")

for model_name, features in feature_sets.items():
    print(f"\nTraining {model_name}...")

    X_train = train_df[features]
    X_val = val_df[features]

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=500,
                    min_samples_split=4,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_val)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "model": model_name,
        "features_count": len(features),
        "accuracy": accuracy_score(y_val, y_pred),
        "precision": precision_score(y_val, y_pred, zero_division=0),
        "recall": recall_score(y_val, y_pred, zero_division=0),
        "f1": f1_score(y_val, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_val, y_prob),
        "pr_auc": average_precision_score(y_val, y_prob),
    }

    results.append(metrics)

    print(f"Features: {len(features)}")
    print(f"F1 Score: {metrics['f1']:.4f}")

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)

print(results_df.round(4).to_string(index=False))

report_path = Path("reports/feature_set_comparison.txt")
report_path.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv("reports/feature_set_comparison.csv", index=False)

results_df.to_string(report_path, index=False)

print("\nReports saved:")
print("reports/feature_set_comparison.csv")
print("reports/feature_set_comparison.txt")

print("\nFEATURE SET COMPARISON COMPLETED!")
