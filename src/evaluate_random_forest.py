from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/processed/f1_features.csv")
THRESHOLD_PATH = Path("models/random_forest_threshold.txt")
MODEL_PATH = Path("models/random_forest_pipeline.joblib")
REPORT_PATH = Path("reports/final_random_forest_evaluation.txt")

FEATURES = [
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

TARGET = "top_3"

# 1. Load data
df = pd.read_csv(DATA_PATH)

train_df = df[df["season"] <= 2025].copy()
test_df = df[df["season"] == 2026].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

threshold = float(THRESHOLD_PATH.read_text(encoding="utf-8").strip())

print("=" * 60)
print("FINAL RANDOM FOREST EVALUATION - SEASON 2026")
print("=" * 60)

print(f"Decision threshold: {threshold:.4f}")
print(f"Training records: {len(X_train)}")
print(f"Test records: {len(X_test)}")
print(f"Actual Top 3 records: {y_test.sum()}")

# 2. Build pipeline
model = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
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

# 3. Train on 2018-2025
print("\nTraining final model...")
model.fit(X_train, y_train)

# 4. Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# 5. Evaluate both thresholds
results = []

for current_threshold in [0.50, threshold]:
    y_pred = (y_prob >= current_threshold).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)

    results.append(
        {
            "threshold": current_threshold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "confusion_matrix": cm,
            "predictions": y_pred,
        }
    )

    print("\n" + "-" * 50)
    print(f"THRESHOLD: {current_threshold:.4f}")
    print("-" * 50)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    print("\nClassification Report")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Confusion Matrix")
    print(cm)

# 6. Save final model
joblib.dump(model, MODEL_PATH)

# 7. Save report
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    file.write("FINAL RANDOM FOREST EVALUATION - 2026\n")
    file.write("=" * 50 + "\n")

    for result in results:
        file.write(f"\nTHRESHOLD: {result['threshold']:.4f}\n")

        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            file.write(f"{metric}: {result[metric]:.4f}\n")

        file.write("\nConfusion Matrix:\n")
        file.write(str(result["confusion_matrix"]))
        file.write("\n")

print(f"\nModel saved: {MODEL_PATH}")
print(f"Report saved: {REPORT_PATH}")
print("\nFINAL RANDOM FOREST EVALUATION COMPLETED!")
