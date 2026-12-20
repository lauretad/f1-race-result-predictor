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
MODEL_PATH = Path("models/selected_random_forest_pipeline.joblib")
THRESHOLD_PATH = Path("models/selected_random_forest_threshold.txt")
REPORT_PATH = Path("reports/final_selected_random_forest_evaluation.txt")

FEATURES = [
    "grid",
    "best_qualifying_time",
    "driver_avg_finish",
    "driver_last_3_avg",
    "driver_last_3_points_avg",
    "driver_previous_points",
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

# 2. Load selected threshold
threshold = float(THRESHOLD_PATH.read_text(encoding="utf-8").strip())

print("=" * 60)
print("FINAL SELECTED RANDOM FOREST - SEASON 2026")
print("=" * 60)

print(f"Decision threshold: {threshold:.4f}")
print(f"Training records: {len(X_train)}")
print(f"Test records: {len(X_test)}")
print(f"Actual Top 3 records: {y_test.sum()}")

# 3. Build final model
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

# 4. Train final model
print("\nTraining final model...")
model.fit(X_train, y_train)

# 5. Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# 6. Evaluate both thresholds
thresholds = [0.50, threshold]
report_lines = []

for current_threshold in thresholds:
    y_pred = (y_prob >= current_threshold).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)

    output = f"""
THRESHOLD: {current_threshold:.4f}
Accuracy: {accuracy:.4f}
Precision: {precision:.4f}
Recall: {recall:.4f}
F1 Score: {f1:.4f}
ROC-AUC: {roc_auc:.4f}
PR-AUC: {pr_auc:.4f}

CLASSIFICATION REPORT
{classification_report(y_test, y_pred, zero_division=0)}

CONFUSION MATRIX
{cm}
"""

    print("-" * 60)
    print(output)

    report_lines.append(output)

# 7. Save model and report
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    file.write("FINAL SELECTED RANDOM FOREST EVALUATION\n")
    file.write("=" * 60 + "\n")
    file.write(f"Training records: {len(X_train)}\n")
    file.write(f"Test records: {len(X_test)}\n")
    file.write(f"Threshold selected on 2025: {threshold:.4f}\n")
    file.write("\n".join(report_lines))

print(f"\nModel saved: {MODEL_PATH}")
print(f"Report saved: {REPORT_PATH}")
print("\nFINAL SELECTED MODEL EVALUATION COMPLETED!")
