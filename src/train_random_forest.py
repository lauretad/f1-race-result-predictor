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

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

DATA_PATH = Path("data/processed/f1_features.csv")
MODEL_PATH = Path("models/random_forest_pipeline.joblib")
REPORT_PATH = Path("reports/random_forest_evaluation.txt")

# --------------------------------------------------
# 2. FEATURES AND TARGET
# --------------------------------------------------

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

# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

train_df = df[df["season"] <= 2025].copy()
test_df = df[df["season"] == 2026].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("=" * 60)
print("RANDOM FOREST - TRAINING")
print("=" * 60)

print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")
print(f"Training Top 3 records: {y_train.sum()}")
print(f"Testing Top 3 records: {y_test.sum()}")

# --------------------------------------------------
# 4. BUILD MODEL PIPELINE
# --------------------------------------------------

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

# --------------------------------------------------
# 5. TRAIN
# --------------------------------------------------

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

print("Training completed!")

# --------------------------------------------------
# 6. PREDICTIONS
# --------------------------------------------------

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# --------------------------------------------------
# 7. EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)

cm = confusion_matrix(y_test, y_pred)

print("\nMETRICS")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nCONFUSION MATRIX")
print(cm)

# --------------------------------------------------
# 8. FEATURE IMPORTANCE
# --------------------------------------------------

classifier = model.named_steps["classifier"]

importance = pd.DataFrame(
    {"feature": FEATURES, "importance": classifier.feature_importances_}
).sort_values("importance", ascending=False)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

# --------------------------------------------------
# 9. SAVE MODEL
# --------------------------------------------------

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

# --------------------------------------------------
# 10. SAVE REPORT
# --------------------------------------------------

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    file.write("RANDOM FOREST - SEASON 2026 EVALUATION\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Training records: {len(X_train)}\n")
    file.write(f"Testing records: {len(X_test)}\n\n")

    file.write("METRICS\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n")
    file.write(f"ROC-AUC: {roc_auc:.4f}\n")
    file.write(f"PR-AUC: {pr_auc:.4f}\n\n")

    file.write("CLASSIFICATION REPORT\n")
    file.write(classification_report(y_test, y_pred, zero_division=0))

    file.write("\nCONFUSION MATRIX\n")
    file.write(str(cm))

    file.write("\n\nFEATURE IMPORTANCE\n")
    file.write(importance.to_string(index=False))

print(f"\nModel saved: {MODEL_PATH}")
print(f"Report saved: {REPORT_PATH}")

print("\nRANDOM FOREST TRAINING COMPLETED!")
