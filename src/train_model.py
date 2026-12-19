
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

DATA_PATH = Path("data/processed/f1_features.csv")
MODEL_PATH = Path("models/logistic_regression_pipeline.joblib")
REPORT_PATH = Path("reports/model_evaluation.txt")

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("F1 RACE RESULT PREDICTION - LOGISTIC REGRESSION")
print("=" * 60)


# --------------------------------------------------
# 3. SELECT FEATURES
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
    "constructor_avg_finish"
]

TARGET = "top_3"

X = df[FEATURES]
y = df[TARGET]


# --------------------------------------------------
# 4. TEMPORAL TRAIN / TEST SPLIT
# --------------------------------------------------

train_mask = df["season"] <= 2025
test_mask = df["season"] == 2026

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\n1. DATA SPLIT")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Training seasons: 2018-2025")
print("Testing season: 2026")


# --------------------------------------------------
# 5. BASELINE MODEL
# --------------------------------------------------

baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)

print("\n2. BASELINE MODEL")
print("Baseline Accuracy:", round(baseline_accuracy, 4))


# --------------------------------------------------
# 6. LOGISTIC REGRESSION PIPELINE
# --------------------------------------------------

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    )
])


# --------------------------------------------------
# 7. TRAIN MODEL
# --------------------------------------------------

model.fit(X_train, y_train)

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 8. EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)

pr_auc = average_precision_score(
    y_test,
    probabilities
)


# --------------------------------------------------
# 9. PRINT RESULTS
# --------------------------------------------------

print("\n3. LOGISTIC REGRESSION RESULTS")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))

print("\n4. CLASSIFICATION REPORT")

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

print(report)

print("\n5. CONFUSION MATRIX")

matrix = confusion_matrix(y_test, predictions)

print(matrix)


# --------------------------------------------------
# 10. SAVE MODEL
# --------------------------------------------------

joblib.dump(model, MODEL_PATH)

print("\n6. MODEL SAVED")
print(MODEL_PATH)


# --------------------------------------------------
# 11. SAVE EVALUATION REPORT
# --------------------------------------------------

with open(REPORT_PATH, "w", encoding="utf-8") as file:

    file.write("F1 RACE RESULT PREDICTION\n")
    file.write("LOGISTIC REGRESSION EVALUATION\n\n")

    file.write(f"Training rows: {len(X_train)}\n")
    file.write(f"Testing rows: {len(X_test)}\n\n")

    file.write(f"Baseline Accuracy: {baseline_accuracy:.4f}\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n")
    file.write(f"ROC-AUC: {roc_auc:.4f}\n")
    file.write(f"PR-AUC: {pr_auc:.4f}\n\n")

    file.write("CLASSIFICATION REPORT\n")
    file.write(report)

    file.write("\nCONFUSION MATRIX\n")
    file.write(str(matrix))


print("\n7. EVALUATION REPORT SAVED")
print(REPORT_PATH)

print("\nMODEL TRAINING COMPLETED!")
