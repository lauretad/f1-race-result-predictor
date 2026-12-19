
import pandas as pd
import numpy as np
import joblib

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
# 1. LOAD MODEL, DATA AND THRESHOLD
# --------------------------------------------------

model = joblib.load(
    "models/logistic_regression_pipeline.joblib"
)

df = pd.read_csv("data/processed/f1_features.csv")

with open("models/decision_threshold.txt", "r") as file:
    threshold = float(file.read().strip())


# --------------------------------------------------
# 2. SELECT FEATURES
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


# --------------------------------------------------
# 3. TEST DATA: 2026
# --------------------------------------------------

test = df[df["season"] == 2026].copy()

X_test = test[FEATURES]
y_test = test[TARGET]


# --------------------------------------------------
# 4. PREDICTIONS
# --------------------------------------------------

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)


# --------------------------------------------------
# 5. EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

roc_auc = roc_auc_score(y_test, probabilities)

pr_auc = average_precision_score(y_test, probabilities)

matrix = confusion_matrix(y_test, predictions)


# --------------------------------------------------
# 6. RESULTS
# --------------------------------------------------

print("=" * 60)
print("FINAL MODEL EVALUATION - SEASON 2026")
print("=" * 60)

print("\nDecision threshold:", round(threshold, 4))
print("Test records:", len(test))
print("Actual Top 3 records:", int(y_test.sum()))

print("\nMETRICS")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))

print("\nCLASSIFICATION REPORT")
report = classification_report(
    y_test,
    predictions,
    zero_division=0
)
print(report)

print("\nCONFUSION MATRIX")
print(matrix)


# --------------------------------------------------
# 7. SAVE REPORT
# --------------------------------------------------

with open(
    "reports/final_model_evaluation.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("FINAL MODEL EVALUATION - 2026\n\n")
    file.write(f"Threshold: {threshold:.4f}\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n")
    file.write(f"ROC-AUC: {roc_auc:.4f}\n")
    file.write(f"PR-AUC: {pr_auc:.4f}\n\n")
    file.write(report)
    file.write("\nConfusion Matrix:\n")
    file.write(str(matrix))


print("\nReport saved:")
print("reports/final_model_evaluation.txt")

print("\nFINAL EVALUATION COMPLETED!")
