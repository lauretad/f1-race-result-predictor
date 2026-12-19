
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

df = pd.read_csv("data/processed/f1_features.csv")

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

# Train: 2018-2024
train = df[df["season"] <= 2024]

# Validation: 2025
validation = df[df["season"] == 2025]

X_train = train[FEATURES]
y_train = train[TARGET]

X_val = validation[FEATURES]
y_val = validation[TARGET]


# --------------------------------------------------
# 2. MODEL
# --------------------------------------------------

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    )
])

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_val)[:, 1]


# --------------------------------------------------
# 3. FIND BEST THRESHOLD
# --------------------------------------------------

precision, recall, thresholds = precision_recall_curve(
    y_val,
    probabilities
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]


# --------------------------------------------------
# 4. COMPARE THRESHOLDS
# --------------------------------------------------

print("=" * 55)
print("THRESHOLD TUNING - VALIDATION 2025")
print("=" * 55)

for threshold in [0.30, 0.40, 0.50, best_threshold]:

    predictions = (probabilities >= threshold).astype(int)

    print(f"\nTHRESHOLD: {threshold:.4f}")
    print("Precision:", round(
        precision_score(y_val, predictions, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_val, predictions, zero_division=0), 4
    ))
    print("F1:", round(
        f1_score(y_val, predictions, zero_division=0), 4
    ))
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions))


# --------------------------------------------------
# 5. SAVE BEST THRESHOLD
# --------------------------------------------------

Path("models").mkdir(exist_ok=True)

with open("models/decision_threshold.txt", "w") as file:
    file.write(str(best_threshold))

print("\nBEST VALIDATION THRESHOLD:", round(best_threshold, 4))
print("Saved to models/decision_threshold.txt")
