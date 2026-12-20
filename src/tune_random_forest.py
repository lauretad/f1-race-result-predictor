from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/processed/f1_features.csv")
THRESHOLD_PATH = Path("models/random_forest_threshold.txt")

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

train_df = df[df["season"] <= 2024].copy()
validation_df = df[df["season"] == 2025].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_val = validation_df[FEATURES]
y_val = validation_df[TARGET]

print("=" * 60)
print("RANDOM FOREST - THRESHOLD TUNING")
print("=" * 60)

print(f"Training records: {len(X_train)}")
print(f"Validation records: {len(X_val)}")

# 2. Build model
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

# 3. Train
print("\nTraining model...")
model.fit(X_train, y_train)

# 4. Get probabilities
y_prob = model.predict_proba(X_val)[:, 1]

# 5. Find best threshold by F1
precision, recall, thresholds = precision_recall_curve(y_val, y_prob)

f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

print("\nBEST THRESHOLD")
print(f"Threshold: {best_threshold:.4f}")
print(f"Precision: {precision[best_index]:.4f}")
print(f"Recall: {recall[best_index]:.4f}")
print(f"F1 Score: {f1_scores[best_index]:.4f}")

# 6. Compare selected thresholds
print("\nTHRESHOLD COMPARISON")

for threshold in [0.30, 0.40, 0.50, best_threshold]:
    y_pred = (y_prob >= threshold).astype(int)

    p = precision_score(y_val, y_pred, zero_division=0)
    r = recall_score(y_val, y_pred, zero_division=0)
    f = f1_score(y_val, y_pred, zero_division=0)

    print(
        f"Threshold: {threshold:.4f} | "
        f"Precision: {p:.4f} | "
        f"Recall: {r:.4f} | "
        f"F1: {f:.4f}"
    )

    if threshold == best_threshold:
        print("Confusion Matrix:")
        print(confusion_matrix(y_val, y_pred))

# 7. Save threshold
THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)

THRESHOLD_PATH.write_text(f"{best_threshold:.8f}", encoding="utf-8")

print(f"\nThreshold saved: {THRESHOLD_PATH}")
print("\nTHRESHOLD TUNING COMPLETED!")
