from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer
from sklearn.pipeline import Pipeline

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

DATA_PATH = Path("data/processed/f1_features.csv")
FIGURE_PATH = Path("reports/figures/permutation_feature_importance.png")
REPORT_PATH = Path("reports/permutation_feature_importance.txt")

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

train_df = df[df["season"] <= 2024].copy()
validation_df = df[df["season"] == 2025].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_val = validation_df[FEATURES]
y_val = validation_df[TARGET]

print("=" * 60)
print("PERMUTATION FEATURE IMPORTANCE")
print("=" * 60)

print(f"Training records: {len(X_train)}")
print(f"Validation records: {len(X_val)}")

# --------------------------------------------------
# 4. TRAIN RANDOM FOREST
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

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")

# --------------------------------------------------
# 5. BASELINE PERFORMANCE
# --------------------------------------------------

y_pred = model.predict(X_val)

baseline_f1 = f1_score(y_val, y_pred)

print(f"\nBaseline Validation F1: {baseline_f1:.4f}")

# --------------------------------------------------
# 6. PERMUTATION IMPORTANCE
# --------------------------------------------------

print("\nCalculating permutation importance...")

result = permutation_importance(
    model,
    X_val,
    y_val,
    scoring=make_scorer(f1_score),
    n_repeats=20,
    random_state=42,
    n_jobs=-1,
)

importance_df = pd.DataFrame(
    {
        "feature": FEATURES,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }
).sort_values("importance_mean", ascending=False)

print("\nPERMUTATION IMPORTANCE")
print(importance_df.to_string(index=False))

# --------------------------------------------------
# 7. SAVE REPORT
# --------------------------------------------------

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    file.write("PERMUTATION FEATURE IMPORTANCE\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Baseline Validation F1: {baseline_f1:.4f}\n\n")

    file.write(importance_df.to_string(index=False))

# --------------------------------------------------
# 8. VISUALIZATION
# --------------------------------------------------

plot_df = importance_df.sort_values("importance_mean", ascending=True)

plt.figure(figsize=(10, 7))

plt.barh(plot_df["feature"], plot_df["importance_mean"], xerr=plot_df["importance_std"])

plt.axvline(0, linestyle="--", linewidth=1)

plt.xlabel("Mean decrease in F1 score")
plt.ylabel("Feature")
plt.title("Permutation Feature Importance - Random Forest")

plt.tight_layout()

FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(FIGURE_PATH, dpi=300, bbox_inches="tight")
plt.close()

print(f"\nReport saved: {REPORT_PATH}")
print(f"Figure saved: {FIGURE_PATH}")

print("\nPERMUTATION IMPORTANCE COMPLETED!")
