import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/processed/f1_features.csv")
MODEL_DIR = Path("models")

FEATURES = [
    "grid",
    "best_qualifying_time",
    "driver_avg_finish",
    "driver_last_3_avg",
    "driver_last_3_points_avg",
    "driver_previous_points",
]

TARGET = "top_3"
THRESHOLD = 0.50


def main():
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    print("=" * 65)
    print("FINAL RANDOM FOREST MODEL TRAINING")
    print("=" * 65)

    print(f"Total records: {len(df)}")
    print(f"Features: {len(FEATURES)}")
    print(f"Positive records: {int(y.sum())}")
    print(f"Negative records: {int((y == 0).sum())}")

    pipeline = Pipeline(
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

    print("\nTraining final model on all available data...")

    pipeline.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "final_random_forest_pipeline.joblib"
    config_path = MODEL_DIR / "final_model_config.json"

    joblib.dump(pipeline, model_path)

    config = {
        "model_name": "Random Forest",
        "features": FEATURES,
        "target": TARGET,
        "decision_threshold": THRESHOLD,
        "training_records": len(df),
        "training_seasons": sorted(df["season"].dropna().astype(int).unique().tolist()),
        "random_state": 42,
        "n_estimators": 500,
        "min_samples_split": 4,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
    }

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    print("\nFINAL MODEL TRAINED SUCCESSFULLY!")
    print(f"Model saved: {model_path}")
    print(f"Configuration saved: {config_path}")


if __name__ == "__main__":
    main()
