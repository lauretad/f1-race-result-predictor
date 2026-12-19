
from pathlib import Path
import json

import joblib
import pandas as pd


MODEL_PATH = Path("models/final_random_forest_pipeline.joblib")
CONFIG_PATH = Path("models/final_model_config.json")
DATA_PATH = Path("data/processed/f1_features.csv")


def main():
    print("=" * 65)
    print("FINAL MODEL - SMOKE TEST")
    print("=" * 65)

    # 1. Load configuration
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    features = config["features"]
    threshold = config["decision_threshold"]

    # 2. Load trained model
    model = joblib.load(MODEL_PATH)

    print("\nModel loaded successfully!")
    print(f"Model type: {config['model_name']}")
    print(f"Features: {len(features)}")
    print(f"Threshold: {threshold}")

    # 3. Load data and validate features
    df = pd.read_csv(DATA_PATH)

    missing_features = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Use 2026 records only for a technical smoke test.
    # These records were already used during final training.
    sample = df[df["season"] == 2026].copy()

    X = sample[features]

    # 4. Generate predictions
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # 5. Validate outputs
    assert len(probabilities) == len(sample)
    assert probabilities.min() >= 0
    assert probabilities.max() <= 1

    results = pd.DataFrame({
        "race": sample["race_name"].values,
        "driver": sample["driver_name"].values,
        "grid": sample["grid"].values,
        "top_3_probability": probabilities,
        "predicted_top_3": predictions,
    })

    results = results.sort_values(
        "top_3_probability",
        ascending=False,
    )

    print("\nPREDICTION SUMMARY")
    print("-" * 65)
    print(f"Records tested: {len(results)}")
    print(f"Predicted Top 3: {predictions.sum()}")
    print(f"Predicted Not Top 3: {(predictions == 0).sum()}")
    print(
        f"Average probability: "
        f"{probabilities.mean():.4f}"
    )

    print("\nTOP 10 PREDICTIONS")
    print("-" * 65)

    print(
        results.head(10).to_string(
            index=False,
            formatters={
                "top_3_probability": lambda x: f"{x:.2%}"
            },
        )
    )

    output_path = Path(
        "reports/final_model_smoke_test.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    print(f"\nResults saved: {output_path}")
    print("\nMODEL SMOKE TEST PASSED!")


if __name__ == "__main__":
    main()
