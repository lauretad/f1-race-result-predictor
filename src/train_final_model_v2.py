
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.walk_forward_validation import (
    create_logistic_regression,
    TARGET,
)

from src.compare_feature_sets_v2 import (
    FEATURE_SETS,
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data/processed/f1_features_v2.csv"
)

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_PATH = (
    MODEL_DIR / "final_logistic_regression_v2.joblib"
)

CONFIG_PATH = (
    MODEL_DIR / "final_model_config_v2.json"
)

FEATURES = FEATURE_SETS["E - V2 Selected"]


def main():

    print("=" * 80)
    print("FINAL MODEL TRAINING V2")
    print("=" * 80)

    # ----------------------------------------------
    # 1. LOAD DATA
    # ----------------------------------------------

    df = pd.read_csv(DATA_PATH)

    df = df.sort_values(
        ["season", "round", "driver_id"]
    ).reset_index(drop=True)

    required_columns = set(
        FEATURES + [TARGET]
    )

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df.duplicated(
        ["season", "round", "driver_id"]
    ).any():

        raise ValueError(
            "Duplicate race-driver records."
        )

    if set(df[TARGET].unique()) != {0, 1}:

        raise ValueError(
            "Invalid target distribution."
        )

    X = df[FEATURES]
    y = df[TARGET]

    if np.isinf(
        X.to_numpy(dtype=float)
    ).any():

        raise ValueError(
            "Infinite feature values detected."
        )

    seasons = sorted(
        df["season"].unique().tolist()
    )

    print(f"\nTraining records: {len(df)}")
    print(f"Training seasons: {seasons}")
    print(f"Number of features: {len(FEATURES)}")

    print("\nFEATURES:")

    for i, feature in enumerate(FEATURES, 1):

        print(f"{i:2}. {feature}")

    print("\nTARGET DISTRIBUTION:")
    print(y.value_counts().to_string())

    # ----------------------------------------------
    # 2. TRAIN FINAL MODEL
    # ----------------------------------------------

    print("\nTraining Logistic Regression V2...")

    model = create_logistic_regression()

    model.fit(X, y)

    print("[PASS] Model trained successfully")

    # ----------------------------------------------
    # 3. SAVE MODEL
    # ----------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_PATH,
    )

    print(f"\nModel saved: {MODEL_PATH}")

    # ----------------------------------------------
    # 4. MODEL CONFIGURATION
    # ----------------------------------------------

    config = {

        "model_version": "2.0.0",

        "model_name": "Logistic Regression",

        "model_file": MODEL_PATH.name,

        "features": FEATURES,

        "feature_count": len(FEATURES),

        "target": TARGET,

        "prediction_strategy": "top_3_ranking",

        "prediction_horizon":
            "After qualifying and before race",

        "score_type":
            "uncalibrated_class_probability",

        "decision_threshold": None,

        "training_records": len(df),

        "training_seasons": [
            int(season)
            for season in seasons
        ],

        "training_races": int(
            df[["season", "round"]]
            .drop_duplicates()
            .shape[0]
        ),

        "training_data":
            "data/processed/f1_features_v2.csv",

        "random_state": 42,

        "historical_evaluation": {

            "method":
                "Expanding-window walk-forward",

            "test_seasons": [
                2022, 2023, 2024, 2025, 2026
            ],

            "test_races": 115,

            "precision_at_3": 240 / 345,

            "average_podium_hits": 240 / 115,

            "exact_podium_match": 34 / 115,

            "baseline_precision_at_3": 227 / 345,

            "improvement_vs_baseline_pp":
                (240 - 227) / 345 * 100,

            "permutation_p_value": 0.041848,

            "sign_test_p_value": 0.040960,

            "confidence_interval_95_pp": [
                0.579710,
                6.956522,
            ],

            "evaluation_type":
                "Exploratory retrospective evaluation",
        },

        "limitations": [

            "Feature and model selection used "
            "previously evaluated seasons.",

            "Historical evaluation is not an "
            "independent final holdout.",

            "Statistical tests assume independent "
            "race-level observations.",

            "Reported p-values are unadjusted "
            "for multiple comparisons.",

            "Class probabilities are not calibrated.",

            "Podium candidates are not exact "
            "finishing-position predictions.",
        ],

        "library_versions": {

            "scikit_learn": sklearn.__version__,

            "pandas": pd.__version__,

            "numpy": np.__version__,

            "joblib": joblib.__version__,
        },
    }

    with open(
        CONFIG_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            config,
            file,
            indent=4,
        )

    print(f"Configuration saved: {CONFIG_PATH}")

    # ----------------------------------------------
    # 5. MODEL RELOAD VALIDATION
    # ----------------------------------------------

    loaded_model = joblib.load(MODEL_PATH)

    original_scores = model.predict_proba(
        X.head(20)
    )[:, 1]

    loaded_scores = loaded_model.predict_proba(
        X.head(20)
    )[:, 1]

    np.testing.assert_allclose(
        original_scores,
        loaded_scores,
        rtol=1e-12,
        atol=1e-12,
    )

    print(
        "[PASS] Saved model reproduces "
        "original predictions"
    )

    assert list(
        loaded_model.feature_names_in_
    ) == FEATURES

    print("[PASS] Feature order preserved")

    assert np.array_equal(
        loaded_model.classes_,
        np.array([0, 1]),
    )

    print("[PASS] Model classes verified")

    assert np.isfinite(loaded_scores).all()

    print("[PASS] Prediction scores are finite")

    assert (
        (loaded_scores >= 0)
        & (loaded_scores <= 1)
    ).all()

    print("[PASS] Prediction score range verified")

    # ----------------------------------------------
    # 6. MODEL COEFFICIENTS
    # ----------------------------------------------

    classifier = model.steps[-1][1]

    coefficients = pd.DataFrame({

        "feature": FEATURES,

        "coefficient": classifier.coef_[0],
    })

    coefficients["absolute_coefficient"] = (
        coefficients["coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        "absolute_coefficient",
        ascending=False,
    )

    coefficients_path = (
        REPORT_DIR
        / "final_model_v2_coefficients.csv"
    )

    coefficients.to_csv(
        coefficients_path,
        index=False,
    )

    print("\n" + "=" * 80)
    print("MODEL COEFFICIENTS")
    print("=" * 80)

    print(
        coefficients.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(
        f"\nCoefficients saved: "
        f"{coefficients_path}"
    )

    # ----------------------------------------------
    # 7. FINAL SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 80)
    print("FINAL MODEL V2 SUMMARY")
    print("=" * 80)

    print("Algorithm: Logistic Regression")
    print("Model version: 2.0.0")
    print(f"Training records: {len(df)}")
    print(f"Features: {len(FEATURES)}")

    print(
        "Historical Precision@3: "
        f"{240 / 345:.4f}"
    )

    print(
        "Historical Exact Podium Match: "
        f"{34 / 115:.4f}"
    )

    print(
        "\nNote: Reload validation is a "
        "serialization smoke test, not an "
        "independent performance evaluation."
    )

    print("\nFINAL MODEL V2 TRAINING COMPLETED!")


if __name__ == "__main__":
    main()
