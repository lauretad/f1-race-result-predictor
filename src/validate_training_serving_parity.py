
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.inference_features_v2 import (
    InferenceFeatureEngine,
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data/processed/f1_features_v2.csv"
)

MODEL_PATH = (
    BASE_DIR
    / "models/final_logistic_regression_v2.joblib"
)

REPORT_DIR = BASE_DIR / "reports"

KEY_COLUMNS = [
    "season",
    "round",
    "driver_id",
]

ATOL = 1e-8
RTOL = 1e-8


# --------------------------------------------------
# 1. LOAD TRAINING DATA
# --------------------------------------------------

def load_training_data():

    df = pd.read_csv(DATA_PATH)

    df = df.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    if df.duplicated(KEY_COLUMNS).any():

        raise ValueError(
            "Duplicate training records."
        )

    return df


# --------------------------------------------------
# 2. RECONSTRUCT HISTORICAL RACES
# --------------------------------------------------

def reconstruct_features(training_df, engine):

    reconstructed_races = []

    race_groups = training_df.groupby(
        ["season", "round"],
        sort=True,
    )

    total_races = race_groups.ngroups

    for index, ((season, round_number), race) in (
        enumerate(race_groups, start=1)
    ):

        if race["circuit_id"].nunique() != 1:

            raise ValueError(
                f"Invalid circuit data: "
                f"{season}, round {round_number}"
            )

        circuit_id = race["circuit_id"].iloc[0]

        participants = []

        for row in race.itertuples(index=False):

            qualifying_time = (
                None
                if pd.isna(row.best_qualifying_time)
                else float(row.best_qualifying_time)
            )

            participants.append({

                "driver_id": row.driver_id,

                "driver_name": row.driver_name,

                "constructor_id": row.constructor_id,

                "grid": int(row.grid),

                "best_qualifying_time":
                    qualifying_time,
            })

        reconstructed = engine.build_features(

            participants=participants,

            season=int(season),

            round_number=int(round_number),

            circuit_id=circuit_id,
        )

        reconstructed_races.append(
            reconstructed
        )

        if (
            index % 20 == 0
            or index == total_races
        ):

            print(
                f"Reconstructed races: "
                f"{index}/{total_races}"
            )

    result = pd.concat(
        reconstructed_races,
        ignore_index=True,
    )

    return result.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)


# --------------------------------------------------
# 3. VALIDATE RECORD ALIGNMENT
# --------------------------------------------------

def validate_alignment(expected, actual):

    if len(expected) != len(actual):

        raise ValueError(
            "Training and inference row counts differ."
        )

    if actual.duplicated(KEY_COLUMNS).any():

        raise ValueError(
            "Duplicate inference records."
        )

    pd.testing.assert_frame_equal(

        expected[KEY_COLUMNS],

        actual[KEY_COLUMNS],

        check_dtype=False,
    )

    print("[PASS] Record alignment")
    print("[PASS] No duplicate records")


# --------------------------------------------------
# 4. COMPARE ALL FEATURES
# --------------------------------------------------

def compare_features(expected, actual, features):

    summaries = []

    mismatch_records = []

    for feature in features:

        expected_values = expected[
            feature
        ].to_numpy(dtype=float)

        actual_values = actual[
            feature
        ].to_numpy(dtype=float)

        expected_missing = np.isnan(
            expected_values
        )

        actual_missing = np.isnan(
            actual_values
        )

        missing_mismatch = (
            expected_missing != actual_missing
        )

        matches = np.isclose(

            expected_values,

            actual_values,

            atol=ATOL,

            rtol=RTOL,

            equal_nan=True,
        )

        numerical_mismatch = (
            ~matches & ~missing_mismatch
        )

        valid = (
            np.isfinite(expected_values)
            & np.isfinite(actual_values)
        )

        absolute_errors = np.abs(

            expected_values[valid]
            - actual_values[valid]
        )

        max_error = (

            float(absolute_errors.max())

            if absolute_errors.size

            else 0.0
        )

        summaries.append({

            "feature": feature,

            "total_values": len(matches),

            "matched_values": int(matches.sum()),

            "mismatched_values":
                int((~matches).sum()),

            "missing_mismatches":
                int(missing_mismatch.sum()),

            "numerical_mismatches":
                int(numerical_mismatch.sum()),

            "training_missing":
                int(expected_missing.sum()),

            "inference_missing":
                int(actual_missing.sum()),

            "max_absolute_error":
                max_error,

            "parity_percentage":
                float(matches.mean() * 100),
        })

        for index in np.flatnonzero(~matches):

            mismatch_records.append({

                "season":
                    expected.iloc[index]["season"],

                "round":
                    expected.iloc[index]["round"],

                "driver_id":
                    expected.iloc[index]["driver_id"],

                "feature": feature,

                "training_value":
                    expected_values[index],

                "inference_value":
                    actual_values[index],

                "mismatch_type": (

                    "missing_value"

                    if missing_mismatch[index]

                    else "numerical"
                ),
            })

    summary_df = pd.DataFrame(summaries)

    mismatch_df = pd.DataFrame(

        mismatch_records,

        columns=[

            "season",
            "round",
            "driver_id",
            "feature",
            "training_value",
            "inference_value",
            "mismatch_type",
        ],
    )

    return summary_df, mismatch_df


# --------------------------------------------------
# 5. COMPARE MODEL PREDICTION SCORES
# --------------------------------------------------

def validate_prediction_parity(
    expected,
    actual,
    features,
):

    model = joblib.load(MODEL_PATH)

    if list(model.feature_names_in_) != features:

        raise ValueError(
            "Model feature order mismatch."
        )

    training_scores = model.predict_proba(
        expected[features]
    )[:, 1]

    inference_scores = model.predict_proba(
        actual[features]
    )[:, 1]

    if not (
        np.isfinite(training_scores).all()
        and np.isfinite(inference_scores).all()
    ):

        raise ValueError(
            "Non-finite prediction scores."
        )

    matches = np.isclose(

        training_scores,

        inference_scores,

        atol=ATOL,

        rtol=RTOL,
    )

    errors = np.abs(

        training_scores - inference_scores
    )

    return {

        "total_predictions":
            len(matches),

        "matched_predictions":
            int(matches.sum()),

        "mismatched_predictions":
            int((~matches).sum()),

        "max_absolute_error":
            float(errors.max()),

        "mean_absolute_error":
            float(errors.mean()),

        "prediction_parity_percentage":
            float(matches.mean() * 100),
    }


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main():

    print("=" * 80)
    print("TRAINING-SERVING PARITY VALIDATION")
    print("=" * 80)

    engine = InferenceFeatureEngine()

    features = engine.features

    training_df = load_training_data()

    total_races = (

        training_df[["season", "round"]]

        .drop_duplicates()

        .shape[0]
    )

    print(f"\nTraining records: {len(training_df)}")
    print(f"Historical races: {total_races}")
    print(f"Model features: {len(features)}")

    print(
        f"Expected comparisons: "
        f"{len(training_df) * len(features)}"
    )

    print("\n1. RECONSTRUCTING INFERENCE FEATURES")

    inference_df = reconstruct_features(

        training_df,

        engine,
    )

    print("\n2. RECORD ALIGNMENT")

    validate_alignment(

        training_df,

        inference_df,
    )

    print("\n3. FEATURE PARITY")

    summary, mismatches = compare_features(

        training_df,

        inference_df,

        features,
    )

    print(

        summary.to_string(

            index=False,

            float_format=lambda x: f"{x:.10f}",
        )
    )

    total_values = int(
        summary["total_values"].sum()
    )

    matched_values = int(
        summary["matched_values"].sum()
    )

    total_mismatches = int(
        summary["mismatched_values"].sum()
    )

    parity = (
        matched_values / total_values * 100
    )

    print("\n4. OVERALL FEATURE PARITY")

    print(f"Total comparisons: {total_values}")
    print(f"Matched values: {matched_values}")
    print(f"Mismatched values: {total_mismatches}")
    print(f"Feature parity: {parity:.6f}%")

    print("\n5. MODEL PREDICTION PARITY")

    prediction_summary = validate_prediction_parity(

        training_df,

        inference_df,

        features,
    )

    for key, value in prediction_summary.items():

        if isinstance(value, float):

            print(f"{key}: {value:.12f}")

        else:

            print(f"{key}: {value}")

    # ----------------------------------------------
    # SAVE REPORTS
    # ----------------------------------------------

    REPORT_DIR.mkdir(

        parents=True,

        exist_ok=True,
    )

    summary.to_csv(

        REPORT_DIR / "training_serving_parity.csv",

        index=False,
    )

    mismatches.to_csv(

        REPORT_DIR / "training_serving_mismatches.csv",

        index=False,
    )

    pd.DataFrame([prediction_summary]).to_csv(

        REPORT_DIR / "prediction_parity.csv",

        index=False,
    )

    report_path = (

        REPORT_DIR / "training_serving_parity.txt"
    )

    with open(

        report_path,

        "w",

        encoding="utf-8",

    ) as file:

        file.write(
            "TRAINING-SERVING PARITY VALIDATION\n"
        )

        file.write("=" * 80 + "\n")

        file.write(
            summary.to_string(index=False)
        )

        file.write(
            f"\n\nTotal comparisons: {total_values}"
        )

        file.write(
            f"\nMatched values: {matched_values}"
        )

        file.write(
            f"\nMismatched values: {total_mismatches}"
        )

        file.write(
            f"\nFeature parity: {parity:.6f}%"
        )

        file.write("\n\nPREDICTION PARITY\n")

        for key, value in prediction_summary.items():

            file.write(f"{key}: {value}\n")

    print(f"\nReport saved: {report_path}")

    # ----------------------------------------------
    # FINAL VALIDATION STATUS
    # ----------------------------------------------

    if total_mismatches > 0:

        print("\nFIRST 20 MISMATCHES:")

        print(
            mismatches.head(20).to_string(
                index=False
            )
        )

        raise AssertionError(
            "Training-serving feature mismatch."
        )

    if prediction_summary[
        "mismatched_predictions"
    ] > 0:

        raise AssertionError(
            "Training-serving prediction mismatch."
        )

    print("\n" + "=" * 80)

    print("[PASS] All feature values match")
    print("[PASS] All prediction scores match")

    print(
        "TRAINING-SERVING PARITY VALIDATION PASSED!"
    )

    print("=" * 80)


if __name__ == "__main__":
    main()
