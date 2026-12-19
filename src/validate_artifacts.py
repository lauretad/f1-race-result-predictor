
"""Validate runtime dataset and model artifact integrity."""

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "data_manifest.json"


def load_manifest():
    """Load artifact metadata."""

    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_sha256(path):
    """Calculate SHA-256 without loading the entire file."""

    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def validate_file(relative_path, expected_hash):
    """Validate file existence and checksum."""

    path = ROOT / relative_path

    if not path.is_file():
        raise FileNotFoundError(
            f"Required artifact not found: {relative_path}"
        )

    actual_hash = calculate_sha256(path)

    if actual_hash.lower() != expected_hash.lower():
        raise ValueError(
            f"Checksum mismatch: {relative_path}\n"
            f"Expected: {expected_hash}\n"
            f"Actual:   {actual_hash}"
        )

    print(f"[PASS] {relative_path}")


def validate_dataset(metadata):
    """Validate dataset structure against the manifest."""

    df = pd.read_csv(ROOT / metadata["path"])

    actual = {
        "records": len(df),
        "columns": len(df.columns),
        "start_season": int(df["season"].min()),
        "end_season": int(df["season"].max()),
        "seasons": df["season"].nunique(),
        "races": df[
            ["season", "round"]
        ].drop_duplicates().shape[0],
        "drivers": df["driver_id"].nunique(),
        "constructors": df["constructor_id"].nunique(),
        "circuits": df["circuit_id"].nunique(),
        "duplicate_records": int(
            df.duplicated(metadata["primary_key"]).sum()
        ),
        "latest_race_date": str(
            pd.to_datetime(df["race_date"]).max().date()
        ),
    }

    for key, actual_value in actual.items():
        expected_value = metadata[key]

        if actual_value != expected_value:
            raise ValueError(
                f"Dataset validation failed: {key}\n"
                f"Expected: {expected_value}\n"
                f"Actual:   {actual_value}"
            )

        print(f"[PASS] {key}: {actual_value}")


def validate_model_config(model):
    """Validate model configuration metadata."""

    path = ROOT / model["config_path"]

    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if config["model_name"] != model["name"]:
        raise ValueError(
            f"Model name mismatch: {model['name']}"
        )

    actual_feature_count = len(config["features"])

    if actual_feature_count != model["feature_count"]:
        raise ValueError(
            f"Feature count mismatch: {model['name']}"
        )

    print(
        f"[PASS] {model['name']} configuration "
        f"({actual_feature_count} features)"
    )


def main():
    print("=" * 65)
    print("ARTIFACT INTEGRITY VALIDATION")
    print("=" * 65)

    manifest = load_manifest()

    dataset = manifest["dataset"]

    print("\n1. FILE INTEGRITY")

    validate_file(
        dataset["path"],
        dataset["sha256"],
    )

    for model in manifest["models"]:
        validate_file(
            model["path"],
            model["sha256"],
        )

        validate_file(
            model["config_path"],
            model["config_sha256"],
        )

    print("\n2. DATASET STRUCTURE")

    validate_dataset(dataset)

    print("\n3. MODEL CONFIGURATIONS")

    for model in manifest["models"]:
        validate_model_config(model)

    print("\n" + "=" * 65)
    print("ALL ARTIFACT VALIDATIONS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
