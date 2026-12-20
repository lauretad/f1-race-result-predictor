"""Automated tests for artifact integrity validation."""

import hashlib

import pytest
from src import validate_artifacts as validator


def test_manifest_exists():
    assert validator.MANIFEST_PATH.is_file()


def test_manifest_version():
    manifest = validator.load_manifest()

    assert manifest["manifest_version"] == "1.0.0"
    assert manifest["artifact_version"] == "2.0.0"


def test_manifest_required_sections():
    manifest = validator.load_manifest()

    required_sections = {
        "manifest_version",
        "artifact_version",
        "data_source",
        "dataset",
        "models",
        "environment",
    }

    assert required_sections.issubset(manifest)


def test_calculate_sha256(tmp_path):
    content = b"F1 Race Result Predictor"

    file_path = tmp_path / "sample.txt"
    file_path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert validator.calculate_sha256(file_path) == expected


def test_valid_file_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(validator, "ROOT", tmp_path)

    content = b"Valid artifact"

    file_path = tmp_path / "artifact.txt"
    file_path.write_bytes(content)

    expected_hash = hashlib.sha256(content).hexdigest()

    validator.validate_file(
        "artifact.txt",
        expected_hash,
    )


def test_missing_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(validator, "ROOT", tmp_path)

    with pytest.raises(
        FileNotFoundError,
        match="Required artifact not found",
    ):
        validator.validate_file(
            "missing.csv",
            "0" * 64,
        )


def test_modified_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(validator, "ROOT", tmp_path)

    original_content = b"Original artifact"

    expected_hash = hashlib.sha256(original_content).hexdigest()

    file_path = tmp_path / "artifact.txt"
    file_path.write_bytes(b"Modified artifact")

    with pytest.raises(
        ValueError,
        match="Checksum mismatch",
    ):
        validator.validate_file(
            "artifact.txt",
            expected_hash,
        )


@pytest.mark.real_dataset
def test_dataset_checksum():
    manifest = validator.load_manifest()
    dataset = manifest["dataset"]

    validator.validate_file(
        dataset["path"],
        dataset["sha256"],
    )


@pytest.mark.real_dataset
def test_dataset_structure():
    manifest = validator.load_manifest()

    validator.validate_dataset(manifest["dataset"])


@pytest.mark.real_dataset
def test_invalid_dataset_metadata():
    manifest = validator.load_manifest()

    metadata = manifest["dataset"].copy()
    metadata["records"] += 1

    with pytest.raises(
        ValueError,
        match="Dataset validation failed: records",
    ):
        validator.validate_dataset(metadata)


@pytest.mark.parametrize("model_index", [0, 1])
def test_model_checksum(model_index):
    manifest = validator.load_manifest()
    model = manifest["models"][model_index]

    validator.validate_file(
        model["path"],
        model["sha256"],
    )


@pytest.mark.parametrize("model_index", [0, 1])
def test_model_config_checksum(model_index):
    manifest = validator.load_manifest()
    model = manifest["models"][model_index]

    validator.validate_file(
        model["config_path"],
        model["config_sha256"],
    )


@pytest.mark.parametrize("model_index", [0, 1])
def test_model_configuration(model_index):
    manifest = validator.load_manifest()
    model = manifest["models"][model_index]

    validator.validate_model_config(model)


def test_invalid_model_feature_count():
    manifest = validator.load_manifest()

    model = manifest["models"][0].copy()
    model["feature_count"] += 1

    with pytest.raises(
        ValueError,
        match="Feature count mismatch",
    ):
        validator.validate_model_config(model)


def test_invalid_model_name():
    manifest = validator.load_manifest()

    model = manifest["models"][0].copy()
    model["name"] = "Invalid Model"

    with pytest.raises(
        ValueError,
        match="Model name mismatch",
    ):
        validator.validate_model_config(model)
