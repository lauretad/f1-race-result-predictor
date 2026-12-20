"""Automated validation of the synthetic CI dataset."""

import math

import pandas as pd
import pytest
from scripts import generate_ci_dataset as generator
from scripts.generate_ci_dataset import generate_dataset, save_dataset
from src.historical_stats_v2 import HistoricalStatsEngine

EXPECTED_COLUMNS = [
    "season",
    "round",
    "race_name",
    "race_date",
    "circuit_id",
    "circuit_name",
    "country",
    "driver_id",
    "driver_code",
    "driver_name",
    "constructor_id",
    "constructor_name",
    "position",
    "grid",
    "points",
    "status",
    "laps",
    "fastest_lap_rank",
    "q1",
    "q2",
    "q3",
]


@pytest.fixture
def dataset():
    return generate_dataset()


@pytest.fixture
def historical_engine(tmp_path):
    output = tmp_path / "synthetic_f1.csv"
    save_dataset(output)

    return HistoricalStatsEngine(data_path=output)


def test_dataset_shape(dataset):
    assert dataset.shape == (60, 21)


def test_dataset_schema(dataset):
    assert list(dataset.columns) == EXPECTED_COLUMNS


def test_dataset_seasons(dataset):
    assert sorted(dataset["season"].unique()) == [2025, 2026]


def test_dataset_races(dataset):
    races = dataset[["season", "round"]].drop_duplicates()

    assert len(races) == 10


def test_dataset_drivers(dataset):
    assert dataset["driver_id"].nunique() == 6


def test_dataset_constructors(dataset):
    assert dataset["constructor_id"].nunique() == 4


def test_dataset_circuits(dataset):
    assert dataset["circuit_id"].nunique() == 5


def test_no_duplicate_records(dataset):
    assert not dataset.duplicated(["season", "round", "driver_id"]).any()


def test_participants_per_race(dataset):
    counts = dataset.groupby(["season", "round"]).size()

    assert (counts == 6).all()


def test_valid_finishing_positions(dataset):
    for _, race in dataset.groupby(["season", "round"]):
        assert sorted(race["position"]) == list(range(1, 7))


def test_valid_grid_positions(dataset):
    assert dataset["grid"].between(0, 6).all()

    for _, race in dataset.groupby(["season", "round"]):
        positive_grid = race.loc[race["grid"] > 0, "grid"]

        assert positive_grid.is_unique


def test_pit_lane_starts(dataset):
    assert (dataset["grid"] == 0).sum() == 2


def test_missing_qualifying_data(dataset):
    missing = dataset[["q1", "q2", "q3"]].isna().all(axis=1)

    assert missing.sum() == 2


def test_valid_qualifying_times(dataset):
    for column in ["q1", "q2", "q3"]:
        assert (dataset[column].dropna() > 0).all()


def test_non_negative_points(dataset):
    assert (dataset["points"] >= 0).all()


def test_deterministic_generation():
    first = generate_dataset()
    second = generate_dataset()

    pd.testing.assert_frame_equal(first, second)


def test_deterministic_csv(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"

    save_dataset(first)
    save_dataset(second)

    assert first.read_bytes() == second.read_bytes()


def test_csv_round_trip(tmp_path):
    output = tmp_path / "synthetic_f1.csv"

    expected = save_dataset(output)
    actual = pd.read_csv(output)

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_dtype=False,
    )


def test_production_dataset_protection(tmp_path, monkeypatch):
    protected_path = tmp_path / "protected_dataset.csv"

    original_content = b"Protected dataset content"
    protected_path.write_bytes(original_content)

    monkeypatch.setattr(
        generator,
        "PRODUCTION_DATA",
        protected_path,
    )

    with pytest.raises(
        ValueError,
        match="Refusing to overwrite",
    ):
        save_dataset(protected_path)

    assert protected_path.read_bytes() == original_content


def test_historical_engine_metadata(historical_engine):
    metadata = historical_engine.get_metadata()

    assert metadata["total_records"] == 60
    assert metadata["total_drivers"] == 6
    assert metadata["total_constructors"] == 4
    assert metadata["total_circuits"] == 5
    assert metadata["total_races"] == 10
    assert metadata["latest_season"] == 2026
    assert metadata["latest_round"] == 5


def test_historical_features(historical_engine):
    features = historical_engine.get_features(
        driver_id="max_verstappen",
        constructor_id="red_bull",
        circuit_id="albert_park",
        season=2027,
        round_number=1,
    )

    assert features["driver_avg_finish"] == pytest.approx(3.9)
    assert features["driver_last_3_avg"] == pytest.approx(4.0)
    assert features["driver_last_5_avg"] == pytest.approx(3.8)
    assert features["driver_last_5_podium_rate"] == pytest.approx(0.4)
    assert math.isnan(features["driver_season_avg_finish"])
    assert features["driver_season_points"] == 0.0
    assert features["constructor_last_5_avg"] == pytest.approx(3.8)
    assert features["driver_circuit_avg_finish"] == pytest.approx(2.5)


def test_unknown_driver_history(historical_engine):
    features = historical_engine.get_features(
        driver_id="test_rookie",
        constructor_id="test_constructor",
        circuit_id="albert_park",
        season=2027,
        round_number=1,
    )

    assert math.isnan(features["driver_avg_finish"])
    assert math.isnan(features["driver_last_3_avg"])
    assert math.isnan(features["constructor_last_5_avg"])
    assert features["driver_season_points"] == 0.0


def test_historical_cutoff(historical_engine):
    history = historical_engine.get_history(
        season=2026,
        round_number=3,
    )

    assert len(history) == 42

    assert (
        (history["season"] < 2026)
        | ((history["season"] == 2026) & (history["round"] < 3))
    ).all()


def test_no_future_data_leakage(historical_engine):
    history = historical_engine.get_history(
        season=2025,
        round_number=1,
    )

    assert history.empty
