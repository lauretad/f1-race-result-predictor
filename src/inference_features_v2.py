
import math
import json

from pathlib import Path
from numbers import Integral, Real

import numpy as np
import pandas as pd

from src.historical_stats_v2 import (
    HistoricalStatsEngine,
)

from src.feature_engineering_v2 import (
    add_qualifying_features,
)


BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = (
    BASE_DIR
    / "models"
    / "final_model_config_v2.json"
)


class InferenceFeatureEngine:

    # ----------------------------------------------
    # 1. INITIALIZATION
    # ----------------------------------------------

    def __init__(
        self,
        historical_engine=None,
        config_path=CONFIG_PATH,
    ):

        self.historical_engine = (
            historical_engine
            if historical_engine is not None
            else HistoricalStatsEngine()
        )

        with open(
            config_path,
            "r",
            encoding="utf-8",
        ) as file:

            self.config = json.load(file)

        self.features = self.config["features"]

    # ----------------------------------------------
    # 2. VALIDATE RACE CONTEXT
    # ----------------------------------------------

    def validate_race_context(
        self,
        season,
        round_number,
        circuit_id,
    ):

        if (
            isinstance(season, bool)
            or not isinstance(season, Integral)
            or season < 2018
        ):

            raise ValueError(
                "Invalid season."
            )

        if (
            isinstance(round_number, bool)
            or not isinstance(round_number, Integral)
            or round_number < 1
        ):

            raise ValueError(
                "Invalid round number."
            )

        if (
            not isinstance(circuit_id, str)
            or not circuit_id.strip()
        ):

            raise ValueError(
                "Invalid circuit ID."
            )

    # ----------------------------------------------
    # 3. VALIDATE PARTICIPANTS
    # ----------------------------------------------

    def validate_participants(self, participants):

        if not 3 <= len(participants) <= 30:

            raise ValueError(
                "Between 3 and 30 drivers are required."
            )

        required_fields = {

            "driver_id",
            "constructor_id",
            "grid",
            "best_qualifying_time",
        }

        driver_ids = []
        grid_positions = []

        for participant in participants:

            missing = (
                required_fields
                - set(participant)
            )

            if missing:

                raise ValueError(
                    f"Missing participant fields: {missing}"
                )

            driver_id = participant["driver_id"]

            constructor_id = participant[
                "constructor_id"
            ]

            grid = participant["grid"]

            qualifying_time = participant[
                "best_qualifying_time"
            ]

            # Driver and constructor identifiers

            for identifier in [
                driver_id,
                constructor_id,
            ]:

                if (
                    not isinstance(identifier, str)
                    or not identifier.strip()
                ):

                    raise ValueError(
                        "Invalid participant identifier."
                    )

            driver_ids.append(driver_id)

            # Starting grid validation

            if (
                isinstance(grid, bool)
                or not isinstance(grid, Integral)
                or not 0 <= grid <= 30
            ):

                raise ValueError(
                    f"Invalid grid for {driver_id}."
                )

            if grid > 0:

                grid_positions.append(grid)

            # Qualifying time validation

            if qualifying_time is not None:

                if (
                    isinstance(qualifying_time, bool)
                    or not isinstance(
                        qualifying_time,
                        Real,
                    )
                    or not math.isfinite(
                        qualifying_time
                    )
                    or qualifying_time <= 0
                ):

                    raise ValueError(
                        f"Invalid qualifying time "
                        f"for {driver_id}."
                    )

        # Duplicate drivers

        if len(driver_ids) != len(set(driver_ids)):

            raise ValueError(
                "Duplicate drivers are not allowed."
            )

        # Duplicate positive grid positions

        if len(grid_positions) != len(
            set(grid_positions)
        ):

            raise ValueError(
                "Duplicate grid positions "
                "are not allowed."
            )

    # ----------------------------------------------
    # 4. BUILD INFERENCE FEATURES
    # ----------------------------------------------

    def build_features(
        self,
        participants,
        season,
        round_number,
        circuit_id,
    ):

        self.validate_race_context(
            season,
            round_number,
            circuit_id,
        )

        self.validate_participants(
            participants
        )

        records = []

        # Load historical cutoff once per race

        history = (
            self.historical_engine.get_history(
                season,
                round_number,
            )
        )

        for participant in participants:

            driver_id = participant["driver_id"]

            constructor_id = participant[
                "constructor_id"
            ]

            driver_features = (
                self.historical_engine
                .get_driver_features(
                    history=history,
                    driver_id=driver_id,
                    season=season,
                    circuit_id=circuit_id,
                )
            )

            constructor_features = (
                self.historical_engine
                .get_constructor_features(
                    history=history,
                    constructor_id=constructor_id,
                )
            )

            record = {

                "season": season,

                "round": round_number,

                "circuit_id": circuit_id,

                "driver_id": driver_id,

                "driver_name": participant.get(
                    "driver_name",
                    driver_id,
                ),

                "constructor_id": constructor_id,

                "grid": participant["grid"],

                "best_qualifying_time":
                    participant[
                        "best_qualifying_time"
                    ],

                **driver_features,

                **constructor_features,
            }

            records.append(record)

        race_df = pd.DataFrame(records)

        race_df["best_qualifying_time"] = (
            pd.to_numeric(
                race_df["best_qualifying_time"],
                errors="raise",
            )
        )

        # Reuse training feature engineering

        race_df = add_qualifying_features(
            race_df
        )

        missing_features = (
            set(self.features)
            - set(race_df.columns)
        )

        if missing_features:

            raise ValueError(
                f"Missing model features: "
                f"{missing_features}"
            )

        model_input = race_df[
            self.features
        ].to_numpy(dtype=float)

        if np.isinf(model_input).any():

            raise ValueError(
                "Infinite feature values detected."
            )

        return race_df

    # ----------------------------------------------
    # 5. EXTRACT MODEL INPUT
    # ----------------------------------------------

    def get_model_input(self, race_df):

        return race_df[
            self.features
        ].copy()
