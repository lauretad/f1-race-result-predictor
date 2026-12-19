
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.inference_features_v2 import (
    InferenceFeatureEngine,
)


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

CONFIG_PATH = (
    MODEL_DIR / "final_model_config_v2.json"
)


class RacePredictionEngineV2:

    # ----------------------------------------------
    # 1. INITIALIZATION
    # ----------------------------------------------

    def __init__(
        self,
        config_path=CONFIG_PATH,
        feature_engine=None,
    ):

        config_path = Path(config_path)

        with open(
            config_path,
            "r",
            encoding="utf-8",
        ) as file:

            self.config = json.load(file)

        self.features = self.config["features"]

        self.model_path = (
            config_path.parent
            / self.config["model_file"]
        )

        self.model = joblib.load(
            self.model_path
        )

        self.feature_engine = (
            feature_engine
            if feature_engine is not None
            else InferenceFeatureEngine(
                config_path=config_path
            )
        )

        self.validate_model()

    # ----------------------------------------------
    # 2. VALIDATE MODEL
    # ----------------------------------------------

    def validate_model(self):

        if list(
            self.model.feature_names_in_
        ) != self.features:

            raise ValueError(
                "Model feature order mismatch."
            )

        if self.feature_engine.features != self.features:

            raise ValueError(
                "Inference feature order mismatch."
            )

        if not np.array_equal(
            self.model.classes_,
            np.array([0, 1]),
        ):

            raise ValueError(
                "Unexpected model classes."
            )

        if len(self.features) != (
            self.config["feature_count"]
        ):

            raise ValueError(
                "Invalid feature count."
            )

        if self.config["prediction_strategy"] != (
            "top_3_ranking"
        ):

            raise ValueError(
                "Unsupported prediction strategy."
            )

    # ----------------------------------------------
    # 3. VALIDATE PREDICTION HORIZON
    # ----------------------------------------------

    def validate_prediction_horizon(
        self,
        season,
        round_number,
    ):

        latest_training_season = max(
            self.config["training_seasons"]
        )

        if season <= latest_training_season:

            raise ValueError(
                "Historical race predictions are not "
                "allowed with the final production model. "
                "Use walk-forward evaluation instead."
            )

        metadata = (
            self.feature_engine
            .historical_engine
            .get_metadata()
        )

        latest_history = (
            metadata["latest_season"],
            metadata["latest_round"],
        )

        requested_race = (
            season,
            round_number,
        )

        if requested_race <= latest_history:

            raise ValueError(
                "Requested race already exists "
                "in the historical data."
            )

    # ----------------------------------------------
    # 4. DATA QUALITY WARNINGS
    # ----------------------------------------------

    def get_data_warnings(
        self,
        race_df,
        season,
        round_number,
        hypothetical,
    ):

        warnings = []

        if hypothetical:

            warnings.append(
                "Hypothetical scenario. Relative "
                "qualifying features depend on the "
                "submitted participants."
            )

        missing_qualifying = int(
            race_df["qualifying_missing"].sum()
        )

        if missing_qualifying:

            warnings.append(
                f"{missing_qualifying} participant(s) "
                "have missing qualifying times."
            )

        if missing_qualifying == len(race_df):

            warnings.append(
                "No qualifying times are available. "
                "All relative qualifying features "
                "will require imputation."
            )

        missing_driver_history = int(
            race_df["driver_avg_finish"]
            .isna()
            .sum()
        )

        if missing_driver_history:

            warnings.append(
                f"{missing_driver_history} participant(s) "
                "have no historical driver data."
            )

        missing_constructor_history = int(
            race_df["constructor_last_5_avg"]
            .isna()
            .sum()
        )

        if missing_constructor_history:

            warnings.append(
                f"{missing_constructor_history} "
                "participant(s) have no historical "
                "constructor data."
            )

        pit_lane_starts = int(
            (race_df["grid"] == 0).sum()
        )

        if pit_lane_starts:

            warnings.append(
                f"{pit_lane_starts} participant(s) "
                "are starting from the pit lane. "
                "Grid zero follows the training "
                "dataset convention."
            )

        metadata = (
            self.feature_engine
            .historical_engine
            .get_metadata()
        )

        latest_season = metadata["latest_season"]
        latest_round = metadata["latest_round"]

        next_known_round = (
            season == latest_season
            and round_number == latest_round + 1
        )

        next_season_opener = (
            season == latest_season + 1
            and round_number == 1
        )

        if not (
            next_known_round
            or next_season_opener
        ):

            warnings.append(
                "Historical data may be incomplete "
                "for the requested race."
            )

        return warnings

    # ----------------------------------------------
    # 5. PREDICT FULL RACE
    # ----------------------------------------------

    def predict_race(
        self,
        participants,
        season,
        round_number,
        circuit_id,
        hypothetical=False,
        full_field_confirmed=False,
    ):

        self.feature_engine.validate_race_context(
            season,
            round_number,
            circuit_id,
        )

        self.validate_prediction_horizon(
            season,
            round_number,
        )

        if not hypothetical and not full_field_confirmed:

            raise ValueError(
                "Confirm that all race participants "
                "are included, or enable hypothetical mode."
            )

        race_df = self.feature_engine.build_features(

            participants=participants,

            season=season,

            round_number=round_number,

            circuit_id=circuit_id,
        )

        model_input = (
            self.feature_engine.get_model_input(
                race_df
            )
        )

        scores = self.model.predict_proba(
            model_input
        )[:, 1]

        if not np.isfinite(scores).all():

            raise ValueError(
                "Non-finite prediction scores."
            )

        if not (
            (scores >= 0)
            & (scores <= 1)
        ).all():

            raise ValueError(
                "Invalid prediction score range."
            )

        race_df["prediction_score"] = scores

        # Match historical evaluation tie-breaking

        race_df = race_df.sort_values(

            ["prediction_score", "driver_id"],

            ascending=[False, True],

        ).reset_index(drop=True)

        race_df["prediction_rank"] = (
            race_df.index + 1
        )

        race_df["podium_candidate"] = (
            race_df["prediction_rank"] <= 3
        )

        warnings = self.get_data_warnings(

            race_df,

            season,

            round_number,

            hypothetical,
        )

        # ------------------------------------------
        # 6. JSON-SAFE OUTPUT
        # ------------------------------------------

        rankings = []

        for row in race_df.itertuples(index=False):

            rankings.append({

                "prediction_rank":
                    int(row.prediction_rank),

                "driver_id":
                    row.driver_id,

                "driver_name":
                    row.driver_name,

                "constructor_id":
                    row.constructor_id,

                "grid":
                    int(row.grid),

                "best_qualifying_time": (

                    None

                    if pd.isna(
                        row.best_qualifying_time
                    )

                    else float(
                        row.best_qualifying_time
                    )
                ),

                "qualifying_rank": (

                    None

                    if pd.isna(row.qualifying_rank)

                    else int(row.qualifying_rank)
                ),

                "prediction_score":
                    round(
                        float(row.prediction_score),
                        6,
                    ),

                "podium_candidate":
                    bool(row.podium_candidate),
            })

        podium_candidates = [

            driver

            for driver in rankings

            if driver["podium_candidate"]
        ]

        return {

            "model_version":
                self.config["model_version"],

            "model_name":
                self.config["model_name"],

            "prediction_strategy":
                self.config["prediction_strategy"],

            "score_type":
                self.config["score_type"],

            "season":
                int(season),

            "round":
                int(round_number),

            "circuit_id":
                circuit_id,

            "hypothetical":
                hypothetical,

            "full_field_confirmed":
                full_field_confirmed,

            "total_participants":
                len(rankings),

            "podium_candidates":
                podium_candidates,

            "driver_rankings":
                rankings,

            "historical_data":
                self.feature_engine
                .historical_engine
                .get_metadata(),

            "warnings":
                warnings,

            "disclaimer": (
                "Prediction scores are uncalibrated "
                "class probabilities used for ranking. "
                "Podium candidates do not represent "
                "exact finishing positions."
            ),
        }
