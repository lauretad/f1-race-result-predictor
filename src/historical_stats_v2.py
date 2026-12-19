
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "f1_merged.csv"
)


HISTORICAL_FEATURES = [
    "driver_avg_finish",
    "driver_last_3_avg",
    "driver_last_5_avg",
    "driver_last_5_podium_rate",
    "driver_season_avg_finish",
    "driver_season_points",
    "constructor_last_5_avg",
    "driver_circuit_avg_finish",
]


class HistoricalStatsEngine:

    # ----------------------------------------------
    # 1. INITIALIZATION
    # ----------------------------------------------

    def __init__(self, data_path=DATA_PATH):

        self.data_path = Path(data_path)

        self.df = self.load_data()

    # ----------------------------------------------
    # 2. LOAD AND VALIDATE DATA
    # ----------------------------------------------

    def load_data(self):

        df = pd.read_csv(self.data_path)

        required_columns = {
            "season",
            "round",
            "driver_id",
            "driver_name",
            "constructor_id",
            "constructor_name",
            "circuit_id",
            "position",
            "points",
        }

        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        for column in [
            "season",
            "round",
            "position",
            "points",
        ]:

            df[column] = pd.to_numeric(
                df[column],
                errors="raise",
            )

        if df[
            ["season", "round", "driver_id",
             "constructor_id", "circuit_id"]
        ].isna().any().any():

            raise ValueError(
                "Missing historical identifiers."
            )

        if df.duplicated(
            ["season", "round", "driver_id"]
        ).any():

            raise ValueError(
                "Duplicate race-driver records."
            )

        df = df.sort_values(
            ["season", "round", "driver_id"]
        ).reset_index(drop=True)

        df["top_3"] = (
            df["position"] <= 3
        ).astype(int)

        return df

    # ----------------------------------------------
    # 3. HISTORICAL DATA CUTOFF
    # ----------------------------------------------

    def get_history(self, season, round_number):

        if season < 2018:
            raise ValueError(
                "Season must be 2018 or later."
            )

        if round_number < 1:
            raise ValueError(
                "Round must be at least 1."
            )

        history = self.df[
            (self.df["season"] < season)
            |
            (
                (self.df["season"] == season)
                &
                (self.df["round"] < round_number)
            )
        ]

        return history

    # ----------------------------------------------
    # 4. DRIVER HISTORICAL PERFORMANCE
    # ----------------------------------------------

    def get_driver_features(
        self,
        history,
        driver_id,
        season,
        circuit_id,
    ):

        driver_history = history[
            history["driver_id"] == driver_id
        ]

        positions = driver_history["position"]

        last_five = driver_history.tail(5)

        season_history = driver_history[
            driver_history["season"] == season
        ]

        circuit_history = driver_history[
            driver_history["circuit_id"] == circuit_id
        ]

        return {

            "driver_avg_finish":
                float(positions.mean()),

            "driver_last_3_avg":
                float(positions.tail(3).mean()),

            "driver_last_5_avg":
                float(last_five["position"].mean()),

            "driver_last_5_podium_rate":
                float(last_five["top_3"].mean()),

            "driver_season_avg_finish":
                float(
                    season_history["position"].mean()
                ),

            "driver_season_points":
                float(
                    season_history["points"]
                    .fillna(0)
                    .sum()
                ),

            "driver_circuit_avg_finish":
                float(
                    circuit_history["position"].mean()
                ),
        }

    # ----------------------------------------------
    # 5. CONSTRUCTOR PERFORMANCE
    # ----------------------------------------------

    def get_constructor_features(
        self,
        history,
        constructor_id,
    ):

        constructor_history = history[
            history["constructor_id"]
            == constructor_id
        ]

        race_averages = (
            constructor_history
            .groupby(
                ["season", "round"],
                sort=True,
            )["position"]
            .mean()
        )

        return {

            "constructor_last_5_avg":
                float(
                    race_averages.tail(5).mean()
                ),
        }

    # ----------------------------------------------
    # 6. BUILD ALL HISTORICAL FEATURES
    # ----------------------------------------------

    def get_features(
        self,
        driver_id,
        constructor_id,
        circuit_id,
        season,
        round_number,
    ):

        history = self.get_history(
            season,
            round_number,
        )

        driver_features = self.get_driver_features(
            history=history,
            driver_id=driver_id,
            season=season,
            circuit_id=circuit_id,
        )

        constructor_features = (
            self.get_constructor_features(
                history=history,
                constructor_id=constructor_id,
            )
        )

        features = {
            **driver_features,
            **constructor_features,
        }

        return {
            name: features[name]
            for name in HISTORICAL_FEATURES
        }

    # ----------------------------------------------
    # 7. DATASET METADATA
    # ----------------------------------------------

    def get_metadata(self):

        latest_race = self.df.iloc[-1]

        return {

            "total_records": len(self.df),

            "total_drivers":
                int(self.df["driver_id"].nunique()),

            "total_constructors":
                int(
                    self.df["constructor_id"].nunique()
                ),

            "total_circuits":
                int(self.df["circuit_id"].nunique()),

            "total_races":
                int(
                    self.df[["season", "round"]]
                    .drop_duplicates()
                    .shape[0]
                ),

            "latest_season":
                int(latest_race["season"]),

            "latest_round":
                int(latest_race["round"]),

            "latest_race":
                str(latest_race["race_name"])
                if "race_name" in self.df.columns
                else None,
        }
