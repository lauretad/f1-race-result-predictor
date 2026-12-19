
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


class PairwiseRanker:

    def __init__(self, features):

        self.features = list(features)

        self.imputer = SimpleImputer(
            strategy="median"
        )

        self.scaler = StandardScaler()

        self.model = LogisticRegression(
            max_iter=2000,
            fit_intercept=False,
            random_state=42,
        )

        self.training_pairs = 0
        self.is_fitted = False

    # ----------------------------------------------
    # CREATE TRAINING PAIRS
    # ----------------------------------------------

    def create_pairs(self, df, transformed):

        pair_features = []
        pair_targets = []

        race_groups = df.groupby(
            ["season", "round"],
            sort=False,
        )

        for _, race in race_groups:

            podium_indices = race.index[
                race["top_3"] == 1
            ].to_numpy()

            non_podium_indices = race.index[
                race["top_3"] == 0
            ].to_numpy()

            for positive_index in podium_indices:

                for negative_index in non_podium_indices:

                    difference = (
                        transformed[positive_index]
                        - transformed[negative_index]
                    )

                    # Podium driver preferred

                    pair_features.append(difference)
                    pair_targets.append(1)

                    # Reverse comparison

                    pair_features.append(-difference)
                    pair_targets.append(0)

        if not pair_features:

            raise ValueError(
                "No valid training pairs created."
            )

        return (
            np.asarray(pair_features),
            np.asarray(pair_targets),
        )

    # ----------------------------------------------
    # TRAIN MODEL
    # ----------------------------------------------

    def fit(self, df):

        df = df.reset_index(drop=True).copy()

        X = df[self.features]

        X_imputed = self.imputer.fit_transform(X)

        X_scaled = self.scaler.fit_transform(
            X_imputed
        )

        X_pairs, y_pairs = self.create_pairs(
            df,
            X_scaled,
        )

        self.model.fit(
            X_pairs,
            y_pairs,
        )

        self.training_pairs = len(y_pairs)

        self.is_fitted = True

        return self

    # ----------------------------------------------
    # PREDICT RANKING SCORES
    # ----------------------------------------------

    def predict_scores(self, df):

        if not self.is_fitted:

            raise RuntimeError(
                "Pairwise ranker is not fitted."
            )

        X = df[self.features]

        X_imputed = self.imputer.transform(X)

        X_scaled = self.scaler.transform(
            X_imputed
        )

        scores = self.model.decision_function(
            X_scaled
        )

        return scores
