
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

INPUT_PATH = Path("data/processed/f1_merged.csv")
OUTPUT_PATH = Path("data/processed/f1_features.csv")

df = pd.read_csv(INPUT_PATH)

df["race_date"] = pd.to_datetime(df["race_date"])

# Sort races chronologically
df = df.sort_values(
    ["season", "round", "driver_id"]
).reset_index(drop=True)


# --------------------------------------------------
# 2. TARGET VARIABLE
# --------------------------------------------------

# 1 = finished in the top 3
# 0 = finished outside the top 3

df["top_3"] = (df["position"] <= 3).astype(int)


# --------------------------------------------------
# 3. GRID FEATURES
# --------------------------------------------------

# Keep the original grid value.
# Add an indicator for special/zero grid records.

df["grid_is_zero"] = (df["grid"] == 0).astype(int)


# --------------------------------------------------
# 4. QUALIFYING FEATURES
# --------------------------------------------------

# Use the latest qualifying stage reached:
# Q3 if available, otherwise Q2, otherwise Q1.

df["best_qualifying_time"] = df[
    ["q1", "q2", "q3"]
].min(axis=1)

# --------------------------------------------------
# 5. DRIVER HISTORICAL FEATURES
# --------------------------------------------------

# All features use previous races only.

driver_groups = df.groupby("driver_id", sort=False)

df["driver_avg_finish"] = driver_groups["position"].transform(
    lambda s: s.shift(1).expanding().mean()
)

df["driver_last_3_avg"] = driver_groups["position"].transform(
    lambda s: s.shift(1).rolling(3, min_periods=1).mean()
)
df["driver_last_3_points_avg"] = driver_groups["points"].transform(
    lambda s: s.shift(1).rolling(3, min_periods=1).mean()
)

df["driver_previous_points"] = driver_groups["points"].transform(
    lambda s: s.shift(1).fillna(0).cumsum()
)


# --------------------------------------------------
# 6. CONSTRUCTOR HISTORICAL FEATURES
# --------------------------------------------------

# First calculate one average finishing position
# per constructor per race.

constructor_races = (
    df.groupby(
        ["season", "round", "constructor_id"],
        as_index=False
    )
    .agg(
        constructor_race_avg_finish=("position", "mean")
    )
)

constructor_races = constructor_races.sort_values(
    ["season", "round"]
).reset_index(drop=True)

constructor_groups = constructor_races.groupby(
    "constructor_id",
    sort=False
)

constructor_races["constructor_avg_finish"] = (
    constructor_groups["constructor_race_avg_finish"]
    .transform(lambda s: s.shift(1).expanding().mean())
)

# Merge historical constructor performance back into driver rows.

df = df.merge(
    constructor_races[
        [
            "season",
            "round",
            "constructor_id",
            "constructor_avg_finish"
        ]
    ],
    on=["season", "round", "constructor_id"],
    how="left",
    validate="many_to_one"
)


# --------------------------------------------------
# 7. SAVE FEATURE-ENGINEERED DATA
# --------------------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("FEATURE ENGINEERING COMPLETED!")

print("\nDataset shape:")
print(df.shape)

print("\nNew features:")
print([
    "top_3",
    "grid_is_zero",
    "best_qualifying_time",
    "driver_avg_finish",
    "driver_last_3_avg",
    "driver_previous_points",
    "constructor_avg_finish"
])

print("\nTarget distribution:")
print(df["top_3"].value_counts())

print("\nMissing values in new features:")
feature_columns = [
    "best_qualifying_time",
    "driver_avg_finish",
    "driver_last_3_avg",
    "driver_previous_points",
    "constructor_avg_finish"
]

print(df[feature_columns].isna().sum())

print(f"\nSaved to: {OUTPUT_PATH}")
