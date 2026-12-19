
import pandas as pd

df = pd.read_csv("data/processed/f1_features.csv")

print("=" * 55)
print("FEATURE ENGINEERING VALIDATION")
print("=" * 55)

# 1. Dataset overview
print("\n1. DATASET")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Duplicate rows:", df.duplicated().sum())

# 2. Target validation
print("\n2. TARGET VALIDATION")
print(df["top_3"].value_counts())
print("Top 3 percentage:", round(df["top_3"].mean() * 100, 2), "%")

# 3. Missing values
print("\n3. MISSING VALUES")
features = [
    "best_qualifying_time",
    "driver_avg_finish",
    "driver_last_3_avg",
    "driver_previous_points",
    "constructor_avg_finish"
]
print(df[features].isna().sum())

# 4. Check historical feature ranges
print("\n4. HISTORICAL FEATURE STATISTICS")
print(
    df[
        [
            "driver_avg_finish",
            "driver_last_3_avg",
            "driver_previous_points",
            "constructor_avg_finish"
        ]
    ].describe().round(2)
)

# 5. Check grid zero records
print("\n5. GRID ZERO CHECK")
print("Grid zero records:", (df["grid"] == 0).sum())
print("Grid zero indicator errors:",
      ((df["grid"] == 0) != (df["grid_is_zero"] == 1)).sum())

# 6. First race for each driver
print("\n6. FIRST DRIVER RECORDS")
first_records = (
    df.sort_values(["season", "round"])
      .groupby("driver_id")
      .head(1)
)

print(
    first_records[
        [
            "driver_name",
            "season",
            "round",
            "driver_avg_finish",
            "driver_last_3_avg",
            "driver_previous_points"
        ]
    ].head(15).to_string(index=False)
)

# 7. Top 3 distribution by season
print("\n7. TOP 3 BY SEASON")
print(
    df.groupby("season")["top_3"]
      .agg(["count", "sum", "mean"])
      .assign(top_3_percentage=lambda x: (x["mean"] * 100).round(2))
      .drop(columns="mean")
)

print("\nValidation report completed.")
