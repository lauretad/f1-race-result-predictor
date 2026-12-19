
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "f1_merged.csv"
FIGURES = ROOT / "reports" / "figures"


def load_data():
    df = pd.read_csv(DATA)
    FIGURES.mkdir(parents=True, exist_ok=True)
    return df


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: reports/figures/{filename}")


def driver_wins(df):
    wins = (
        df[df["position"] == 1]
        .groupby("driver_name")
        .size()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
    )

    plt.figure(figsize=(10, 6))
    wins.plot(kind="barh")
    plt.title("Top 10 Drivers by Race Wins (2018–2026)")
    plt.xlabel("Number of Wins")
    plt.ylabel("Driver")
    save_chart("top_drivers_wins.png")


def constructor_points(df):
    points = (
        df.groupby("constructor_name")["points"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
    )

    plt.figure(figsize=(10, 6))
    points.plot(kind="barh")
    plt.title("Top 10 Constructors by Points (2018–2026)")
    plt.xlabel("Total Points")
    plt.ylabel("Constructor")
    save_chart("top_constructors_points.png")


def grid_vs_finish(df):
    valid = df[
        (df["grid"] > 0) &
        (df["position"] > 0)
    ]

    summary = valid.groupby("grid")["position"].mean()

    plt.figure(figsize=(10, 6))
    plt.plot(summary.index, summary.values, marker="o")
    plt.title("Starting Grid vs Average Finishing Position")
    plt.xlabel("Starting Grid Position")
    plt.ylabel("Average Finishing Position")
    plt.xticks(range(1, int(summary.index.max()) + 1))
    plt.grid(True)
    save_chart("grid_vs_finish.png")


def season_points(df):
    points = df.groupby("season")["points"].sum()

    plt.figure(figsize=(10, 6))
    plt.plot(points.index, points.values, marker="o")
    plt.title("Total Driver Points by Season")
    plt.xlabel("Season")
    plt.ylabel("Total Points")
    plt.xticks(points.index)
    plt.grid(True)
    save_chart("season_points.png")


def main():
    df = load_data()

    driver_wins(df)
    constructor_points(df)
    grid_vs_finish(df)
    season_points(df)

    print("\nAll visualizations created successfully!")


if __name__ == "__main__":
    main()
