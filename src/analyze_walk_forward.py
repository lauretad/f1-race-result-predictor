
from pathlib import Path

import pandas as pd


INPUT_PATH = Path("reports/walk_forward_validation.csv")
OUTPUT_PATH = Path("reports/walk_forward_stability.txt")
CSV_OUTPUT_PATH = Path("reports/walk_forward_stability.csv")


def main():
    df = pd.read_csv(INPUT_PATH)

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]

    # Average, standard deviation and range
    summary = df.groupby("model")[metrics].agg(
        ["mean", "std", "min", "max"]
    )

    # Find the best model in each season by F1
    winners = (
        df.loc[df.groupby("test_season")["f1"].idxmax()]
        [["test_season", "model", "f1"]]
        .sort_values("test_season")
    )

    winner_counts = winners["model"].value_counts()

    print("=" * 70)
    print("WALK-FORWARD STABILITY ANALYSIS")
    print("=" * 70)

    print("\nPERFORMANCE STABILITY")
    print(summary.round(4).to_string())

    print("\nBEST MODEL BY SEASON (F1)")
    print(winners.to_string(index=False))

    print("\nNUMBER OF SEASON WINS")
    print(winner_counts.to_string())

    # Save summary
    summary.to_csv(CSV_OUTPUT_PATH)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        file.write("WALK-FORWARD STABILITY ANALYSIS\n")
        file.write("=" * 70 + "\n\n")

        file.write("PERFORMANCE STABILITY\n")
        file.write(summary.round(4).to_string())
        file.write("\n\nBEST MODEL BY SEASON\n")
        file.write(winners.to_string(index=False))
        file.write("\n\nNUMBER OF SEASON WINS\n")
        file.write(winner_counts.to_string())
        file.write("\n")

    print(f"\nCSV saved: {CSV_OUTPUT_PATH}")
    print(f"Report saved: {OUTPUT_PATH}")
    print("\nSTABILITY ANALYSIS COMPLETED!")


if __name__ == "__main__":
    main()
