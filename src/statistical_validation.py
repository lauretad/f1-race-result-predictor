
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import binomtest


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "reports/pairwise_race_results.csv"
)

REPORT_DIR = BASE_DIR / "reports"

RANDOM_STATE = 42
N_ITERATIONS = 20000

SELECTED_MODEL = "Logistic Regression V2"


# --------------------------------------------------
# 1. LOAD PAIRED RACE RESULTS
# --------------------------------------------------

def load_results():

    df = pd.read_csv(INPUT_PATH)

    paired = df.pivot(
        index=["season", "round"],
        columns="strategy",
        values="podium_hits",
    )

    if paired.isna().any().any():
        raise ValueError(
            "Missing paired race results."
        )

    if not paired.isin([0, 1, 2, 3]).all().all():
        raise ValueError(
            "Invalid podium hit values."
        )

    return paired


# --------------------------------------------------
# 2. PAIRED BOOTSTRAP CONFIDENCE INTERVAL
# --------------------------------------------------

def bootstrap_confidence_interval(differences):

    rng = np.random.default_rng(RANDOM_STATE)

    n = len(differences)

    samples = rng.choice(
        differences,
        size=(N_ITERATIONS, n),
        replace=True,
    )

    bootstrap_means = samples.mean(axis=1)

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5],
    )

    return lower, upper


# --------------------------------------------------
# 3. PAIRED PERMUTATION TEST
# --------------------------------------------------

def permutation_test(differences):

    rng = np.random.default_rng(RANDOM_STATE)

    observed = differences.mean()

    random_signs = rng.choice(
        [-1, 1],
        size=(N_ITERATIONS, len(differences)),
    )

    simulated_means = (
        random_signs * differences
    ).mean(axis=1)

    extreme = np.sum(
        np.abs(simulated_means)
        >= abs(observed) - 1e-12
    )

    p_value = (
        (extreme + 1)
        / (N_ITERATIONS + 1)
    )

    return p_value


# --------------------------------------------------
# 4. EXACT SIGN TEST
# --------------------------------------------------

def sign_test(differences):

    wins = int((differences > 0).sum())

    losses = int((differences < 0).sum())

    ties = int((differences == 0).sum())

    if wins + losses == 0:

        return wins, losses, ties, 1.0

    result = binomtest(
        k=wins,
        n=wins + losses,
        p=0.5,
        alternative="two-sided",
    )

    return (
        wins,
        losses,
        ties,
        result.pvalue,
    )


# --------------------------------------------------
# 5. COMPARE TWO STRATEGIES
# --------------------------------------------------

def compare_strategies(paired, model, reference):

    differences = (
        paired[model] - paired[reference]
    ).to_numpy(dtype=float)

    mean_difference = differences.mean()

    lower, upper = (
        bootstrap_confidence_interval(
            differences
        )
    )

    permutation_p = permutation_test(
        differences
    )

    wins, losses, ties, sign_p = sign_test(
        differences
    )

    return {
        "model": model,
        "reference": reference,
        "total_races": len(differences),

        "model_total_hits":
            int(paired[model].sum()),

        "reference_total_hits":
            int(paired[reference].sum()),

        "additional_correct_drivers":
            int(differences.sum()),

        "average_hit_improvement":
            mean_difference,

        "precision_improvement_pp":
            mean_difference / 3 * 100,

        "ci_95_lower_pp":
            lower / 3 * 100,

        "ci_95_upper_pp":
            upper / 3 * 100,

        "permutation_p_value":
            permutation_p,

        "sign_test_p_value":
            sign_p,

        "wins": wins,
        "losses": losses,
        "ties": ties,

        "permutation_p_below_0_05":
            permutation_p < 0.05,
    }


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main():

    paired = load_results()

    references = [
        "Grid Baseline",
        "Random Forest V2",
        "Pairwise Ranker V2",
    ]

    results = []

    print("=" * 80)
    print("FINAL MODEL STATISTICAL VALIDATION")
    print("=" * 80)

    print(f"\nSelected model: {SELECTED_MODEL}")
    print(f"Total races: {len(paired)}")
    print(f"Bootstrap iterations: {N_ITERATIONS}")
    print(f"Permutation iterations: {N_ITERATIONS}")

    for reference in references:

        result = compare_strategies(
            paired,
            SELECTED_MODEL,
            reference,
        )

        results.append(result)

        print("\n" + "=" * 80)
        print(
            f"{SELECTED_MODEL} vs {reference}"
        )
        print("=" * 80)

        for key, value in result.items():

            if isinstance(value, float):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

    results_df = pd.DataFrame(results)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        REPORT_DIR
        / "statistical_validation.csv"
    )

    txt_path = (
        REPORT_DIR
        / "statistical_validation.txt"
    )

    results_df.to_csv(
        csv_path,
        index=False,
    )

    report = results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )

    with open(
        txt_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "FINAL MODEL STATISTICAL VALIDATION\n"
        )

        file.write("=" * 80 + "\n")

        file.write(report + "\n")

        file.write(
            "\nNote: These results are exploratory. "
            "Models and features were selected using "
            "previously evaluated seasons. "
            "Race-level dependence and model selection "
            "may affect statistical inference. "
            "P-values are unadjusted for multiple "
            "comparisons.\n"
        )

    print(f"\nCSV saved: {csv_path}")
    print(f"Report saved: {txt_path}")

    print(
        "\nSTATISTICAL VALIDATION COMPLETED!"
    )


if __name__ == "__main__":
    main()
