import argparse
from pathlib import Path

import numpy as np
import pandas as pd


N_BOOTSTRAP = 10000

BASELINES = [
    "fixed_4",
    "fixed",
    "uncertainty",
    "bayesian_myopic",
    "learned_myopic",
]


def paired_bootstrap(
    differences,
    rng,
    n_bootstrap=N_BOOTSTRAP,
    chunk_size=200,
):

    differences = np.asarray(
        differences,
        dtype=float,
    )

    n = len(differences)

    assert n > 0
    assert np.isfinite(differences).all()

    estimates = np.empty(n_bootstrap)

    for start in range(
        0,
        n_bootstrap,
        chunk_size,
    ):

        end = min(
            start + chunk_size,
            n_bootstrap,
        )

        indices = rng.integers(
            0,
            n,
            size=(end - start, n),
        )

        estimates[start:end] = (
            differences[indices].mean(axis=1)
        )

    lower, upper = np.quantile(
        estimates,
        [0.025, 0.975],
    )

    return {

        "mean_difference": float(
            differences.mean()
        ),

        "ci_lower": float(lower),

        "ci_upper": float(upper),

        "campaigns": n,

    }


def select_policy_outcomes(
    campaigns,
    selected,
):

    records = []

    for cost in sorted(
        campaigns["experiment_cost"].unique()
    ):

        subset = campaigns[
            campaigns["experiment_cost"] == cost
        ]

        for method in BASELINES + ["fitted_q"]:

            outcome = subset[
                subset["method"] == method
            ]

            if method in ("fixed", "uncertainty"):

                choice = selected[
                    (selected["experiment_cost"] == cost)
                    & (selected["method"] == method)
                ]

                assert len(choice) == 1

                parameter = (
                    choice["parameter"].iloc[0]
                )

                outcome = outcome[
                    outcome["parameter"] == parameter
                ]

            assert not outcome.duplicated(
                ["seed"]
            ).any()

            assert (
                len(outcome)
                == subset["seed"].nunique()
            )

            records.append(outcome)

    return pd.concat(
        records,
        ignore_index=True,
    )


def analyze_group(
    data,
    group_name,
    rng,
):

    records = []

    for cost in sorted(
        data["experiment_cost"].unique()
    ):

        subset = data[
            data["experiment_cost"] == cost
        ]

        fqi = (
            subset[subset["method"] == "fitted_q"]
            .set_index("seed")
            .sort_index()
        )

        for baseline in BASELINES:

            reference = (
                subset[subset["method"] == baseline]
                .set_index("seed")
                .sort_index()
            )

            assert reference.index.equals(
                fqi.index
            )

            metrics = {

                "economic_cost_saved": (
                    reference["total_cost"]
                    - fqi["total_cost"]
                ),

                "rounds_saved": (
                    reference["rounds"]
                    - fqi["rounds"]
                ),

                "regret_reduction": (
                    reference["regret"]
                    - fqi["regret"]
                ),

            }

            for metric, differences in metrics.items():

                statistics = paired_bootstrap(
                    differences,
                    rng,
                )

                records.append({

                    "group": group_name,

                    "experiment_cost": cost,

                    "baseline": baseline,

                    "metric": metric,

                    **statistics,

                })

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--evaluation",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    campaigns = pd.read_csv(
        args.evaluation / "campaigns.csv"
    )

    selected = pd.read_csv(
        args.evaluation / "selected_baselines.csv"
    )

    data = select_policy_outcomes(
        campaigns,
        selected,
    )

    rng = np.random.default_rng(98765)

    records = analyze_group(
        data,
        "all",
        rng,
    )

    # Separate original and randomized
    # landscape families.

    for (mode, randomized), subset in data.groupby(
        ["base_mode", "randomized"]
    ):

        landscape_type = (
            "randomized"
            if randomized
            else "original"
        )

        group_name = (
            f"{mode}_{landscape_type}"
        )

        print(
            f"Analyzing {group_name}...",
            flush=True,
        )

        records.extend(
            analyze_group(
                subset,
                group_name,
                rng,
            )
        )

    results = pd.DataFrame(records)

    results["ci_excludes_zero"] = (

        (results["ci_lower"] > 0)

        | (results["ci_upper"] < 0)

    )

    results.to_csv(
        args.evaluation
        / "paired_confidence_intervals.csv",
        index=False,
    )

    overall = results[
        (results["group"] == "all")
        & (
            results["metric"]
            == "economic_cost_saved"
        )
    ]

    print(
        "\nEconomic improvement over baselines:"
    )

    print(
        overall[
            [
                "experiment_cost",
                "baseline",
                "mean_difference",
                "ci_lower",
                "ci_upper",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    landscape_results = results[
        (results["group"] != "all")
        & (results["experiment_cost"] == 5)
        & (results["baseline"] == "fixed_4")
    ]

    print(
        "\nLandscape-specific results at cost 5:"
    )

    print(
        landscape_results[
            [
                "group",
                "metric",
                "mean_difference",
                "ci_lower",
                "ci_upper",
                "campaigns",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    print("\nStatistical analysis complete.")


if __name__ == "__main__":
    main()