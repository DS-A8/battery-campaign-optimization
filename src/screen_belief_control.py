
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ROOT = (
    PROJECT_ROOT
    / "results"
    / "belief_diagnostics"
)

MODELS = [
    "original_v1",
    "stationary_v1",
    "empirical_v1",
]

COSTS = [0, 5, 10, 15, 20, 30, 50]


def evaluate_model(name, frame):

    records = []

    for seed, campaign in frame.groupby("seed"):

        campaign = (
            campaign
            .sort_values("stage")
            .set_index("stage")
        )

        np.testing.assert_array_equal(
            campaign.index.to_numpy(),
            np.arange(5),
        )

        regrets = campaign["regret"].to_numpy()

        kg = campaign[
            "expected_improvement"
        ].to_numpy()

        metadata = campaign.iloc[0]

        for cost in COSTS:

            # Retain mandatory initial experimentation
            # for the Bayesian stopping controller.

            stop_stage = 4

            for stage in range(1, 4):

                if kg[stage] <= cost:

                    stop_stage = stage

                    break

            policies = {
                "zero_experiments": 0,
                "fixed_1": 1,
                "fixed_2": 2,
                "fixed_3": 3,
                "fixed_4": 4,
                "bayesian_myopic": stop_stage,
            }

            for method, stage in policies.items():

                regret = regrets[stage]

                records.append({
                    "belief": name,
                    "seed": seed,
                    "base_mode": metadata["base_mode"],
                    "randomized": metadata["randomized"],
                    "method": method,
                    "experiment_cost": cost,
                    "rounds": stage,
                    "tests": 48 * stage,
                    "regret": regret,
                    "total_cost": (
                        regret + cost * stage
                    ),
                })

    return records


def main():

    frames = {
        name: pd.read_csv(
            ROOT / name / "campaigns.csv"
        )
        for name in MODELS
    }

    # Verify that all predictors were evaluated
    # against the same underlying environments.

    columns = [
        "seed",
        "stage",
        "base_mode",
        "randomized",
        "true_mean",
        "true_std",
    ]

    reference = (
        frames[MODELS[0]][columns]
        .sort_values(["seed", "stage"])
        .reset_index(drop=True)
    )

    for name in MODELS[1:]:

        candidate = (
            frames[name][columns]
            .sort_values(["seed", "stage"])
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(
            reference,
            candidate,
        )

    print("Environment alignment: PASS")

    records = []

    for name, frame in frames.items():

        records.extend(
            evaluate_model(name, frame)
        )

    results = pd.DataFrame(records)

    metrics = [
        "rounds",
        "tests",
        "regret",
        "total_cost",
    ]

    summary = (
        results.groupby([
            "belief",
            "method",
            "experiment_cost",
        ])[metrics]
        .mean()
        .reset_index()
    )

    landscape_summary = (
        results.groupby([
            "belief",
            "method",
            "experiment_cost",
            "base_mode",
            "randomized",
        ])[metrics]
        .mean()
        .reset_index()
    )

    output = ROOT / "control_screening_v1"

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    results.to_csv(
        output / "campaigns.csv",
        index=False,
    )

    summary.to_csv(
        output / "summary.csv",
        index=False,
    )

    landscape_summary.to_csv(
        output / "landscape_summary.csv",
        index=False,
    )

    print("\nBayesian myopic economic objective:")

    bayesian = summary[
        summary["method"] == "bayesian_myopic"
    ]

    print(
        bayesian.pivot(
            index="experiment_cost",
            columns="belief",
            values="total_cost",
        ).round(3)
    )

    print("\nBayesian myopic experimental rounds:")

    print(
        bayesian.pivot(
            index="experiment_cost",
            columns="belief",
            values="rounds",
        ).round(3)
    )

    print("\nBayesian myopic recommendation regret:")

    print(
        bayesian.pivot(
            index="experiment_cost",
            columns="belief",
            values="regret",
        ).round(3)
    )

    empirical = summary[
        summary["belief"] == "empirical_v1"
    ]

    print("\nEmpirical belief economic objective:")

    print(
        empirical.pivot(
            index="experiment_cost",
            columns="method",
            values="total_cost",
        ).round(3)
    )

    print("\nEmpirical Bayesian stopping by landscape:")

    print(
        landscape_summary[
            (
                landscape_summary["belief"]
                == "empirical_v1"
            )
            & (
                landscape_summary["method"]
                == "bayesian_myopic"
            )
            & (
                landscape_summary["experiment_cost"]
                .isin([0, 5, 10])
            )
        ].round(3).to_string(index=False)
    )

    print("\nSaved to:", output)


if __name__ == "__main__":
    main()
