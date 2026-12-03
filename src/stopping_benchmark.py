from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from belief import BayesianBelief
from allocation import clo_allocation
from environment import CampaignEnvironment
from stopping import expected_improvement

from benchmark_runner import (
    PROJECT_ROOT,
    POLICY_FILE,
)


COSTS = [0, 5, 10, 15, 20, 30, 50]

THRESHOLDS = [80, 90, 100, 110, 120, 130]


def generate_trajectory(
    model,
    environment,
    seed,
    budget=4,
    batch_size=48,
    n_samples=4096,
):

    state = model.initial_state(budget)

    observation_table = (
        environment.generate_observation_table(
            seed,
            budget,
        )
    )

    trajectory = []

    for stage in range(budget):

        arms = clo_allocation(
            model,
            state,
            batch_size,
            stage,
        )

        observations = environment.observe(
            observation_table,
            stage,
            arms,
        )

        state = model.update(
            state,
            arms,
            observations,
        )

        completed = stage + 1

        improvement = np.nan
        standard_error = np.nan

        if state.remaining_budget > 0:

            next_arms = clo_allocation(
                model,
                state,
                batch_size,
                completed,
            )

            rng = np.random.default_rng(
                np.random.SeedSequence([
                    seed, completed, 54321
                ])
            )

            improvement, standard_error = (
                expected_improvement(
                    model,
                    state,
                    next_arms,
                    rng,
                    n_samples,
                )
            )

        metrics = environment.evaluate(
            state.recommended_arm
        )

        trajectory.append({
            "seed": seed,
            "stage": completed,
            "tests_scheduled": (
                completed * batch_size
            ),
            "recommended_arm": (
                state.recommended_arm
            ),
            "mean_posterior_std": (
                state.std.mean()
            ),
            "expected_improvement": improvement,
            "monte_carlo_se": standard_error,
            **metrics,
        })

    return trajectory


def evaluate_stopping_rules(
    trajectory,
    experiment_cost,
):

    records = []

    def record(method, outcome, parameter):

        result = {
            **outcome,
            "method": method,
            "parameter": parameter,
            "experiment_cost": experiment_cost,
        }

        result["total_cost"] = (
            experiment_cost * result["stage"]
            + result["regret"]
        )

        records.append(result)

    # All possible fixed horizons.
    for row in trajectory:

        record(
            "fixed",
            row,
            row["stage"],
        )

    # Global uncertainty threshold policies.
    for threshold in THRESHOLDS:

        chosen = trajectory[-1]

        for row in trajectory:

            if row["mean_posterior_std"] <= threshold:

                chosen = row
                break

        record(
            "uncertainty",
            chosen,
            threshold,
        )

    # Myopic value-of-information policy.
    chosen = trajectory[-1]

    for row in trajectory[:-1]:

        if (
            row["expected_improvement"]
            <= experiment_cost
        ):

            chosen = row
            break

    record("myopic", chosen, 0)

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seeds", type=int, default=10
    )

    parser.add_argument(
        "--seed-start", type=int, default=0
    )

    parser.add_argument(
        "--samples", type=int, default=4096
    )

    parser.add_argument(
        "--mode",
        choices=["hi", "med", "low"],
        default="hi",
    )

    args = parser.parse_args()

    protocols = np.loadtxt(
        POLICY_FILE,
        delimiter=",",
        ndmin=2,
    )

    environment = CampaignEnvironment(
        protocols,
        mode=args.mode,
    )

    model = BayesianBelief(protocols)

    trajectories = []
    records = []

    for seed in range(
        args.seed_start,
        args.seed_start + args.seeds,
    ):

        trajectory = generate_trajectory(
            model,
            environment,
            seed,
            n_samples=args.samples,
        )

        trajectories.extend(trajectory)

        for cost in COSTS:

            records.extend(
                evaluate_stopping_rules(
                    trajectory,
                    cost,
                )
            )

        print(f"Seed {seed}: complete")

    results = pd.DataFrame(records)

    summary = (
        results
        .groupby([
            "experiment_cost",
            "method",
            "parameter",
        ])
        .agg(
            mean_rounds=("stage", "mean"),
            mean_tests=(
                "tests_scheduled", "mean"
            ),
            mean_regret=("regret", "mean"),
            mean_lifetime=(
                "recommended_lifetime", "mean"
            ),
            mean_total_cost=(
                "total_cost", "mean"
            ),
            std_total_cost=(
                "total_cost", "std"
            ),
        )
        .reset_index()
    )

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "stopping"
        / args.mode
        / (
            f"S{args.seeds}"
            f"_start{args.seed_start}"
            f"_MC{args.samples}"
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    pd.DataFrame(trajectories).to_csv(
        output_dir / "trajectories.csv",
        index=False,
    )

    results.to_csv(
        output_dir / "campaigns.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    print("\nMyopic stopping results:")

    print(
        summary[
            summary["method"] == "myopic"
        ].to_string(index=False)
    )

    print("\nBest fixed horizon per cost:")

    fixed = summary[
        summary["method"] == "fixed"
    ]

    indices = fixed.groupby(
        "experiment_cost"
    )["mean_total_cost"].idxmin()

    print(
        fixed.loc[indices]
        .to_string(index=False)
    )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()