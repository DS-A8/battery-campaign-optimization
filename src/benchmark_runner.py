from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd

from belief import BayesianBelief

from allocation import (
    random_allocation,
    greedy_allocation,
    clo_allocation,
)

from environment import CampaignEnvironment


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REFERENCE_ROOT = (
    PROJECT_ROOT.parent
    / "references"
    / "battery-fast-charging-optimization"
)

POLICY_FILE = (
    REFERENCE_ROOT
    / "reproduction"
    / "policies_all.csv"
)


def select_batch(
    method,
    model,
    state,
    stage,
    batch_size,
    rng,
):

    # Common initialization across all policies.
    if stage == 0:

        return clo_allocation(
            model,
            state,
            batch_size,
            stage,
        )

    if method == "random":

        return random_allocation(
            state,
            batch_size,
            rng,
        )

    if method == "greedy":

        return greedy_allocation(
            state,
            batch_size,
        )

    if method == "clo":

        return clo_allocation(
            model,
            state,
            batch_size,
            stage,
        )

    raise ValueError(f"Unknown method: {method}")


def run_campaign(
    method,
    model,
    environment,
    observation_table,
    seed,
    budget,
    batch_size,
):

    state = model.initial_state(budget)

    rng = np.random.default_rng(
        np.random.SeedSequence([seed, 12345])
    )

    tested_arms = set()

    records = []

    for stage in range(budget):

        start = time.perf_counter()

        arms = select_batch(
            method,
            model,
            state,
            stage,
            batch_size,
            rng,
        )

        allocation_time = (
            time.perf_counter() - start
        )

        # Experimental constraints.
        assert len(arms) == batch_size
        assert len(np.unique(arms)) == batch_size
        assert np.all(arms >= 0)
        assert np.all(arms < model.num_arms)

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

        tested_arms.update(arms.tolist())

        recommendation = state.recommended_arm

        metrics = environment.evaluate(
            recommendation
        )

        records.append({
            "method": method,
            "seed": seed,
            "stage": stage + 1,
            "tests_scheduled": (
                (stage + 1) * batch_size
            ),
            "unique_protocols": len(tested_arms),
            "recommended_arm": recommendation,
            "C1": model.protocols[recommendation, 0],
            "C2": model.protocols[recommendation, 1],
            "C3": model.protocols[recommendation, 2],
            "predicted_lifetime": (
                state.mean[recommendation]
            ),
            "recommended_std": (
                state.std[recommendation]
            ),
            "mean_posterior_std": state.std.mean(),
            "allocation_time_s": allocation_time,
            **metrics,
        })

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seeds", type=int, default=10
    )

    parser.add_argument(
        "--budget", type=int, default=4
    )

    parser.add_argument(
        "--bsize", type=int, default=48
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

    assert len(protocols) == 224

    print("Initializing physical environment...")

    environment = CampaignEnvironment(
        protocols,
        mode=args.mode,
    )

    print(
        "Oracle optimal lifetime:",
        environment.optimal_lifetime,
    )

    model = BayesianBelief(protocols)

    records = []

    methods = ["random", "greedy", "clo"]

    for seed in range(args.seeds):

        observation_table = (
            environment.generate_observation_table(
                seed,
                args.budget,
            )
        )

        for method in methods:

            campaign = run_campaign(
                method,
                model,
                environment,
                observation_table,
                seed,
                args.budget,
                args.bsize,
            )

            records.extend(campaign)

            final = campaign[-1]

            print(
                f"Seed {seed:3d} | "
                f"{method:6s} | "
                f"Lifetime: "
                f"{final['recommended_lifetime']:7.1f} | "
                f"Regret: {final['regret']:6.1f}"
            )

    results = pd.DataFrame(records)

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "benchmarks"
        / args.mode
        / f"S{args.seeds}_B{args.budget}_N{args.bsize}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    results.to_csv(
        output_dir / "campaigns.csv",
        index=False,
    )

    summary = (
        results
        .groupby(["method", "stage"])
        .agg(
            mean_lifetime=(
                "recommended_lifetime", "mean"
            ),
            std_lifetime=(
                "recommended_lifetime", "std"
            ),
            mean_regret=("regret", "mean"),
            mean_relative_regret=(
                "relative_regret", "mean"
            ),
            mean_unique_protocols=(
                "unique_protocols", "mean"
            ),
            mean_posterior_std=(
                "mean_posterior_std", "mean"
            ),
            mean_allocation_time_s=(
                "allocation_time_s", "mean"
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    print("\nFinal-stage comparison:")

    print(
        summary[
            summary["stage"] == args.budget
        ].to_string(index=False)
    )

    # All controllers must agree after their common
    # initial experimental batch.
    first_stage = results[
        results["stage"] == 1
    ]

    for _, group in first_stage.groupby("seed"):

        assert group["recommended_arm"].nunique() == 1
        assert group["regret"].nunique() == 1

    print("\nCommon initialization check: PASS")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()