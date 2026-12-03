from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd

from stopping import expected_improvement
from belief import BayesianBelief
from allocation import clo_allocation
from features import extract_features
from empirical_belief import EmpiricalBayesianBelief

from training_environment import (
    TrainingLandscapeGenerator,
)

from benchmark_runner import (
    PROJECT_ROOT,
    POLICY_FILE,
)


def generate_campaign(
    model,
    generator,
    seed,
    n_samples=512,
    budget=4,
    batch_size=48,
):

    environment_rng = np.random.default_rng(
        np.random.SeedSequence([seed, 100])
    )

    lifetimes, metadata = (
        generator.sample_landscape(
            environment_rng
        )
    )

    observation_table = (
        generator.generate_observation_table(
            lifetimes,
            environment_rng,
            budget=budget,
        )
    )

    optimal_lifetime = float(
        lifetimes.max()
    )

    state = model.initial_state(budget)

    observation_history = []

    records = []

    # ----------------------------------------
    # Mandatory initial batch
    # ----------------------------------------

    arms = np.arange(
        batch_size,
        dtype=int,
    )

    observations = observation_table[0, arms]

    observation_history.extend(
        observations.tolist()
    )

    state = model.update(
        state,
        arms,
        observations,
    )

    current_regret = (
        optimal_lifetime
        - lifetimes[state.recommended_arm]
    )

    # ----------------------------------------
    # Optional experimental rounds
    # ----------------------------------------

    for stage in range(1, budget):

        arms = clo_allocation(
            model,
            state,
            batch_size,
            stage,
        )

        assert len(arms) == batch_size
        assert len(np.unique(arms)) == batch_size

        feature_rng = np.random.default_rng(
            np.random.SeedSequence(
                [seed, stage, 200]
            )
        )

        features = extract_features(
            model,
            state,
            arms,
            observation_history,
            feature_rng,
            n_samples=n_samples,
        )

        baseline_rng = np.random.default_rng(
            np.random.SeedSequence(
                [seed, stage, 300]
            )
        )

        baseline_improvement, baseline_se = (
            expected_improvement(
                model,
                state,
                arms,
                baseline_rng,
                n_samples=4096,
            )
        )

        features["baseline_expected_improvement"] = (
            float(baseline_improvement)
        )

        features["baseline_improvement_se"] = (
            float(baseline_se)
        )

        # Execute the candidate batch.

        observations = (
            observation_table[stage, arms]
        )

        next_state = model.update(
            state,
            arms,
            observations,
        )

        next_regret = (
            optimal_lifetime
            - lifetimes[
                next_state.recommended_arm
            ]
        )

        realized_improvement = (
            current_regret - next_regret
        )

        record = {
            "seed": seed,

            "stage": stage,

            "action": "clo",

            "base_mode": metadata["base_mode"],

            "randomized": metadata["randomized"],

            "current_regret": float(
                current_regret
            ),

            "next_regret": float(
                next_regret
            ),

            "realized_improvement": float(
                realized_improvement
            ),

            "done": (
                next_state.remaining_budget == 0
            ),

            **features,
        }

        records.append(record)

        observation_history.extend(
            observations.tolist()
        )

        state = next_state

        current_regret = next_regret

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--campaigns",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seed-start",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--empirical-prior",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--name",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    if args.campaigns < 1:
        raise ValueError(
            "At least one campaign required."
        )

    if args.samples < 2:
        raise ValueError(
            "At least two Monte Carlo samples required."
        )

    # ----------------------------------------
    # Output directory
    # ----------------------------------------
    # Define output_dir consistently and check
    # for existing results before computation.

    dataset_name = (
        args.name
        or (
            f"S{args.campaigns}"
            f"_start{args.seed_start}"
            f"_MC{args.samples}"
        )
    )

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "learning"
        / "datasets"
        / dataset_name
    )

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: "
            f"{output_dir}"
        )

    # ----------------------------------------
    # Load protocols
    # ----------------------------------------

    protocols = np.loadtxt(
        POLICY_FILE,
        delimiter=",",
        ndmin=2,
    )

    # ----------------------------------------
    # Fixed reference environment
    # ----------------------------------------

    reference_model = BayesianBelief(
        protocols,
        gamma=1,
        prior_mean=947,
        prior_std=164,
        noise_std=164,
    )

    generator = TrainingLandscapeGenerator(
        reference_model
    )

    # ----------------------------------------
    # Select controller belief
    # ----------------------------------------

    if args.empirical_prior is None:

        model = reference_model

        print("Belief model: Original")

    else:

        model = EmpiricalBayesianBelief(
            protocols,
            args.empirical_prior,
        )

        print("Belief model: Empirical")
        print(
            "Prior file:",
            args.empirical_prior,
        )

    print("Campaigns:", args.campaigns)
    print("Seed start:", args.seed_start)
    print("Feature MC samples:", args.samples)
    print("Baseline MC samples: 4096")
    print("Output directory:", output_dir)
    print()

    # ----------------------------------------
    # Generate training experience
    # ----------------------------------------

    records = []

    start = time.perf_counter()

    for i, seed in enumerate(
        range(
            args.seed_start,
            args.seed_start + args.campaigns,
        )
    ):

        campaign = generate_campaign(
            model,
            generator,
            seed,
            n_samples=args.samples,
        )

        records.extend(campaign)

        if (
            (i + 1) % 25 == 0
            or i + 1 == args.campaigns
        ):

            elapsed = (
                time.perf_counter() - start
            )

            print(
                f"Campaign {i + 1}/"
                f"{args.campaigns} | "
                f"elapsed={elapsed:.2f}s",
                flush=True,
            )

    data = pd.DataFrame(records)

    # ----------------------------------------
    # Structural verification
    # ----------------------------------------

    assert len(data) == args.campaigns * 3

    assert not data.duplicated(
        ["seed", "stage"]
    ).any()

    assert set(data["stage"]) == {1, 2, 3}

    assert (
        data.groupby("seed").size() == 3
    ).all()

    numeric = data.select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy()
    ).all()

    assert (
        data["current_regret"] >= 0
    ).all()

    assert (
        data["next_regret"] >= 0
    ).all()

    assert np.array_equal(
        data["done"].to_numpy(),
        (data["stage"] == 3).to_numpy(),
    )

    # Verify continuity between transitions.

    for _, campaign in data.groupby("seed"):

        campaign = campaign.sort_values(
            "stage"
        )

        np.testing.assert_allclose(
            campaign["next_regret"].to_numpy()[:-1],
            campaign["current_regret"].to_numpy()[1:],
        )

        # Verify telescoping reward identity.

        np.testing.assert_allclose(
            campaign["realized_improvement"].sum(),
            (
                campaign["current_regret"].iloc[0]
                - campaign["next_regret"].iloc[-1]
            ),
        )

    print("\nAll dataset checks passed.")

    # ----------------------------------------
    # Save transitions
    # ----------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    data.to_csv(
        output_dir / "transitions.csv",
        index=False,
    )

    print("Transitions saved successfully.")

    # ----------------------------------------
    # Generate and save summary
    # ----------------------------------------

    summary = (
        data.groupby(
            ["base_mode", "randomized", "stage"]
        )
        .agg(
            campaigns=("seed", "count"),
            mean_current_regret=(
                "current_regret", "mean"
            ),
            mean_next_regret=(
                "next_regret", "mean"
            ),
            mean_expected_improvement=(
                "expected_improvement", "mean"
            ),
            mean_realized_improvement=(
                "realized_improvement", "mean"
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    print("\nTraining experience summary:\n")

    print(
        summary.round(3).to_string(
            index=False
        )
    )

    elapsed = time.perf_counter() - start

    print(f"\nCampaigns: {args.campaigns}")

    print(f"Transitions: {len(data)}")

    print(f"Columns: {len(data.columns)}")

    print(
        "Seconds per campaign: "
        f"{elapsed / args.campaigns:.4f}"
    )

    print(f"Total elapsed time: {elapsed:.2f}s")

    print(f"\nDataset saved to: {output_dir}")


if __name__ == "__main__":
    main()