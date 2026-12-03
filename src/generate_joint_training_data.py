
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from belief import BayesianBelief
from empirical_belief import EmpiricalBayesianBelief
from training_environment import TrainingLandscapeGenerator
from features import extract_features
from train_fitted_q import FEATURE_COLUMNS

from joint_allocation import (
    ALLOCATION_ACTIONS,
    select_allocation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

POLICY_FILE = (
    PROJECT_ROOT.parent
    / "references"
    / "battery-fast-charging-optimization"
    / "reproduction"
    / "policies_all.csv"
)

BUDGET = 4
BATCH_SIZE = 48

STATE_ACTION_FEATURES = [
    name
    for name in FEATURE_COLUMNS
    if name != "experiment_cost"
]

N_ACTIONS = len(ALLOCATION_ACTIONS)
N_FEATURES = len(STATE_ACTION_FEATURES)


def make_rng(seed, stage, stream, action=0):
    """Independent, reproducible random streams."""

    return np.random.default_rng(
        np.random.SeedSequence(
            [seed, stage, stream, action]
        )
    )


def calculate_regret(state, lifetimes):

    return float(
        np.max(lifetimes)
        - lifetimes[state.recommended_arm]
    )


def candidate_actions(
    model,
    state,
    history,
    seed,
    stage,
    n_samples,
):
    """
    Generate candidate batches and their observable features.

    No true lifetime information is available to this function.
    """

    batches = []

    features = np.empty(
        (N_ACTIONS, N_FEATURES),
        dtype=np.float32,
    )

    for action_idx, action in enumerate(ALLOCATION_ACTIONS):

        arms = select_allocation(
            action=action,
            model=model,
            state=state,
            batch_size=BATCH_SIZE,
            stage=stage,
            rng=make_rng(
                seed, stage, 100, action_idx
            ),
        )

        values = extract_features(
            model,
            state,
            arms,
            history,
            make_rng(
                seed, stage, 200, action_idx
            ),
            n_samples=n_samples,
        )

        features[action_idx] = [
            values[name]
            for name in STATE_ACTION_FEATURES
        ]

        batches.append(arms)

    assert np.isfinite(features).all()

    return batches, features


def generate_campaign(
    model,
    generator,
    seed,
    n_samples=512,
):
    """Generate counterfactual transitions along one behavior path."""

    environment_rng = make_rng(seed, 0, 300)

    lifetimes, metadata = generator.sample_landscape(
        environment_rng
    )

    observations = generator.generate_observation_table(
        lifetimes,
        environment_rng,
        budget=BUDGET,
    )

    state = model.initial_state(
        budget=BUDGET,
    )

    # Common mandatory initial batch across belief configurations.
    initial_arms = np.arange(
        BATCH_SIZE,
        dtype=int,
    )

    initial_observations = observations[
        0, initial_arms
    ].copy()

    state = model.update(
        state,
        initial_arms,
        initial_observations,
    )

    history = [initial_observations]

    batches, features = candidate_actions(
        model,
        state,
        history,
        seed,
        stage=1,
        n_samples=n_samples,
    )

    records = []

    for stage in range(1, BUDGET):

        current_regret = calculate_regret(
            state,
            lifetimes,
        )

        # Select the behavior action independently of outcomes.
        behavior_action = int(
            make_rng(seed, stage, 400).integers(
                N_ACTIONS
            )
        )

        successors = []

        for action_idx, arms in enumerate(batches):

            # Common random numbers across candidate actions.
            observed = observations[
                stage, arms
            ].copy()

            next_state = model.update(
                state,
                arms,
                observed,
            )

            next_history = history + [observed]

            next_regret = calculate_regret(
                next_state,
                lifetimes,
            )

            improvement = (
                current_regret - next_regret
            )

            done = next_state.remaining_budget == 0

            if done:

                next_batches = None

                next_features = np.zeros(
                    (N_ACTIONS, N_FEATURES),
                    dtype=np.float32,
                )

            else:

                next_batches, next_features = (
                    candidate_actions(
                        model,
                        next_state,
                        next_history,
                        seed,
                        stage=stage + 1,
                        n_samples=n_samples,
                    )
                )

            records.append({
                "seed": seed,
                "stage": stage,
                "action": action_idx,
                "features": features[action_idx].copy(),
                "next_features": next_features.copy(),
                "current_regret": current_regret,
                "next_regret": next_regret,
                "improvement": improvement,
                "done": done,
                "behavior": action_idx == behavior_action,
                "base_mode": metadata["base_mode"],
                "randomized": metadata["randomized"],
            })

            successors.append((
                next_state,
                next_history,
                next_batches,
                next_features,
            ))

        # Only the selected behavior branch continues.
        state, history, batches, features = (
            successors[behavior_action]
        )

    return records


def pack_records(records):

    return {
        "features": np.stack([
            r["features"] for r in records
        ]).astype(np.float32),

        "next_features": np.stack([
            r["next_features"] for r in records
        ]).astype(np.float32),

        "seed": np.array([
            r["seed"] for r in records
        ], dtype=np.int64),

        "stage": np.array([
            r["stage"] for r in records
        ], dtype=np.int8),

        "action": np.array([
            r["action"] for r in records
        ], dtype=np.int8),

        "current_regret": np.array([
            r["current_regret"] for r in records
        ], dtype=np.float64),

        "next_regret": np.array([
            r["next_regret"] for r in records
        ], dtype=np.float64),

        "improvement": np.array([
            r["improvement"] for r in records
        ], dtype=np.float64),

        "done": np.array([
            r["done"] for r in records
        ], dtype=bool),

        "behavior": np.array([
            r["behavior"] for r in records
        ], dtype=bool),

        "base_mode": np.array([
            r["base_mode"] for r in records
        ], dtype="U16"),

        "randomized": np.array([
            r["randomized"] for r in records
        ], dtype=bool),

        "feature_names": np.array(
            STATE_ACTION_FEATURES
        ),

        "action_names": np.array(
            ALLOCATION_ACTIONS
        ),
    }


def validate_dataset(data, n_campaigns):

    n = n_campaigns * (BUDGET - 1) * N_ACTIONS

    assert data["features"].shape == (
        n, N_FEATURES
    )

    assert data["next_features"].shape == (
        n, N_ACTIONS, N_FEATURES
    )

    assert np.isfinite(data["features"]).all()
    assert np.isfinite(data["next_features"]).all()
    assert np.isfinite(data["improvement"]).all()

    print("Feature dimensions and finiteness: PASS")

    np.testing.assert_allclose(
        data["improvement"],
        data["current_regret"] - data["next_regret"],
    )

    assert np.all(data["current_regret"] >= 0)
    assert np.all(data["next_regret"] >= 0)

    print("Reward consistency: PASS")

    assert np.array_equal(
        data["done"],
        data["stage"] == BUDGET - 1,
    )

    assert np.all(
        data["next_features"][data["done"]] == 0
    )

    print("Terminal conditions: PASS")

    # Records are ordered by campaign, stage and action.
    shape = (
        n_campaigns,
        BUDGET - 1,
        N_ACTIONS,
    )

    actions = data["action"].reshape(shape)

    assert np.all(
        actions == np.arange(N_ACTIONS)
    )

    stages = data["stage"].reshape(shape)

    assert np.all(
        stages == np.arange(
            1, BUDGET
        )[None, :, None]
    )

    seeds = data["seed"].reshape(shape)

    assert np.all(
        seeds == seeds[:, :1, :1]
    )

    assert len(
        np.unique(seeds[:, 0, 0])
    ) == n_campaigns

    print("Complete action coverage: PASS")

    current = data["current_regret"].reshape(shape)

    np.testing.assert_allclose(
        current,
        np.broadcast_to(
            current[:, :, :1],
            shape,
        ),
    )

    print("Shared current-state regret: PASS")

    behavior = data["behavior"].reshape(shape)

    assert np.all(
        behavior.sum(axis=2) == 1
    )

    print("One behavior action per state: PASS")

    # Check that the behavior branch's successor features
    # match the features used at the next decision stage.

    behavior_next_features = data["next_features"][
        data["behavior"]
    ].reshape(
        n_campaigns,
        BUDGET - 1,
        N_ACTIONS,
        N_FEATURES,
    )

    current_features = data["features"].reshape(
        n_campaigns,
        BUDGET - 1,
        N_ACTIONS,
        N_FEATURES,
    )

    np.testing.assert_array_equal(
        behavior_next_features[:, :-1],
        current_features[:, 1:],
    )

    print("Successor feature consistency: PASS")

    behavior_next_regret = data["next_regret"][
        data["behavior"]
    ].reshape(
        n_campaigns,
        BUDGET - 1,
    )

    np.testing.assert_allclose(
        behavior_next_regret[:, :-1],
        current[:, 1:, 0],
    )

    print("Successor regret consistency: PASS")

    behavior_improvement = data["improvement"][
        data["behavior"]
    ].reshape(
        n_campaigns,
        BUDGET - 1,
    )

    np.testing.assert_allclose(
        behavior_improvement.sum(axis=1),
        current[:, 0, 0]
        - behavior_next_regret[:, -1],
        atol=1e-8,
    )

    print("Telescoping reward consistency: PASS")


def create_summary(data):

    frame = pd.DataFrame({
        "stage": data["stage"],
        "action": data["action_names"][
            data["action"]
        ],
        "base_mode": data["base_mode"],
        "randomized": data["randomized"],
        "current_regret": data["current_regret"],
        "next_regret": data["next_regret"],
        "improvement": data["improvement"],
        "behavior": data["behavior"],
    })

    summary = (
        frame.groupby(
            ["stage", "action"]
        )
        .agg(
            transitions=("improvement", "size"),
            mean_current_regret=("current_regret", "mean"),
            mean_next_regret=("next_regret", "mean"),
            mean_improvement=("improvement", "mean"),
            std_improvement=("improvement", "std"),
            behavior_count=("behavior", "sum"),
        )
        .reset_index()
    )

    landscape_summary = (
        frame.groupby(
            [
                "base_mode",
                "randomized",
                "stage",
                "action",
            ]
        )
        .agg(
            transitions=("improvement", "size"),
            mean_improvement=("improvement", "mean"),
        )
        .reset_index()
    )

    return summary, landscape_summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--campaigns",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--seed-start",
        type=int,
        default=400000,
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
        help="Path to the calibrated empirical prior.",
    )

    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional dataset output directory name.",
    )

    args = parser.parse_args()

    if args.campaigns <= 0 or args.samples < 2:
        raise ValueError("Invalid generation parameters")

    protocols = pd.read_csv(
        POLICY_FILE,
        header=None,
    ).to_numpy(dtype=float)

    # --------------------------------------------------
    # Environment and controller belief separation
    # --------------------------------------------------

    # Always use the original reference model to construct
    # the landscape generator. This preserves the original
    # environment distribution across belief configurations.

    reference_model = BayesianBelief(protocols)

    generator = TrainingLandscapeGenerator(
        reference_model
    )

    # Select the controller's information model.

    if args.empirical_prior is None:

        model = reference_model

        belief_name = "original"

    else:

        if not args.empirical_prior.is_file():
            raise FileNotFoundError(
                args.empirical_prior
            )

        model = EmpiricalBayesianBelief(
            protocols,
            args.empirical_prior,
        )

        belief_name = "empirical"

    # Verify that the historical initial CLO batch matches
    # the common mandatory batch used in this script.

    reference_initial_arms = select_allocation(
        "clo",
        reference_model,
        reference_model.initial_state(budget=BUDGET),
        BATCH_SIZE,
        stage=0,
    )

    np.testing.assert_array_equal(
        reference_initial_arms,
        np.arange(BATCH_SIZE, dtype=int),
        err_msg="Historical initial CLO batch differs from common batch.",
    )

    print("Historical initial batch consistency: PASS")

    # --------------------------------------------------
    # Output directory
    # --------------------------------------------------

    default_name = (
        f"S{args.campaigns}"
        f"_start{args.seed_start}"
        f"_MC{args.samples}"
    )

    if args.empirical_prior is not None:

        default_name = (
            "empirical_" + default_name
        )

    output = (
        PROJECT_ROOT
        / "results"
        / "joint"
        / "datasets"
        / (args.name or default_name)
    )

    if output.exists():
        raise FileExistsError(output)

    records = []

    start_time = time.perf_counter()

    print("Controller belief:", belief_name)
    print("Environment belief: original reference")
    print("Allocation actions:", ALLOCATION_ACTIONS)
    print("Features per action:", N_FEATURES)
    print("Campaigns:", args.campaigns)
    print("Seed start:", args.seed_start)
    print("Monte Carlo samples:", args.samples)

    progress_interval = max(
        1,
        args.campaigns // 10,
    )

    for i in range(args.campaigns):

        seed = args.seed_start + i

        records.extend(
            generate_campaign(
                model,
                generator,
                seed,
                n_samples=args.samples,
            )
        )

        if (i + 1) % progress_interval == 0:

            elapsed = (
                time.perf_counter() - start_time
            )

            print(
                f"{i + 1}/{args.campaigns} "
                f"campaigns | "
                f"{elapsed:.2f} s",
                flush=True,
            )

    data = pack_records(records)

    print("\nDataset validation:")

    validate_dataset(
        data,
        args.campaigns,
    )

    summary, landscape_summary = (
        create_summary(data)
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    np.savez_compressed(
        output / "transitions.npz",
        **data,
    )

    summary.to_csv(
        output / "summary.csv",
        index=False,
    )

    landscape_summary.to_csv(
        output / "landscape_summary.csv",
        index=False,
    )

    # Save experiment configuration for reproducibility.

    configuration = {
        "belief": belief_name,
        "environment_belief": "original",
        "empirical_prior": (
            str(args.empirical_prior)
            if args.empirical_prior is not None
            else None
        ),
        "campaigns": args.campaigns,
        "seed_start": args.seed_start,
        "seed_end": (
            args.seed_start + args.campaigns - 1
        ),
        "samples": args.samples,
        "budget": BUDGET,
        "batch_size": BATCH_SIZE,
        "initial_batch": "first_48_protocols",
        "allocation_actions": list(ALLOCATION_ACTIONS),
        "features": list(STATE_ACTION_FEATURES),
        "transitions": len(records),
    }

    with open(
        output / "configuration.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            configuration,
            file,
            indent=2,
        )

    elapsed = time.perf_counter() - start_time

    print("\nAction-specific transition summary:")

    print(
        summary.round(3).to_string(
            index=False
        )
    )

    print("\nFeature shape:", data["features"].shape)

    print(
        "Successor shape:",
        data["next_features"].shape,
    )

    print("Total transitions:", len(records))

    print(
        "Dataset size:",
        round(
            (output / "transitions.npz").stat().st_size
            / 1e6,
            2,
        ),
        "MB",
    )

    print(f"Elapsed time: {elapsed:.2f} s")

    print(
        f"Time per campaign: "
        f"{elapsed / args.campaigns:.4f} s"
    )

    print("Saved to:", output)


if __name__ == "__main__":
    main()
