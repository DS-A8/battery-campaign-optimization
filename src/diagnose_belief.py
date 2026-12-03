
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr

from belief import BayesianBelief
from allocation import clo_allocation
from training_environment import TrainingLandscapeGenerator
from stopping import expected_improvement
from empirical_belief import EmpiricalBayesianBelief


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


def prediction_metrics(
    mean,
    std,
    truth,
    mask,
):

    mean = mean[mask]
    std = std[mask]
    truth = truth[mask]

    if len(truth) == 0:
        return {}

    error = mean - truth

    variance = np.maximum(
        std**2,
        1e-8,
    )

    coverage = (
        np.abs(error)
        <= 1.96 * std
    )

    nll = 0.5 * (
        np.log(2 * np.pi * variance)
        + error**2 / variance
    )

    return {
        "protocols": len(truth),
        "rmse": np.sqrt(
            np.mean(error**2)
        ),
        "mae": np.mean(
            np.abs(error)
        ),
        "bias": np.mean(error),
        "coverage_95": np.mean(coverage),
        "mean_std": np.mean(std),
        "marginal_nll": np.mean(nll),
    }


def evaluate_campaign(
    model,
    generator,
    seed,
    n_samples,
):

    environment_rng = np.random.default_rng(
        np.random.SeedSequence(
            [seed, 100]
        )
    )

    truth, metadata = (
        generator.sample_landscape(
            environment_rng
        )
    )

    observations = (
        generator.generate_observation_table(
            truth,
            environment_rng,
            budget=BUDGET,
        )
    )

    state = model.initial_state(
        budget=BUDGET
    )

    tested = np.zeros(
        len(truth),
        dtype=bool,
    )

    optimum = truth.max()

    records = []

    for stage in range(BUDGET + 1):

        mean = state.mean
        std = state.std

        recommended_arm = (
            state.recommended_arm
        )

        regret = (
            optimum
            - truth[recommended_arm]
        )

        if np.std(mean) > 1e-10:

            rank_correlation = (
                spearmanr(mean, truth).statistic
            )

        else:

            rank_correlation = np.nan

        row = {
            "seed": seed,
            "stage": stage,
            "base_mode": metadata["base_mode"],
            "randomized": metadata["randomized"],
            "regret": regret,
            "rank_correlation": rank_correlation,
            "true_mean": truth.mean(),
            "true_std": truth.std(),
            "recommended_mean": mean[recommended_arm],
            "recommended_truth": truth[recommended_arm],
            "recommendation_bias": (
                mean[recommended_arm]
                - truth[recommended_arm]
            ),
        }

        masks = {
            "all": np.ones(
                len(truth),
                dtype=bool,
            ),
            "tested": tested,
            "untested": ~tested,
        }

        for group, mask in masks.items():

            metrics = prediction_metrics(
                mean,
                std,
                truth,
                mask,
            )

            for key, value in metrics.items():

                row[f"{group}_{key}"] = value

        if stage < BUDGET:

            arms = clo_allocation(
                model,
                state,
                BATCH_SIZE,
                stage,
            )

            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [seed, stage, 200]
                )
            )

            kg, se = expected_improvement(
                model,
                state,
                arms,
                rng,
                n_samples=n_samples,
            )

            next_state = model.update(
                state,
                arms,
                observations[stage, arms],
            )

            next_regret = (
                optimum
                - truth[
                    next_state.recommended_arm
                ]
            )

            realized_improvement = (
                regret - next_regret
            )

            row.update({
                "expected_improvement": kg,
                "improvement_se": se,
                "realized_improvement": (
                    realized_improvement
                ),
                "information_value_bias": (
                    kg - realized_improvement
                ),
            })

            tested[arms] = True

            state = next_state

        records.append(row)

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--campaigns",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--seed-start",
        type=int,
        default=800000,
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--prior-mean",
        type=float,
        default=947,
    )

    parser.add_argument(
        "--prior-std",
        type=float,
        default=164,
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=1,
    )

    parser.add_argument(
        "--name",
        required=True,
    )

    parser.add_argument(
        "--empirical-prior",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    output = (
        PROJECT_ROOT
        / "results"
        / "belief_diagnostics"
        / args.name
    )

    if output.exists():

        raise FileExistsError(output)

    protocols = pd.read_csv(
        POLICY_FILE,
        header=None,
    ).to_numpy()

    # Keep the environment distribution fixed.
    # It must not change with the tested belief.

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

    # Only the controller's belief changes.

    if args.empirical_prior is None:

        model = BayesianBelief(
            protocols,
            gamma=args.gamma,
            prior_mean=args.prior_mean,
            prior_std=args.prior_std,
            noise_std=164,
        )

    else:

        model = EmpiricalBayesianBelief(
            protocols,
            args.empirical_prior,
        )

    records = []

    print("Campaigns:", args.campaigns)

    if args.empirical_prior is None:

        print(
            "Stationary belief parameters:",
            args.prior_mean,
            args.prior_std,
            args.gamma,
        )

    else:

        print(
            "Empirical prior:",
            args.empirical_prior,
        )

    for seed in range(
        args.seed_start,
        args.seed_start + args.campaigns,
    ):

        records.extend(
            evaluate_campaign(
                model,
                generator,
                seed,
                args.samples,
            )
        )

    frame = pd.DataFrame(records)

    assert len(frame) == (
        args.campaigns * (BUDGET + 1)
    )

    assert not frame.duplicated(
        ["seed", "stage"]
    ).any()

    assert (
        frame["regret"] >= 0
    ).all()

    assert frame[
        "all_coverage_95"
    ].between(0, 1).all()

    assert np.isfinite(
        frame["all_marginal_nll"]
    ).all()

    assert (
        frame["all_mean_std"] > 0
    ).all()

    # Check that predicted and realized
    # information values align with transitions.

    for _, campaign in frame.groupby("seed"):

        campaign = campaign.sort_values(
            "stage"
        )

        regrets = campaign[
            "regret"
        ].to_numpy()

        improvements = campaign[
            "realized_improvement"
        ].to_numpy()[:-1]

        np.testing.assert_allclose(
            improvements,
            regrets[:-1] - regrets[1:],
        )

    print("\nPrediction metrics: PASS")
    print("Campaign alignment: PASS")
    print("Information value accounting: PASS")

    metrics = [
        "all_rmse",
        "all_mae",
        "all_bias",
        "all_coverage_95",
        "all_mean_std",
        "all_marginal_nll",
        "untested_rmse",
        "untested_coverage_95",
        "rank_correlation",
        "regret",
        "recommendation_bias",
        "expected_improvement",
        "realized_improvement",
        "information_value_bias",
    ]

    summary = (
        frame.groupby("stage")[metrics]
        .mean()
        .reset_index()
    )

    landscape_summary = (
        frame.groupby([
            "base_mode",
            "randomized",
            "stage",
        ])[metrics]
        .mean()
        .reset_index()
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    frame.to_csv(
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

    print("\nOverall prediction quality:")

    print(
        summary[[
            "stage",
            "all_rmse",
            "all_bias",
            "all_coverage_95",
            "all_mean_std",
            "all_marginal_nll",
            "untested_rmse",
            "rank_correlation",
            "regret",
        ]].round(3).to_string(index=False)
    )

    print("\nLandscape prediction quality:")

    print(
        landscape_summary[[
            "base_mode",
            "randomized",
            "stage",
            "all_rmse",
            "all_coverage_95",
            "all_mean_std",
            "rank_correlation",
            "regret",
        ]].round(3).to_string(index=False)
    )

    print("\nInformation value calibration:")

    print(
        landscape_summary[
            landscape_summary["stage"].between(1, 3)
        ][[
            "base_mode",
            "randomized",
            "stage",
            "expected_improvement",
            "realized_improvement",
            "information_value_bias",
        ]].round(3).to_string(index=False)
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print(f"\nElapsed time: {elapsed:.2f} s")
    print("Saved to:", output)


if __name__ == "__main__":
    main()
