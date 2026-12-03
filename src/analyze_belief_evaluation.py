from pathlib import Path
import time

import numpy as np
import pandas as pd

from belief import BayesianBelief
from empirical_belief import EmpiricalBayesianBelief
from training_environment import TrainingLandscapeGenerator

from benchmark_runner import (
    PROJECT_ROOT,
    POLICY_FILE,
)


ROOT = PROJECT_ROOT / "results" / "learning"

OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "belief_analysis"
    / "final_v1"
)

PRIOR_FILE = (
    PROJECT_ROOT
    / "results"
    / "belief_calibration"
    / "v1"
    / "empirical_prior.npz"
)

N_BOOTSTRAP = 10000
SEED_START = 900000
N_CAMPAIGNS = 5000

COSTS = [0, 5, 10, 15, 20, 30, 50]

BELIEFS = {
    "original": "original_belief_final_v1",
    "empirical": "empirical_belief_final_v1",
}

METHODS = [
    "fixed_4",
    "bayesian_myopic",
    "learned_myopic",
    "fitted_q",
]


def verify_alignment():

    frames = {}

    for belief, name in BELIEFS.items():

        frames[belief] = pd.read_csv(
            ROOT
            / "datasets"
            / name
            / "transitions.csv"
        ).sort_values(
            ["seed", "stage"]
        ).reset_index(drop=True)

    a = frames["original"]
    b = frames["empirical"]

    columns = [
        "seed",
        "stage",
        "base_mode",
        "randomized",
    ]

    pd.testing.assert_frame_equal(
        a[columns],
        b[columns],
    )

    initial_columns = [
        "seed",
        "observed_mean",
        "observed_std",
        "observed_range",
    ]

    pd.testing.assert_frame_equal(
        a.loc[
            a["stage"] == 1,
            initial_columns,
        ].reset_index(drop=True),
        b.loc[
            b["stage"] == 1,
            initial_columns,
        ].reset_index(drop=True),
    )

    np.testing.assert_array_equal(
        a["seed"].unique(),
        np.arange(
            SEED_START,
            SEED_START + N_CAMPAIGNS,
        ),
    )

    print("Paired dataset alignment: PASS")

    return a


def load_evaluations():

    frames = []

    for belief, name in BELIEFS.items():

        frame = pd.read_csv(
            ROOT
            / "evaluations"
            / name
            / "campaigns.csv"
        )

        frame = frame[
            frame["method"].isin(METHODS)
        ].copy()

        # Support the naming used by the
        # existing evaluation scripts.

        aliases = {
            "rounds": [
                "stage",
                "stop_stage",
                "stopping_stage",
            ],
            "regret": [
                "final_regret",
                "recommendation_regret",
            ],
            "total_cost": [
                "economic_cost",
                "objective",
            ],
        }

        for target, candidates in aliases.items():

            if target not in frame.columns:

                for candidate in candidates:

                    if candidate in frame.columns:

                        frame = frame.rename(
                            columns={
                                candidate: target
                            }
                        )

                        break

        required = [
            "seed",
            "base_mode",
            "randomized",
            "method",
            "experiment_cost",
            "rounds",
            "regret",
            "total_cost",
        ]

        missing = [
            col for col in required
            if col not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns: {missing}. "
                f"Available: {list(frame.columns)}"
            )

        frame = frame[required].copy()

        frame["belief"] = belief

        frames.append(frame)

    return pd.concat(
        frames,
        ignore_index=True,
    )


def zero_experiment_benchmark(reference):

    protocols = np.loadtxt(
        POLICY_FILE,
        delimiter=",",
        ndmin=2,
    )

    original = BayesianBelief(
        protocols,
        gamma=1,
        prior_mean=947,
        prior_std=164,
        noise_std=164,
    )

    empirical = EmpiricalBayesianBelief(
        protocols,
        PRIOR_FILE,
    )

    generator = TrainingLandscapeGenerator(
        original
    )

    recommendations = {
        "original": (
            original.initial_state()
            .recommended_arm
        ),
        "empirical": (
            empirical.initial_state()
            .recommended_arm
        ),
    }

    metadata_reference = (
        reference[
            reference["stage"] == 1
        ]
        .set_index("seed")
    )

    records = []

    for seed in range(
        SEED_START,
        SEED_START + N_CAMPAIGNS,
    ):

        rng = np.random.default_rng(
            np.random.SeedSequence(
                [seed, 100]
            )
        )

        lifetimes, metadata = (
            generator.sample_landscape(rng)
        )

        ref = metadata_reference.loc[seed]

        assert (
            metadata["base_mode"]
            == ref["base_mode"]
        )

        assert (
            metadata["randomized"]
            == ref["randomized"]
        )

        optimum = float(lifetimes.max())

        for belief, arm in recommendations.items():

            regret = float(
                optimum - lifetimes[arm]
            )

            for cost in COSTS:

                records.append({
                    "seed": seed,
                    "base_mode": metadata["base_mode"],
                    "randomized": metadata["randomized"],
                    "belief": belief,
                    "method": "zero_experiments",
                    "experiment_cost": cost,
                    "rounds": 0,
                    "regret": regret,
                    "total_cost": regret,
                })

    print("Zero-experiment benchmark: PASS")

    return pd.DataFrame(records)


def validate_results(results):

    keys = [
        "belief",
        "method",
        "experiment_cost",
        "seed",
    ]

    assert not results.duplicated(keys).any()

    counts = results.groupby(
        [
            "belief",
            "method",
            "experiment_cost",
        ]
    ).size()

    assert len(counts) == (
        2 * 5 * len(COSTS)
    )

    assert (counts == N_CAMPAIGNS).all()

    assert results["rounds"].between(
        0, 4
    ).all()

    assert (results["regret"] >= 0).all()

    np.testing.assert_allclose(
        results["total_cost"],
        (
            results["regret"]
            + results["rounds"]
            * results["experiment_cost"]
        ),
        atol=1e-6,
    )

    numeric = results[
        ["rounds", "regret", "total_cost"]
    ].to_numpy()

    assert np.isfinite(numeric).all()

    print("Economic objective accounting: PASS")
    print("Complete paired evaluations: PASS")


def bootstrap_mean(values, rng):

    values = np.asarray(
        values,
        dtype=float,
    )

    n = len(values)

    if n == 0:
        raise ValueError(
            "Empty bootstrap sample."
        )

    estimates = np.empty(
        N_BOOTSTRAP,
        dtype=float,
    )

    chunk_size = 200

    for start in range(
        0,
        N_BOOTSTRAP,
        chunk_size,
    ):

        end = min(
            start + chunk_size,
            N_BOOTSTRAP,
        )

        indices = rng.integers(
            0,
            n,
            size=(end - start, n),
        )

        estimates[start:end] = (
            values[indices].mean(axis=1)
        )

    lower, upper = np.quantile(
        estimates,
        [0.025, 0.975],
    )

    return (
        float(values.mean()),
        float(lower),
        float(upper),
    )


def comparison_definitions():

    comparisons = []

    # Compare identical controllers
    # across belief models.

    for method in METHODS:

        comparisons.append((
            f"belief_improvement_{method}",
            ("original", method),
            ("empirical", method),
        ))

    # Isolate learning and planning.

    for belief in BELIEFS:

        comparisons.extend([
            (
                f"{belief}_learning",
                (belief, "bayesian_myopic"),
                (belief, "learned_myopic"),
            ),
            (
                f"{belief}_planning",
                (belief, "learned_myopic"),
                (belief, "fitted_q"),
            ),
            (
                f"{belief}_fqi_vs_bayesian",
                (belief, "bayesian_myopic"),
                (belief, "fitted_q"),
            ),
            (
                f"{belief}_fqi_vs_fixed4",
                (belief, "fixed_4"),
                (belief, "fitted_q"),
            ),
        ])

    # Evaluate whether experimentation
    # is worthwhile relative to the
    # empirical prior alone.

    for method in METHODS:

        comparisons.append((
            f"empirical_{method}_vs_zero",
            ("empirical", "zero_experiments"),
            ("empirical", method),
        ))

    # Compare the improved learned
    # controller to the original benchmark.

    comparisons.append((
        "empirical_fqi_vs_original_fixed4",
        ("original", "fixed_4"),
        ("empirical", "fitted_q"),
    ))

    return comparisons


def get_policy(results, policy, cost):

    belief, method = policy

    return results[
        (results["belief"] == belief)
        & (results["method"] == method)
        & (
            results["experiment_cost"]
            == cost
        )
    ].sort_values("seed")


def landscape_groups(frame):

    yield "overall", frame

    yield (
        "all_original",
        frame[~frame["randomized"]],
    )

    yield (
        "all_randomized",
        frame[frame["randomized"]],
    )

    for (mode, randomized), group in (
        frame.groupby(
            ["base_mode", "randomized"]
        )
    ):

        label = (
            f"{mode}_randomized"
            if randomized
            else f"{mode}_original"
        )

        yield label, group


def paired_analysis(results):

    rng = np.random.default_rng(98765)

    records = []

    metrics = {
        "total_cost": "economic_cost_saved",
        "regret": "regret_reduction",
        "rounds": "rounds_saved",
    }

    for name, baseline, candidate in (
        comparison_definitions()
    ):

        for cost in COSTS:

            a = get_policy(
                results,
                baseline,
                cost,
            )

            b = get_policy(
                results,
                candidate,
                cost,
            )

            keys = [
                "seed",
                "base_mode",
                "randomized",
            ]

            paired = a.merge(
                b,
                on=keys,
                suffixes=("_baseline", "_candidate"),
                validate="one_to_one",
            )

            assert len(paired) == N_CAMPAIGNS

            for group_name, group in (
                landscape_groups(paired)
            ):

                for metric, label in metrics.items():

                    differences = (
                        group[f"{metric}_baseline"]
                        - group[f"{metric}_candidate"]
                    ).to_numpy()

                    mean, lower, upper = (
                        bootstrap_mean(
                            differences,
                            rng,
                        )
                    )

                    records.append({
                        "comparison": name,
                        "experiment_cost": cost,
                        "landscape_group": group_name,
                        "metric": label,
                        "campaigns": len(group),
                        "mean": mean,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "positive_ci": lower > 0,
                        "negative_ci": upper < 0,
                    })

        print(
            f"{name}: complete",
            flush=True,
        )

    return pd.DataFrame(records)


def main():

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    start = time.perf_counter()

    reference = verify_alignment()

    results = load_evaluations()

    zero = zero_experiment_benchmark(
        reference
    )

    results = pd.concat(
        [results, zero],
        ignore_index=True,
    )

    validate_results(results)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    metrics = [
        "rounds",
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

    summary["tests"] = (
        48 * summary["rounds"]
    )

    summary["duration_days"] = (
        4 * summary["rounds"]
    )

    summary.to_csv(
        OUTPUT / "summary.csv",
        index=False,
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

    landscape_summary.to_csv(
        OUTPUT / "landscape_summary.csv",
        index=False,
    )

    zero.to_csv(
        OUTPUT / "zero_experiments.csv",
        index=False,
    )

    print("\nZero-experiment regret:")

    print(
        summary[
            (
                summary["method"]
                == "zero_experiments"
            )
            & (
                summary["experiment_cost"]
                == 0
            )
        ].round(3).to_string(index=False)
    )

    print("\nCost-five comparison:")

    print(
        summary[
            summary["experiment_cost"] == 5
        ].round(3).to_string(index=False)
    )

    print("\nStarting paired bootstrap...\n")

    intervals = paired_analysis(results)

    intervals.to_csv(
        OUTPUT / "paired_confidence_intervals.csv",
        index=False,
    )

    overall = intervals[
        intervals["landscape_group"]
        == "overall"
    ]

    overall.to_csv(
        OUTPUT / "overall_confidence_intervals.csv",
        index=False,
    )

    primary = [
        "belief_improvement_bayesian_myopic",
        "original_learning",
        "original_planning",
        "empirical_learning",
        "empirical_planning",
        "empirical_fqi_vs_zero",
        "empirical_fqi_vs_original_fixed4",
    ]

    selected = overall[
        overall["comparison"].isin(primary)
        & (
            overall["metric"]
            == "economic_cost_saved"
        )
    ]

    print("\nPrimary economic comparisons:")

    print(
        selected[
            [
                "comparison",
                "experiment_cost",
                "mean",
                "ci_lower",
                "ci_upper",
            ]
        ].round(3).to_string(index=False)
    )

    randomized = intervals[
        (
            intervals["landscape_group"]
            == "all_randomized"
        )
        & (
            intervals["experiment_cost"]
            == 5
        )
        & (
            intervals["metric"]
            == "economic_cost_saved"
        )
        & intervals["comparison"].isin(primary)
    ]

    print("\nRandomized landscapes at cost five:")

    print(
        randomized[
            [
                "comparison",
                "campaigns",
                "mean",
                "ci_lower",
                "ci_upper",
            ]
        ].round(3).to_string(index=False)
    )

    elapsed = time.perf_counter() - start

    print(
        f"\nConfidence intervals: "
        f"{len(intervals)}"
    )

    print(f"Elapsed: {elapsed:.2f}s")

    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()