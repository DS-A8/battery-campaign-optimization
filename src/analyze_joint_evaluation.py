
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS = {
    "total_cost": "economic_cost_saved",
    "regret": "regret_reduction",
    "rounds": "rounds_saved",
}

# Format:
# comparison name, focal method, comparator, comparator parameter
#
# "selected" uses the frozen development-selected baseline.
# Positive differences always favor the focal method.

COMPARISONS = [
    (
        "joint_vs_stopping_fqi",
        "joint_fitted_q",
        "stopping_fitted_q",
        0,
    ),
    (
        "joint_vs_restricted_fqi",
        "joint_fitted_q",
        "joint_fqi_clo_only",
        0,
    ),
    (
        "joint_vs_joint_myopic",
        "joint_fitted_q",
        "joint_learned_myopic",
        0,
    ),
    (
        "joint_vs_full_clo",
        "joint_fitted_q",
        "fixed_clo",
        4,
    ),
    (
        "joint_vs_tuned_clo",
        "joint_fitted_q",
        "fixed_clo",
        "selected",
    ),
    (
        "joint_vs_tuned_greedy",
        "joint_fitted_q",
        "fixed_greedy",
        "selected",
    ),
    (
        "joint_vs_bayesian",
        "joint_fitted_q",
        "bayesian_myopic",
        0,
    ),
    (
        "joint_vs_uncertainty",
        "joint_fitted_q",
        "uncertainty",
        "selected",
    ),
    (
        "joint_myopic_vs_stopping_myopic",
        "joint_learned_myopic",
        "stopping_learned_myopic",
        0,
    ),
    # Replicate the principal milestone 3 comparisons
    # on the new independent test campaigns.
    (
        "stopping_fqi_vs_full_clo",
        "stopping_fitted_q",
        "fixed_clo",
        4,
    ),
    (
        "stopping_fqi_vs_tuned_clo",
        "stopping_fitted_q",
        "fixed_clo",
        "selected",
    ),
    (
        "stopping_fqi_vs_bayesian",
        "stopping_fitted_q",
        "bayesian_myopic",
        0,
    ),
    (
        "stopping_fqi_vs_stopping_myopic",
        "stopping_fitted_q",
        "stopping_learned_myopic",
        0,
    ),
]


def bootstrap_mean(
    differences,
    rng,
    n_bootstrap=10000,
    chunk_size=200,
):

    differences = np.asarray(
        differences,
        dtype=float,
    )

    assert differences.ndim == 2
    assert len(differences) > 1
    assert np.isfinite(differences).all()

    n, n_metrics = differences.shape

    estimates = np.empty(
        (n_bootstrap, n_metrics),
        dtype=float,
    )

    for start in range(
        0, n_bootstrap, chunk_size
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
        axis=0,
    )

    return (
        differences.mean(axis=0),
        lower,
        upper,
    )


def get_policy(
    frame,
    method,
    parameter,
):

    result = frame[
        (frame["method"] == method)
        & (frame["parameter"] == parameter)
    ].copy()

    assert not result.empty

    assert not result["seed"].duplicated().any()

    return result.set_index(
        "seed"
    ).sort_index()


def pair_policies(
    frame,
    focal_method,
    comparator_method,
    comparator_parameter,
):

    focal = get_policy(
        frame,
        focal_method,
        0,
    )

    comparator = get_policy(
        frame,
        comparator_method,
        comparator_parameter,
    )

    np.testing.assert_array_equal(
        focal.index.to_numpy(),
        comparator.index.to_numpy(),
    )

    for column in [
        "base_mode",
        "randomized",
    ]:

        np.testing.assert_array_equal(
            focal[column].to_numpy(),
            comparator[column].to_numpy(),
        )

    columns = list(METRICS)

    differences = (
        comparator[columns].to_numpy()
        - focal[columns].to_numpy()
    )

    # Check the economic decomposition:
    # cost saved = regret reduction + c * rounds saved.

    cost = float(
        focal["experiment_cost"].iloc[0]
    )

    np.testing.assert_allclose(
        differences[:, 0],
        differences[:, 1]
        + cost * differences[:, 2],
        atol=1e-8,
    )

    return focal, comparator, differences


def analyze_comparison(
    frame,
    comparison,
    selected_baselines,
    cost,
    rng,
    n_bootstrap,
):

    (
        comparison_name,
        focal_method,
        comparator_method,
        comparator_parameter,
    ) = comparison

    if comparator_parameter == "selected":

        selected = selected_baselines[
            (
                selected_baselines["method"]
                == comparator_method
            )
            & (
                selected_baselines["experiment_cost"]
                == cost
            )
        ]

        assert len(selected) == 1

        comparator_parameter = int(
            selected["parameter"].iloc[0]
        )

    focal, comparator, differences = (
        pair_policies(
            frame,
            focal_method,
            comparator_method,
            comparator_parameter,
        )
    )

    groups = [
        (
            "overall",
            np.ones(
                len(focal),
                dtype=bool,
            ),
        )
    ]

    for mode in sorted(
        focal["base_mode"].unique()
    ):

        for randomized in [False, True]:

            mask = (
                (
                    focal["base_mode"].to_numpy()
                    == mode
                )
                & (
                    focal["randomized"].to_numpy()
                    == randomized
                )
            )

            label = (
                f"{mode}_randomized"
                if randomized
                else f"{mode}_original"
            )

            groups.append(
                (label, mask)
            )

    records = []

    for label, mask in groups:

        assert mask.sum() > 1

        means, lower, upper = (
            bootstrap_mean(
                differences[mask],
                rng,
                n_bootstrap=n_bootstrap,
            )
        )

        for i, (
            column,
            metric,
        ) in enumerate(METRICS.items()):

            if lower[i] > 0:

                conclusion = "focal_better"

            elif upper[i] < 0:

                conclusion = "comparator_better"

            else:

                conclusion = "inconclusive"

            records.append({
                "comparison": comparison_name,
                "focal_method": focal_method,
                "comparator_method": comparator_method,
                "comparator_parameter": (
                    comparator_parameter
                ),
                "experiment_cost": cost,
                "landscape": label,
                "metric": metric,
                "campaigns": int(mask.sum()),
                "focal_mean": (
                    focal[column].to_numpy()[mask].mean()
                ),
                "comparator_mean": (
                    comparator[column]
                    .to_numpy()[mask].mean()
                ),
                "mean_difference": means[i],
                "ci_lower": lower[i],
                "ci_upper": upper[i],
                "conclusion": conclusion,
            })

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--evaluation",
        type=Path,
        default=Path(
            "results/joint/evaluations/final_test_v1"
        ),
    )

    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=98765,
    )

    args = parser.parse_args()

    if args.bootstrap < 100:

        raise ValueError(
            "Use at least 100 bootstrap resamples"
        )

    start_time = time.perf_counter()

    frame = pd.read_csv(
        args.evaluation / "campaigns.csv"
    )

    selected_baselines = pd.read_csv(
        args.evaluation / "selected_baselines.csv"
    )

    costs = sorted(
        frame["experiment_cost"].unique()
    )

    n_campaigns = frame["seed"].nunique()

    rng = np.random.default_rng(
        args.seed
    )

    print("Independent campaigns:", n_campaigns)
    print("Comparisons:", len(COMPARISONS))
    print("Experimental costs:", costs)
    print("Bootstrap resamples:", args.bootstrap)

    records = []

    for cost in costs:

        cost_frame = frame[
            frame["experiment_cost"] == cost
        ]

        for comparison in COMPARISONS:

            records.extend(
                analyze_comparison(
                    cost_frame,
                    comparison,
                    selected_baselines,
                    cost,
                    rng,
                    args.bootstrap,
                )
            )

        print(
            f"Cost {cost:g}: completed",
            flush=True,
        )

    results = pd.DataFrame(records)

    expected_rows = (
        len(COMPARISONS)
        * len(costs)
        * 7
        * len(METRICS)
    )

    assert len(results) == expected_rows

    assert np.all(
        results["ci_lower"]
        <= results["ci_upper"]
    )

    overall = results[
        results["landscape"] == "overall"
    ]

    assert np.all(
        overall["campaigns"] == n_campaigns
    )

    print("\nPaired campaign alignment: PASS")
    print("Economic decomposition: PASS")
    print("Complete statistical comparisons: PASS")

    results.to_csv(
        args.evaluation
        / "paired_confidence_intervals.csv",
        index=False,
    )

    overall.to_csv(
        args.evaluation
        / "overall_confidence_intervals.csv",
        index=False,
    )

    economic = overall[
        overall["metric"] == "economic_cost_saved"
    ]

    print("\nOverall economic improvements:")

    for name, group in economic.groupby(
        "comparison",
        sort=False,
    ):

        print(f"\n{name}")

        print(
            group[
                [
                    "experiment_cost",
                    "mean_difference",
                    "ci_lower",
                    "ci_upper",
                    "conclusion",
                ]
            ].round(3).to_string(
                index=False
            )
        )

    # Detailed landscape results at the illustrative
    # cost-5 operating point.

    landscape = results[
        (results["experiment_cost"] == 5)
        & (results["landscape"] != "overall")
        & (
            results["comparison"].isin([
                "joint_vs_stopping_fqi",
                "joint_vs_restricted_fqi",
                "joint_vs_joint_myopic",
                "stopping_fqi_vs_full_clo",
            ])
        )
        & (
            results["metric"]
            == "economic_cost_saved"
        )
    ]

    print("\nLandscape-specific results at cost 5:")

    print(
        landscape[
            [
                "comparison",
                "landscape",
                "campaigns",
                "mean_difference",
                "ci_lower",
                "ci_upper",
                "conclusion",
            ]
        ].round(3).to_string(
            index=False
        )
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print("\nConfidence interval records:", len(results))
    print(f"Elapsed time: {elapsed:.2f} s")
    print("Saved to:", args.evaluation)


if __name__ == "__main__":
    main()