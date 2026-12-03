import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from benchmark_runner import PROJECT_ROOT

from train_fitted_q import (
    COSTS,
    FEATURE_COLUMNS,
)


THRESHOLDS = [
    80, 90, 100, 110, 120, 130
]


def predict_values(data, bundle):

    assert (
        bundle["feature_columns"]
        == FEATURE_COLUMNS
    )

    predictions = np.full(
        len(data),
        np.nan,
    )

    for stage in (1, 2, 3):

        mask = (
            data["stage"] == stage
        )

        X = data.loc[
            mask,
            FEATURE_COLUMNS,
        ]

        predictions[mask.to_numpy()] = (
            bundle["models"][stage].predict(X)
        )

    assert np.isfinite(predictions).all()

    return predictions


def evaluate_campaign(
    trajectory,
    cost,
):

    trajectory = (
        trajectory
        .sort_values("stage")
        .reset_index(drop=True)
    )

    assert list(
        trajectory["stage"]
    ) == [1, 2, 3]

    # Recover regret after each completed round.
    regrets = np.append(
        trajectory["current_regret"].to_numpy(),
        trajectory["next_regret"].iloc[-1],
    )

    records = []

    def record(method, horizon, parameter=0):

        regret = float(
            regrets[horizon - 1]
        )

        records.append({

            "seed": int(
                trajectory["seed"].iloc[0]
            ),

            "base_mode": (
                trajectory["base_mode"].iloc[0]
            ),

            "randomized": bool(
                trajectory["randomized"].iloc[0]
            ),

            "experiment_cost": cost,

            "method": method,

            "parameter": parameter,

            "rounds": horizon,

            "tests": horizon * 48,

            "regret": regret,

            "total_cost": (
                regret + cost * horizon
            ),

        })

    # ------------------------------------
    # Original fixed budget
    # ------------------------------------

    record("fixed_4", 4, 4)

    # ------------------------------------
    # Candidate fixed horizons
    # ------------------------------------

    for horizon in (1, 2, 3, 4):

        record(
            "fixed",
            horizon,
            horizon,
        )

    # ------------------------------------
    # Uncertainty stopping
    # ------------------------------------

    for threshold in THRESHOLDS:

        horizon = 4

        for row in trajectory.itertuples():

            if row.mean_posterior_std <= threshold:

                horizon = row.stage

                break

        record(
            "uncertainty",
            horizon,
            threshold,
        )

    # ------------------------------------
    # Bayesian myopic stopping
    # ------------------------------------

    horizon = 4

    for row in trajectory.itertuples():

        if row.baseline_expected_improvement <= cost:

            horizon = row.stage

            break

    record(
        "bayesian_myopic",
        horizon,
    )

    # ------------------------------------
    # Learned myopic stopping
    # ------------------------------------

    horizon = 4

    for row in trajectory.itertuples():

        if row.q_myopic <= 0:

            horizon = row.stage

            break

    record(
        "learned_myopic",
        horizon,
    )

    # ------------------------------------
    # Fitted Q stopping
    # ------------------------------------

    horizon = 4

    for row in trajectory.itertuples():

        if row.q_fqi <= 0:

            horizon = row.stage

            break

    record(
        "fitted_q",
        horizon,
    )

    return records


def summarize(data, group_columns):

    return (
        data.groupby(group_columns)
        .agg(

            campaigns=("seed", "count"),

            mean_rounds=("rounds", "mean"),

            mean_tests=("tests", "mean"),

            mean_regret=("regret", "mean"),

            mean_total_cost=("total_cost", "mean"),

            std_total_cost=("total_cost", "std"),

            stop_after_first=(
                "rounds",
                lambda x: (x == 1).mean(),
            ),

            use_full_budget=(
                "rounds",
                lambda x: (x == 4).mean(),
            ),

        )
        .reset_index()
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--fqi-model",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--myopic-model",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--name",
        required=True,
    )

    parser.add_argument(
        "--frozen-baselines",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    transitions = pd.read_csv(
        args.dataset
    )

    if "baseline_expected_improvement" not in transitions:
        raise ValueError(
            "Dataset requires the 4096-sample "
            "Bayesian baseline estimates."
    )



    fqi = joblib.load(
        args.fqi_model
    )

    myopic = joblib.load(
        args.myopic_model
    )

    assert not transitions.duplicated(
        ["seed", "stage"]
    ).any()

    assert (
        transitions.groupby("seed").size()
        == 3
    ).all()

    records = []

    prediction_records = []

    for cost in COSTS:

        data = transitions.copy()

        data["experiment_cost"] = cost

        data["q_fqi"] = predict_values(
            data,
            fqi,
        )

        data["q_myopic"] = predict_values(
            data,
            myopic,
        )

        # At stage 3, fitted Q and learned myopic
        # have the same mathematical target.

        terminal_decisions = data[
            data["stage"] == 3
        ]

        np.testing.assert_allclose(
            terminal_decisions["q_fqi"],
            terminal_decisions["q_myopic"],
            rtol=1e-8,
            atol=1e-8,
        )

        prediction_records.append(
            data[
                [
                    "seed",
                    "stage",
                    "base_mode",
                    "randomized",
                    "experiment_cost",
                    "q_fqi",
                    "q_myopic",
                    "expected_improvement",
                ]
            ].copy()
        )

        for _, trajectory in data.groupby("seed"):

            records.extend(
                evaluate_campaign(
                    trajectory,
                    cost,
                )
            )

        print(
            f"Cost {cost}: evaluation complete",
            flush=True,
        )

    campaigns = pd.DataFrame(
        records
    )

    # Verify stopping feasibility.
    assert campaigns["rounds"].between(
        1, 4
    ).all()

    assert (
        campaigns["regret"] >= 0
    ).all()

    assert (
        campaigns["tests"]
        == campaigns["rounds"] * 48
    ).all()

    np.testing.assert_allclose(
        campaigns["total_cost"],
        (
            campaigns["regret"]
            + campaigns["experiment_cost"]
            * campaigns["rounds"]
        ),
    )

    summary = summarize(
        campaigns,
        [
            "experiment_cost",
            "method",
            "parameter",
        ],
    )

    landscape_summary = summarize(
        campaigns,
        [
            "experiment_cost",
            "method",
            "parameter",
            "base_mode",
            "randomized",
        ],
    )

# Development-set baseline selection.

    selected = []

    if args.frozen_baselines is None:

        # Parameter selection allowed on development
        # data only.

        for cost in COSTS:

            subset = summary[
                summary["experiment_cost"] == cost
            ]

            for method in ("fixed", "uncertainty"):

                candidates = subset[
                    subset["method"] == method
                ].sort_values(
                    [
                        "mean_total_cost",
                        "mean_rounds",
                        "parameter",
                    ]
                )

                selected.append(
                    candidates.iloc[0].to_dict()
                )

    else:

        # Evaluate predetermined parameters without
        # reoptimizing them on the test dataset.

        frozen = pd.read_csv(
            args.frozen_baselines
        )

        for cost in COSTS:

            for method in ("fixed", "uncertainty"):

                choice = frozen[
                    (frozen["experiment_cost"] == cost)
                    & (frozen["method"] == method)
                ]

                assert len(choice) == 1

                parameter = choice["parameter"].iloc[0]

                outcome = summary[
                    (summary["experiment_cost"] == cost)
                    & (summary["method"] == method)
                    & (summary["parameter"] == parameter)
                ]

                assert len(outcome) == 1

                selected.append(
                    outcome.iloc[0].to_dict()
                )

    selected = pd.DataFrame(selected)
    comparison = pd.concat(

        [

            summary[
                summary["method"].isin(
                    [
                        "fixed_4",
                        "bayesian_myopic",
                        "learned_myopic",
                        "fitted_q",
                    ]
                )
            ],

            selected,

        ],

        ignore_index=True,

    ).sort_values(
        [
            "experiment_cost",
            "mean_total_cost",
        ]
    )

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "learning"
        / "evaluations"
        / args.name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    campaigns.to_csv(
        output_dir / "campaigns.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    landscape_summary.to_csv(
        output_dir / "landscape_summary.csv",
        index=False,
    )

    selected.to_csv(
        output_dir / "selected_baselines.csv",
        index=False,
    )

    comparison.to_csv(
        output_dir / "comparison.csv",
        index=False,
    )

    pd.concat(
        prediction_records,
        ignore_index=True,
    ).to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    print(
        "\nTerminal-stage consistency: PASS"
    )

    print(
        "Stopping feasibility checks: PASS"
    )

    if args.frozen_baselines is None:
        print("\nDevelopment comparison:\n")
    else:
        print("\nFrozen-policy test comparison:\n")

    print(

        comparison[
            [
                "experiment_cost",
                "method",
                "parameter",
                "mean_rounds",
                "mean_regret",
                "mean_total_cost",
            ]
        ]
        .round(3)
        .to_string(index=False)

    )

    print(
        f"\nEvaluation saved to: {output_dir}"
    )


if __name__ == "__main__":
    main()