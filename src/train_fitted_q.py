import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from benchmark_runner import PROJECT_ROOT


COSTS = [0, 5, 10, 15, 20, 30, 50]


# Explicit feature whitelist.
FEATURE_COLUMNS = [
    "posterior_mean",
    "posterior_mean_std",
    "posterior_mean_range",
    "best_mean",
    "best_std",
    "top_two_gap",
    "top_ten_gap",
    "mean_posterior_std",
    "max_posterior_std",
    "top_ten_mean_std",
    "remaining_budget",
    "observed_mean",
    "observed_std",
    "observed_range",
    "batch_mean",
    "batch_mean_std",
    "batch_mean_uncertainty",
    "batch_max_uncertainty",
    "batch_contains_best",
    "batch_top_ten_fraction",
    "expected_improvement",
    "improvement_standard_error",
    "experiment_cost",
]


def make_regressor(seed=42):

    return ExtraTreesRegressor(
        n_estimators=100,
        min_samples_leaf=30,
        max_features=1.0,
        random_state=seed,
        n_jobs=-1,
    )


def expand_costs(transitions):

    expanded = []

    for cost in COSTS:

        data = transitions.copy()

        data["experiment_cost"] = cost

        data["reward"] = (
            data["realized_improvement"]
            - cost
        )

        expanded.append(data)

    return pd.concat(
        expanded,
        ignore_index=True,
    )


def fit_stage_models(data, seed=42):

    models = {}

    diagnostics = []

    for stage in (3, 2, 1):

        current = (
            data[data["stage"] == stage]
            .copy()
            .reset_index(drop=True)
        )

        X = current[FEATURE_COLUMNS]

        rewards = current["reward"].to_numpy()

        if stage == 3:

            future_values = np.zeros(
                len(current)
            )

        else:

            successors = (
                data[data["stage"] == stage + 1]
                .set_index(
                    ["seed", "experiment_cost"],
                    drop=False,
                )
            )

            successor_keys = pd.MultiIndex.from_frame(
                current[
                    ["seed", "experiment_cost"]
                ]
            )

            successor_features = successors.loc[
                successor_keys,
                FEATURE_COLUMNS,
            ]

            predictions = models[
                stage + 1
            ].predict(successor_features)

            future_values = np.maximum(
                0.0,
                predictions,
            )

        targets = rewards + future_values

        assert np.isfinite(targets).all()

        regressor = make_regressor(
            seed=seed + stage
        )

        regressor.fit(
            X,
            targets,
        )

        models[stage] = regressor

        diagnostics.append({

            "stage": stage,

            "samples": len(current),

            "mean_reward": float(
                rewards.mean()
            ),

            "mean_future_value": float(
                future_values.mean()
            ),

            "mean_target": float(
                targets.mean()
            ),
        })

    return models, diagnostics


def cross_fitted_successor_values(
    data,
    n_splits=5,
):

    data = data.reset_index(drop=True)

    predictions = np.full(
        len(data),
        np.nan,
    )

    groups = data["seed"].to_numpy()

    splitter = GroupKFold(
        n_splits=n_splits
    )

    for fold, (train_idx, validation_idx) in enumerate(
        splitter.split(
            data,
            groups=groups,
        )
    ):

        train = data.iloc[train_idx]

        validation = data.iloc[validation_idx]

        assert set(
            train["seed"]
        ).isdisjoint(
            validation["seed"]
        )

        print(
            f"Cross-fitting fold "
            f"{fold + 1}/{n_splits}",
            flush=True,
        )

        fold_models, _ = fit_stage_models(
            train,
            seed=100 + fold * 10,
        )

        for stage in (1, 2, 3):

            subset = validation[
                validation["stage"] == stage
            ]

            predictions[subset.index] = (
                fold_models[stage].predict(
                    subset[FEATURE_COLUMNS]
                )
            )

    assert np.isfinite(predictions).all()

    result = data.copy()

    result["oof_q"] = predictions

    return result


def fit_final_models(data):

    models = {}

    diagnostics = []

    for stage in (3, 2, 1):

        current = (
            data[data["stage"] == stage]
            .copy()
        )

        X = current[FEATURE_COLUMNS]

        rewards = current["reward"].to_numpy()

        if stage == 3:

            future_values = np.zeros(
                len(current)
            )

        else:

            successors = (
                data[data["stage"] == stage + 1]
                .set_index(
                    ["seed", "experiment_cost"],
                    drop=False,
                )
            )

            successor_keys = pd.MultiIndex.from_frame(
                current[
                    ["seed", "experiment_cost"]
                ]
            )

            successor_predictions = successors.loc[
                successor_keys,
                "oof_q",
            ].to_numpy()

            future_values = np.maximum(
                0.0,
                successor_predictions,
            )

        targets = rewards + future_values

        assert np.isfinite(targets).all()

        print(
            f"Training final stage {stage} model...",
            flush=True,
        )

        regressor = make_regressor(
            seed=42 + stage
        )

        regressor.fit(
            X,
            targets,
        )

        models[stage] = regressor

        fitted = regressor.predict(X)

        diagnostics.append({

            "stage": stage,

            "samples": len(current),

            "mean_reward": float(
                rewards.mean()
            ),

            "mean_future_value": float(
                future_values.mean()
            ),

            "mean_target": float(
                targets.mean()
            ),

            "training_rmse": float(
                np.sqrt(
                    np.mean(
                        (fitted - targets)**2
                    )
                )
            ),

            "training_continue_fraction": float(
                np.mean(fitted > 0)
            ),
        })

    return models, diagnostics


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--name",
        required=True,
    )

    parser.add_argument(
        "--folds",
        default=5,
        type=int,
    )

    args = parser.parse_args()

    start = time.perf_counter()

    transitions = pd.read_csv(
        args.dataset
    )

    assert not transitions.duplicated(
        ["seed", "stage"]
    ).any()

    assert set(
        transitions["stage"]
    ) == {1, 2, 3}

    assert (
        transitions.groupby("seed").size()
        == 3
    ).all()

    data = expand_costs(
        transitions
    )

    assert not data.duplicated(
        [
            "seed",
            "stage",
            "experiment_cost",
        ]
    ).any()

    assert np.isfinite(
        data[FEATURE_COLUMNS].to_numpy()
    ).all()

    print(
        f"Campaigns: "
        f"{transitions['seed'].nunique()}"
    )

    print(
        f"Original transitions: "
        f"{len(transitions)}"
    )

    print(
        f"Cost-expanded samples: "
        f"{len(data)}"
    )

    print(
        f"Features: "
        f"{len(FEATURE_COLUMNS)}"
    )

    # Generate out-of-fold continuation estimates.
    data = cross_fitted_successor_values(
        data,
        n_splits=args.folds,
    )

    # Train the final deployable models.
    models, diagnostics = fit_final_models(
        data
    )

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "learning"
        / "models"
        / args.name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    bundle = {

        "models": models,

        "feature_columns": FEATURE_COLUMNS,

        "costs": COSTS,

        "horizon": 4,

        "allocation": "clo",

    }

    joblib.dump(
        bundle,
        output_dir / "fitted_q.joblib",
        compress=3,
    )

    diagnostics = pd.DataFrame(
        diagnostics
    )

    diagnostics.to_csv(
        output_dir / "training_diagnostics.csv",
        index=False,
    )

    # Feature importance per decision stage.
    importance = []

    for stage, model in models.items():

        for feature, value in zip(
            FEATURE_COLUMNS,
            model.feature_importances_,
        ):

            importance.append({

                "stage": stage,

                "feature": feature,

                "importance": value,

            })

    pd.DataFrame(importance).to_csv(
        output_dir / "feature_importance.csv",
        index=False,
    )

    configuration = {

        "dataset": str(args.dataset),

        "campaigns": int(
            transitions["seed"].nunique()
        ),

        "cost_expanded_samples": len(data),

        "cross_fitting_folds": args.folds,

        "costs": COSTS,

        "feature_columns": FEATURE_COLUMNS,

        "regressor": {
            "type": "ExtraTreesRegressor",
            "n_estimators": 100,
            "min_samples_leaf": 30,
            "max_features": 1.0,
        },

    }

    with open(
        output_dir / "configuration.json",
        "w",
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4,
        )

    print("\nTraining diagnostics:\n")

    print(
        diagnostics.round(3).to_string(
            index=False
        )
    )

    elapsed = (
        time.perf_counter() - start
    )

    print(
        f"\nTraining time: {elapsed:.2f}s"
    )

    print(
        f"Model saved to: {output_dir}"
    )


if __name__ == "__main__":
    main()