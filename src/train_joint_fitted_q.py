
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from joint_allocation import ALLOCATION_ACTIONS
from generate_joint_training_data import (
    STATE_ACTION_FEATURES,
    N_ACTIONS,
    N_FEATURES,
    BUDGET,
)

from train_fitted_q import COSTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

COSTS = np.asarray(COSTS, dtype=np.float32)

INPUT_NAMES = (
    list(STATE_ACTION_FEATURES)
    + [
        f"action_{action}"
        for action in ALLOCATION_ACTIONS
    ]
    + ["experiment_cost"]
)

N_INPUTS = len(INPUT_NAMES)

ACTION_ENCODING = np.eye(
    N_ACTIONS,
    dtype=np.float32,
)


def make_regressor(seed, trees=64):

    return ExtraTreesRegressor(
        n_estimators=trees,
        min_samples_leaf=40,
        max_features=1.0,
        random_state=seed,
        n_jobs=-1,
    )


def load_dataset(path):

    with np.load(
        path,
        allow_pickle=False,
    ) as archive:

        data = {
            key: archive[key]
            for key in archive.files
        }

    assert tuple(
        data["action_names"]
    ) == ALLOCATION_ACTIONS

    assert list(
        data["feature_names"]
    ) == list(STATE_ACTION_FEATURES)

    assert data["features"].shape[1] == N_FEATURES

    assert data["next_features"].shape[1:] == (
        N_ACTIONS,
        N_FEATURES,
    )

    assert np.isfinite(data["features"]).all()
    assert np.isfinite(data["next_features"]).all()

    return data


def build_inputs(features, actions, costs):
    """Construct observable regression inputs."""

    features = np.asarray(
        features,
        dtype=np.float32,
    )

    actions = np.asarray(
        actions,
        dtype=int,
    ).reshape(-1)

    costs = np.asarray(
        costs,
        dtype=np.float32,
    ).reshape(-1, 1)

    assert len(features) == len(actions)
    assert len(features) == len(costs)

    return np.concatenate(
        [
            features,
            ACTION_ENCODING[actions],
            costs,
        ],
        axis=1,
    )


def expand_stage(data, indices):
    """Expand transitions across experimental costs."""

    n_costs = len(COSTS)

    repeated = np.repeat(
        indices,
        n_costs,
    )

    costs = np.tile(
        COSTS,
        len(indices),
    )

    X = build_inputs(
        data["features"][repeated],
        data["action"][repeated],
        costs,
    )

    rewards = (
        data["improvement"][repeated]
        - costs
    )

    return X, rewards, repeated, costs


def predict_action_values(
    model,
    candidate_features,
    experiment_cost,
):
    """
    Predict values for all five actions at one state.

    Used during subsequent closed-loop evaluation.
    """

    candidate_features = np.asarray(
        candidate_features,
        dtype=np.float32,
    )

    assert candidate_features.shape == (
        N_ACTIONS,
        N_FEATURES,
    )

    X = build_inputs(
        candidate_features,
        np.arange(N_ACTIONS),
        np.full(
            N_ACTIONS,
            experiment_cost,
        ),
    )

    return model.predict(X)


def predict_successor_values(
    model,
    next_features,
    costs,
    chunk_size=2048,
):
    """
    Calculate max(0, max_a Q(s', a)).

    Process chunks to avoid constructing one very
    large successor feature matrix.
    """

    n = len(costs)

    values = np.empty(
        n,
        dtype=np.float64,
    )

    for start in range(0, n, chunk_size):

        end = min(
            start + chunk_size,
            n,
        )

        size = end - start

        features = next_features[
            start:end
        ].reshape(
            size * N_ACTIONS,
            N_FEATURES,
        )

        actions = np.tile(
            np.arange(N_ACTIONS),
            size,
        )

        repeated_costs = np.repeat(
            costs[start:end],
            N_ACTIONS,
        )

        X = build_inputs(
            features,
            actions,
            repeated_costs,
        )

        predictions = model.predict(
            X
        ).reshape(
            size,
            N_ACTIONS,
        )

        values[start:end] = np.maximum(
            0.0,
            predictions.max(axis=1),
        )

    return values


def fit_backward(
    data,
    allowed_indices,
    seed,
    trees,
):
    """
    Train a complete backward model sequence.

    Used inside each cross-fitting fold.
    """

    models = {}

    for stage in range(BUDGET - 1, 0, -1):

        indices = allowed_indices[
            data["stage"][allowed_indices] == stage
        ]

        X, rewards, repeated, costs = (
            expand_stage(data, indices)
        )

        if stage == BUDGET - 1:

            future = np.zeros_like(
                rewards
            )

        else:

            future = predict_successor_values(
                models[stage + 1],
                data["next_features"][repeated],
                costs,
            )

        targets = rewards + future

        assert np.isfinite(targets).all()

        model = make_regressor(
            seed + stage,
            trees=trees,
        )

        model.fit(
            X,
            targets,
        )

        models[stage] = model

    return models


def cross_fitted_future_values(
    data,
    folds,
    trees,
):
    """
    Estimate successor values using models trained
    on entirely different campaigns.
    """

    n = len(data["seed"])

    future_values = np.full(
        (n, len(COSTS)),
        np.nan,
        dtype=np.float64,
    )

    future_values[
        data["done"]
    ] = 0.0

    splitter = GroupKFold(
        n_splits=folds
    )

    groups = data["seed"]

    dummy = np.zeros(
        n,
        dtype=np.int8,
    )

    for fold, (
        train_idx,
        validation_idx,
    ) in enumerate(
        splitter.split(
            dummy,
            groups=groups,
        ),
        start=1,
    ):

        start_time = time.perf_counter()

        assert len(
            np.intersect1d(
                groups[train_idx],
                groups[validation_idx],
            )
        ) == 0

        print(
            f"\nCross-fitting fold {fold}/{folds}",
            flush=True,
        )

        fold_models = fit_backward(
            data,
            train_idx,
            seed=1000 + fold * 10,
            trees=trees,
        )

        for stage in range(1, BUDGET - 1):

            indices = validation_idx[
                data["stage"][validation_idx]
                == stage
            ]

            repeated = np.repeat(
                indices,
                len(COSTS),
            )

            costs = np.tile(
                COSTS,
                len(indices),
            )

            predictions = (
                predict_successor_values(
                    fold_models[stage + 1],
                    data["next_features"][repeated],
                    costs,
                )
            )

            future_values[indices] = (
                predictions.reshape(
                    len(indices),
                    len(COSTS),
                )
            )

        elapsed = (
            time.perf_counter()
            - start_time
        )

        print(
            f"Fold completed in {elapsed:.2f} s",
            flush=True,
        )

        del fold_models

    assert np.isfinite(
        future_values
    ).all()

    assert np.all(
        future_values >= 0
    )

    assert np.all(
        future_values[data["done"]] == 0
    )

    return future_values


def fit_final_models(
    data,
    future_values,
    trees,
):
    """Fit both nonmyopic and myopic controllers."""

    fitted_q = {}
    learned_myopic = {}

    diagnostics = []
    importance = []

    for stage in range(BUDGET - 1, 0, -1):

        indices = np.flatnonzero(
            data["stage"] == stage
        )

        X, rewards, repeated, costs = (
            expand_stage(
                data,
                indices,
            )
        )

        future = future_values[
            indices
        ].reshape(-1)

        targets = rewards + future

        q_model = make_regressor(
            42 + stage,
            trees=trees,
        )

        q_model.fit(
            X,
            targets,
        )

        fitted_q[stage] = q_model

        # The terminal continuation targets are identical.
        # Reuse the same model to ensure exact consistency.

        if stage == BUDGET - 1:

            myopic_model = q_model

        else:

            myopic_model = make_regressor(
                42 + stage,
                trees=trees,
            )

            myopic_model.fit(
                X,
                rewards,
            )

        learned_myopic[stage] = myopic_model

        for method, model, target in [
            (
                "joint_fitted_q",
                q_model,
                targets,
            ),
            (
                "joint_learned_myopic",
                myopic_model,
                rewards,
            ),
        ]:

            predictions = model.predict(X)

            diagnostics.append({
                "method": method,
                "stage": stage,
                "samples": len(X),
                "mean_reward": rewards.mean(),
                "mean_future_value": (
                    future.mean()
                    if method == "joint_fitted_q"
                    else 0.0
                ),
                "mean_target": target.mean(),
                "training_rmse": np.sqrt(
                    np.mean(
                        (predictions - target) ** 2
                    )
                ),
                "positive_q_fraction": np.mean(
                    predictions > 0
                ),
            })

            for name, value in zip(
                INPUT_NAMES,
                model.feature_importances_,
            ):

                importance.append({
                    "method": method,
                    "stage": stage,
                    "feature": name,
                    "importance": value,
                })

        print(
            f"Final stage {stage} models fitted",
            flush=True,
        )

    return (
        fitted_q,
        learned_myopic,
        pd.DataFrame(diagnostics),
        pd.DataFrame(importance),
    )


def validate_models(
    data,
    fitted_q,
    learned_myopic,
):

    assert set(fitted_q) == {1, 2, 3}

    assert set(learned_myopic) == {1, 2, 3}

    print("All decision-stage models present: PASS")

    indices = np.flatnonzero(
        data["stage"] == 3
    )[:100]

    X, rewards, repeated, costs = (
        expand_stage(
            data,
            indices,
        )
    )

    np.testing.assert_allclose(
        fitted_q[3].predict(X),
        learned_myopic[3].predict(X),
        rtol=1e-8,
        atol=1e-8,
    )

    print("Terminal myopic/FQI consistency: PASS")

    # Verify single-state inference and batched
    # successor maximization produce the same value.

    idx = np.flatnonzero(
        ~data["done"]
    )[0]

    stage = int(
        data["stage"][idx]
    ) + 1

    features = data["next_features"][idx]

    q_values = predict_action_values(
        fitted_q[stage],
        features,
        experiment_cost=5,
    )

    expected = max(
        0.0,
        q_values.max(),
    )

    actual = predict_successor_values(
        fitted_q[stage],
        features[None, :, :],
        np.array([5.0]),
    )[0]

    np.testing.assert_allclose(
        expected,
        actual,
        rtol=1e-8,
        atol=1e-8,
    )

    print("Successor action maximization: PASS")

    assert np.isfinite(q_values).all()

    print("Finite action-value predictions: PASS")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--name",
        required=True,
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--trees",
        type=int,
        default=64,
    )

    args = parser.parse_args()

    output = (
        PROJECT_ROOT
        / "results"
        / "joint"
        / "models"
        / args.name
    )

    if output.exists():
        raise FileExistsError(output)

    start_time = time.perf_counter()

    data = load_dataset(
        args.dataset
    )

    print(
        "Campaigns:",
        len(np.unique(data["seed"])),
    )

    print(
        "Transitions:",
        len(data["seed"]),
    )

    print(
        "Cost-expanded samples:",
        len(data["seed"]) * len(COSTS),
    )

    print("Input dimensions:", N_INPUTS)
    print("Allocation actions:", ALLOCATION_ACTIONS)
    print("Trees per model:", args.trees)
    print("Cross-fitting folds:", args.folds)

    future_values = (
        cross_fitted_future_values(
            data,
            folds=args.folds,
            trees=args.trees,
        )
    )

    print("\nCross-fitted future values: PASS")

    (
        fitted_q,
        learned_myopic,
        diagnostics,
        importance,
    ) = fit_final_models(
        data,
        future_values,
        trees=args.trees,
    )

    print("\nModel validation:")

    validate_models(
        data,
        fitted_q,
        learned_myopic,
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    bundle = {
        "fitted_q": fitted_q,
        "learned_myopic": learned_myopic,
        "feature_names": list(
            STATE_ACTION_FEATURES
        ),
        "input_names": INPUT_NAMES,
        "action_names": ALLOCATION_ACTIONS,
        "costs": COSTS.tolist(),
        "horizon": BUDGET,
    }

    joblib.dump(
        bundle,
        output / "joint_models.joblib",
        compress=3,
    )

    diagnostics.to_csv(
        output / "training_diagnostics.csv",
        index=False,
    )

    importance.to_csv(
        output / "feature_importance.csv",
        index=False,
    )

    configuration = {
        "dataset": str(args.dataset),
        "campaigns": int(
            len(np.unique(data["seed"]))
        ),
        "transitions": int(
            len(data["seed"])
        ),
        "seed_min": int(
            data["seed"].min()
        ),
        "seed_max": int(
            data["seed"].max()
        ),
        "folds": args.folds,
        "trees": args.trees,
        "min_samples_leaf": 40,
        "max_features": 1.0,
        "model_type": "ExtraTreesRegressor",
        "action_names": list(
            ALLOCATION_ACTIONS
        ),
        "input_names": INPUT_NAMES,
        "costs": COSTS.tolist(),
        "horizon": BUDGET,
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

    print("\nTraining diagnostics:")

    print(
        diagnostics.round(4).to_string(
            index=False
        )
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    print(f"\nElapsed time: {elapsed:.2f} s")

    print(
        "Model size:",
        round(
            (
                output
                / "joint_models.joblib"
            ).stat().st_size / 1e6,
            2,
        ),
        "MB",
    )

    print("Saved to:", output)


if __name__ == "__main__":
    main()
