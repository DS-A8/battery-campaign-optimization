import argparse
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from belief import BayesianBelief
from empirical_belief import EmpiricalBayesianBelief
from training_environment import TrainingLandscapeGenerator
from stopping import expected_improvement

from generate_joint_training_data import (
    POLICY_FILE,
    BUDGET,
    BATCH_SIZE,
    STATE_ACTION_FEATURES,
    candidate_actions,
    calculate_regret,
    make_rng,
)

from joint_allocation import (
    ALLOCATION_ACTIONS,
    select_allocation,
)

from train_joint_fitted_q import (
    COSTS,
    build_inputs,
)

from train_fitted_q import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

THRESHOLDS = [80, 90, 100, 110, 120, 130]
EMPIRICAL_THRESHOLDS = [25, 30, 35, 40, 45, 50]

CLO_IDX = ALLOCATION_ACTIONS.index("clo")
GREEDY_IDX = ALLOCATION_ACTIONS.index("greedy")
N_ACTIONS = len(ALLOCATION_ACTIONS)


def load_models(joint_path, fqi_path, myopic_path):

    joint = joblib.load(joint_path)
    fqi = joblib.load(fqi_path)
    myopic = joblib.load(myopic_path)

    assert tuple(
        joint["action_names"]
    ) == ALLOCATION_ACTIONS

    assert list(
        joint["feature_names"]
    ) == list(STATE_ACTION_FEATURES)

    for bundle in [fqi, myopic]:

        assert list(
            bundle["feature_columns"]
        ) == list(FEATURE_COLUMNS)

    for models in [
        joint["fitted_q"],
        joint["learned_myopic"],
        fqi["models"],
        myopic["models"],
    ]:

        assert set(models) == {1, 2, 3}

        for model in models.values():

            # Efficient inference for very small batches.
            model.n_jobs = 1

    return {
        "joint_fitted_q": joint["fitted_q"],
        "joint_learned_myopic": joint["learned_myopic"],
        "stopping_fitted_q": fqi["models"],
        "stopping_learned_myopic": myopic["models"],
    }


class CampaignCache:
    """
    One simulated campaign with cached information states.

    The allocation history identifies a state because
    candidate generation and observations are reproducible.
    """

    def __init__(
        self,
        model,
        generator,
        models,
        seed,
        n_samples=512,
        baseline_samples=4096,
    ):

        self.model = model
        self.models = models
        self.seed = seed
        self.n_samples = n_samples
        self.baseline_samples = baseline_samples

        rng = make_rng(seed, 0, 300)

        self.lifetimes, self.metadata = (
            generator.sample_landscape(rng)
        )

        self.observations = (
            generator.generate_observation_table(
                self.lifetimes,
                rng,
                budget=BUDGET,
            )
        )

        state = model.initial_state(
            budget=BUDGET,
        )

        # Match the mandatory initial batch in training.
        arms = np.arange(BATCH_SIZE, dtype=int)
        self.prior_regret = calculate_regret(state, self.lifetimes)
        self.prior_arm = state.recommended_arm

        observed = self.observations[
            0, arms
        ].copy()

        state = model.update(
            state,
            arms,
            observed,
        )

        self.nodes = {
            (): self.make_node(
                state,
                [observed],
            )
        }

    def make_node(self, state, history):

        return {
            "state": state,
            "history": history,
            "regret": calculate_regret(
                state,
                self.lifetimes,
            ),
            "batches": None,
            "features": None,
            "bayesian_kg": None,
            "predictions": {},
        }

    def get_node(self, path):

        if path not in self.nodes:

            parent_path = path[:-1]
            action_idx = path[-1]

            parent = self.get_node(
                parent_path
            )

            stage = 1 + len(parent_path)

            self.ensure_candidates(
                parent_path
            )

            arms = parent["batches"][
                action_idx
            ]

            observed = self.observations[
                stage, arms
            ].copy()

            next_state = self.model.update(
                parent["state"],
                arms,
                observed,
            )

            self.nodes[path] = (
                self.make_node(
                    next_state,
                    parent["history"] + [observed],
                )
            )

        return self.nodes[path]

    def ensure_candidates(self, path):

        node = self.get_node(path)

        stage = 1 + len(path)

        assert stage < BUDGET

        if node["features"] is None:

            batches, features = (
                candidate_actions(
                    self.model,
                    node["state"],
                    node["history"],
                    self.seed,
                    stage,
                    self.n_samples,
                )
            )

            node["batches"] = batches
            node["features"] = features

        return node

    def bayesian_value(self, path):

        node = self.ensure_candidates(path)

        stage = 1 + len(path)

        if node["bayesian_kg"] is None:

            arms = node["batches"][CLO_IDX]

            kg, se = expected_improvement(
                self.model,
                node["state"],
                arms,
                make_rng(
                    self.seed,
                    stage,
                    500,
                ),
                n_samples=self.baseline_samples,
            )

            node["bayesian_kg"] = float(kg)

        return node["bayesian_kg"]

    def predict_all_costs(self, path, method):
        """
        Batch predictions across every experimental cost.
        """

        node = self.ensure_candidates(path)

        stage = 1 + len(path)

        if method in node["predictions"]:

            return node["predictions"][method]

        model = self.models[method][stage]

        if method.startswith("joint_"):

            features = np.tile(
                node["features"],
                (len(COSTS), 1),
            )

            actions = np.tile(
                np.arange(N_ACTIONS),
                len(COSTS),
            )

            costs = np.repeat(
                COSTS,
                N_ACTIONS,
            )

            X = build_inputs(
                features,
                actions,
                costs,
            )

            predictions = model.predict(
                X
            ).reshape(
                len(COSTS),
                N_ACTIONS,
            )

        else:

            # Milestone 3 models evaluate only CLO.
            features = node["features"][CLO_IDX]

            rows = []

            for cost in COSTS:

                values = dict(zip(
                    STATE_ACTION_FEATURES,
                    features,
                ))

                values["experiment_cost"] = cost

                rows.append([
                    values[name]
                    for name in FEATURE_COLUMNS
                ])

            X = pd.DataFrame(
                rows,
                columns=FEATURE_COLUMNS,
            )

            predictions = model.predict(
                X
            ).reshape(
                len(COSTS),
                1,
            )

        assert np.isfinite(
            predictions
        ).all()

        node["predictions"][method] = (
            predictions
        )

        return predictions

    def choose_action(
        self,
        path,
        method,
        parameter,
        cost_idx,
    ):

        stage = 1 + len(path)

        if stage == BUDGET:

            return None

        cost = float(COSTS[cost_idx])

        node = self.get_node(path)

        if method == "fixed_clo":

            return (
                CLO_IDX
                if stage < parameter
                else None
            )

        if method == "fixed_greedy":

            return (
                GREEDY_IDX
                if stage < parameter
                else None
            )

        if method == "uncertainty":

            uncertainty = (
                node["state"].std.mean()
            )

            return (
                CLO_IDX
                if uncertainty > parameter
                else None
            )

        if method == "bayesian_myopic":

            return (
                CLO_IDX
                if self.bayesian_value(path) > cost
                else None
            )

        if method == "joint_fqi_clo_only":

            predictions = (
                self.predict_all_costs(
                    path,
                    "joint_fitted_q",
                )
            )

            value = predictions[
                cost_idx, CLO_IDX
            ]

            return (
                CLO_IDX
                if value > 0
                else None
            )

        if method in self.models:

            predictions = (
                self.predict_all_costs(
                    path,
                    method,
                )
            )

            values = predictions[cost_idx]

            if method.startswith("stopping_"):

                return (
                    CLO_IDX
                    if values[0] > 0
                    else None
                )

            best = int(np.argmax(values))

            return (
                best
                if values[best] > 0
                else None
            )

        raise ValueError(
            f"Unknown method: {method}"
        )

    def run_policy(
        self,
        method,
        parameter,
        cost_idx,
    ):

        path = ()

        for _ in range(BUDGET - 1):

            action = self.choose_action(
                path,
                method,
                parameter,
                cost_idx,
            )

            if action is None:
                break

            path = path + (action,)

            self.get_node(path)

        node = self.get_node(path)

        state = node["state"]

        rounds = 1 + len(path)

        cost = float(COSTS[cost_idx])

        regret = node["regret"]

        counts = Counter(
            ALLOCATION_ACTIONS[a]
            for a in path
        )

        record = {
            "seed": self.seed,
            "base_mode": self.metadata["base_mode"],
            "randomized": self.metadata["randomized"],
            "method": method,
            "parameter": parameter,
            "experiment_cost": cost,
            "rounds": rounds,
            "tests": rounds * BATCH_SIZE,
            "regret": regret,
            "total_cost": regret + cost * rounds,
            "recommended_arm": state.recommended_arm,
            "recommended_lifetime": float(
                self.lifetimes[
                    state.recommended_arm
                ]
            ),
            "optimal_lifetime": float(
                self.lifetimes.max()
            ),
            "action_history": ",".join(
                ALLOCATION_ACTIONS[a]
                for a in path
            ),
        }

        for action in ALLOCATION_ACTIONS:

            record[f"n_{action}"] = counts[
                action
            ]

        return record


def policy_configurations(thresholds=THRESHOLDS):

    configurations = []

    for horizon in range(1, BUDGET + 1):

        configurations.append(
            ("fixed_clo", horizon)
        )

        configurations.append(
            ("fixed_greedy", horizon)
        )

    for threshold in thresholds:

        configurations.append(
            ("uncertainty", threshold)
        )

    for method in [
        "bayesian_myopic",
        "stopping_learned_myopic",
        "stopping_fitted_q",
        "joint_learned_myopic",
        "joint_fitted_q",
        "joint_fqi_clo_only",
    ]:

        configurations.append(
            (method, 0)
        )

    return configurations


def validate_terminal_predictions(cache):
    """
    Check that myopic and nonmyopic models agree
    at the last decision stage for the same state.
    """

    path = (CLO_IDX, CLO_IDX)

    q = cache.predict_all_costs(
        path,
        "joint_fitted_q",
    )

    myopic = cache.predict_all_costs(
        path,
        "joint_learned_myopic",
    )

    np.testing.assert_allclose(
        q,
        myopic,
        rtol=1e-8,
        atol=1e-8,
    )

    q = cache.predict_all_costs(
        path,
        "stopping_fitted_q",
    )

    myopic = cache.predict_all_costs(
        path,
        "stopping_learned_myopic",
    )

    np.testing.assert_allclose(
        q,
        myopic,
        rtol=1e-8,
        atol=1e-8,
    )


def validate_results(frame, n_campaigns):

    assert frame["rounds"].between(
        1, BUDGET
    ).all()

    assert np.all(
        frame["tests"]
        == frame["rounds"] * BATCH_SIZE
    )

    assert np.all(
        frame["regret"] >= 0
    )

    np.testing.assert_allclose(
        frame["total_cost"],
        frame["regret"]
        + frame["experiment_cost"]
        * frame["rounds"],
    )

    print("Budget and objective consistency: PASS")

    count_columns = [
        f"n_{action}"
        for action in ALLOCATION_ACTIONS
    ]

    assert np.all(
        frame[count_columns].sum(axis=1)
        == frame["rounds"] - 1
    )

    print("Allocation accounting: PASS")

    keys = [
        "seed",
        "experiment_cost",
        "method",
        "parameter",
    ]

    assert not frame.duplicated(
        keys
    ).any()

    counts = frame.groupby(
        keys[1:]
    ).size()

    assert np.all(
        counts == n_campaigns
    )

    print("Complete paired evaluation: PASS")

    stopped = frame[
        frame["rounds"] == 1
    ]

    initial_consistency = (
        stopped.groupby("seed")[
            "recommended_arm"
        ].nunique()
    )

    assert np.all(
        initial_consistency == 1
    )

    print("Common initial information: PASS")

    fixed = frame[
        frame["method"].isin([
            "fixed_clo",
            "fixed_greedy",
        ])
    ]

    assert np.all(
        fixed["rounds"]
        == fixed["parameter"]
    )

    print("Fixed-horizon consistency: PASS")


def summarize(frame, group_columns):

    return (
        frame.groupby(group_columns)
        .agg(
            campaigns=("seed", "size"),
            mean_rounds=("rounds", "mean"),
            mean_tests=("tests", "mean"),
            mean_regret=("regret", "mean"),
            mean_total_cost=("total_cost", "mean"),
            std_total_cost=("total_cost", "std"),
            stop_after_first=(
                "rounds",
                lambda x: np.mean(x == 1),
            ),
            use_full_budget=(
                "rounds",
                lambda x: np.mean(x == BUDGET),
            ),
        )
        .reset_index()
    )


def select_baselines(summary, frozen_path):

    methods = [
        "fixed_clo",
        "fixed_greedy",
        "uncertainty",
    ]

    candidates = summary[
        summary["method"].isin(methods)
    ].copy()

    if frozen_path is None:

        selected = (
            candidates.sort_values([
                "mean_total_cost",
                "parameter",
            ])
            .groupby([
                "experiment_cost",
                "method",
            ])
            .head(1)
        )

    else:

        frozen = pd.read_csv(
            frozen_path
        )

        keys = [
            "experiment_cost",
            "method",
            "parameter",
        ]

        selected = candidates.merge(
            frozen[keys],
            on=keys,
            how="inner",
            validate="one_to_one",
        )

        assert len(selected) == (
            len(methods) * len(COSTS)
        )

    return selected.reset_index(
        drop=True
    )


def allocation_summary(frame):

    rows = []

    for (method, cost), group in (
        frame.groupby([
            "method",
            "experiment_cost",
        ])
    ):

        total = int(
            (group["rounds"] - 1).sum()
        )

        for action in ALLOCATION_ACTIONS:

            count = int(
                group[f"n_{action}"].sum()
            )

            rows.append({
                "method": method,
                "experiment_cost": cost,
                "action": action,
                "count": count,
                "continuation_actions": total,
                "fraction": (
                    count / total
                    if total > 0
                    else np.nan
                ),
            })

    return pd.DataFrame(rows)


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
        default=600000,
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--baseline-samples",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--joint-model",
        type=Path,
        default=Path(
            "results/joint/models/joint_v1/"
            "joint_models.joblib"
        ),
    )

    parser.add_argument(
        "--fqi-model",
        type=Path,
        default=Path(
            "results/learning/models/fqi_v1/"
            "fitted_q.joblib"
        ),
    )

    parser.add_argument(
        "--myopic-model",
        type=Path,
        default=Path(
            "results/learning/models/"
            "learned_myopic_v1/"
            "learned_myopic.joblib"
        ),
    )

    parser.add_argument(
        "--frozen-baselines",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--name",
        required=True,
    )

    parser.add_argument("--empirical-prior", type=Path, default=None)

    args = parser.parse_args()

    if args.campaigns <= 0:

        raise ValueError(
            "Campaign count must be positive"
        )

    output = (
        PROJECT_ROOT
        / "results"
        / "joint"
        / "evaluations"
        / args.name
    )

    if output.exists():

        raise FileExistsError(output)

    protocols = pd.read_csv(
        POLICY_FILE,
        header=None,
    ).to_numpy(dtype=float)

    reference_model = BayesianBelief(protocols)
    generator = TrainingLandscapeGenerator(reference_model)

    if args.empirical_prior is None:
        model = reference_model
        belief_name = "original"
        thresholds = THRESHOLDS
    else:
        model = EmpiricalBayesianBelief(protocols, args.empirical_prior)
        belief_name = "empirical"
        thresholds = EMPIRICAL_THRESHOLDS

    np.testing.assert_array_equal(
        select_allocation("clo", reference_model,
                          reference_model.initial_state(budget=BUDGET),
                          BATCH_SIZE, stage=0),
        np.arange(BATCH_SIZE, dtype=int),
    )
    print("Historical initial batch consistency: PASS")
    print("Controller belief:", belief_name)

    models = load_models(
        args.joint_model,
        args.fqi_model,
        args.myopic_model,
    )

    configurations = policy_configurations(thresholds)

    records = []
    prior_records = []

    start_time = time.perf_counter()

    progress_interval = max(
        1,
        args.campaigns // 10,
    )

    print("Campaigns:", args.campaigns)
    print("Policy configurations:", len(configurations))
    print("Experimental costs:", COSTS)

    for i in range(args.campaigns):

        seed = args.seed_start + i

        cache = CampaignCache(
            model,
            generator,
            models,
            seed,
            n_samples=args.samples,
            baseline_samples=args.baseline_samples,
        )

        prior_records.append({
            "seed": seed,
            "base_mode": cache.metadata["base_mode"],
            "randomized": cache.metadata["randomized"],
            "recommended_arm": cache.prior_arm,
            "rounds": 0,
            "tests": 0,
            "regret": cache.prior_regret,
            "total_cost": cache.prior_regret,
        })

        if i == 0:

            validate_terminal_predictions(
                cache
            )

            print(
                "Terminal prediction consistency: PASS"
            )

        for cost_idx in range(len(COSTS)):

            for method, parameter in configurations:

                records.append(
                    cache.run_policy(
                        method,
                        parameter,
                        cost_idx,
                    )
                )

        if (i + 1) % progress_interval == 0:

            elapsed = (
                time.perf_counter()
                - start_time
            )

            print(
                f"{i + 1}/{args.campaigns} "
                f"campaigns | "
                f"{elapsed:.2f} s",
                flush=True,
            )

    frame = pd.DataFrame(records)

    validate_results(
        frame,
        args.campaigns,
    )

    group_columns = [
        "experiment_cost",
        "method",
        "parameter",
    ]

    summary = summarize(
        frame,
        group_columns,
    )

    landscape_summary = summarize(
        frame,
        group_columns
        + ["base_mode", "randomized"],
    )

    selected = select_baselines(
        summary,
        args.frozen_baselines,
    )

    learned = summary[
        ~summary["method"].isin([
            "fixed_clo",
            "fixed_greedy",
            "uncertainty",
        ])
    ]

    comparison = pd.concat(
        [selected, learned],
        ignore_index=True,
    ).sort_values([
        "experiment_cost",
        "mean_total_cost",
    ])

    selected_keys = comparison[
        group_columns
    ]

    selected_frame = frame.merge(
        selected_keys,
        on=group_columns,
        how="inner",
        validate="many_to_one",
    )

    actions = allocation_summary(
        selected_frame
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    files = {
        "campaigns.csv": frame,
        "zero_experiments.csv": pd.DataFrame(prior_records),
        "summary.csv": summary,
        "landscape_summary.csv": landscape_summary,
        "selected_baselines.csv": selected,
        "comparison.csv": comparison,
        "allocation_summary.csv": actions,
    }

    for filename, data in files.items():

        data.to_csv(
            output / filename,
            index=False,
        )

    configuration = {
        key: (
            str(value)
            if isinstance(value, Path)
            else value
        )
        for key, value in vars(args).items()
    }

    configuration["costs"] = COSTS.tolist()
    configuration["belief"] = belief_name
    configuration["uncertainty_thresholds"] = thresholds
    configuration["initial_batch"] = "first_48_protocols"

    configuration["baseline_selection"] = (
        "development"
        if args.frozen_baselines is None
        else "frozen"
    )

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

    print("\nEconomic cost comparison:")

    print(
        comparison.pivot(
            index="experiment_cost",
            columns="method",
            values="mean_total_cost",
        ).round(3).to_string()
    )

    print("\nMean experimental rounds:")

    print(
        comparison.pivot(
            index="experiment_cost",
            columns="method",
            values="mean_rounds",
        ).round(3).to_string()
    )

    print("\nMean recommendation regret:")

    print(
        comparison.pivot(
            index="experiment_cost",
            columns="method",
            values="mean_regret",
        ).round(3).to_string()
    )

    print("\nJoint FQI allocation frequencies:")

    print(
        actions[
            actions["method"]
            == "joint_fitted_q"
        ].pivot(
            index="experiment_cost",
            columns="action",
            values="fraction",
        ).round(3).to_string()
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    print("\nPolicy evaluations:", len(frame))

    print(f"Elapsed time: {elapsed:.2f} s")

    print(
        f"Time per campaign: "
        f"{elapsed / args.campaigns:.4f} s"
    )

    print("Saved to:", output)


if __name__ == "__main__":
    main()
