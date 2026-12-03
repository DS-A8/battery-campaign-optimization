
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ROOT = PROJECT_ROOT / "results" / "joint" / "evaluations"

ORIGINAL = ROOT / "final_test_v1"
EMPIRICAL = ROOT / "empirical_final_test_v1"
OUTPUT = ROOT / "belief_interaction_v1"

N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 98765

METHODS = [
    "stopping_fitted_q",
    "joint_fitted_q",
    "stopping_learned_myopic",
    "joint_learned_myopic",
    "bayesian_myopic",
]


def paired_interval(values, rng):

    values = np.asarray(values, dtype=float)

    assert len(values) > 1
    assert np.isfinite(values).all()

    n = len(values)

    estimates = np.empty(N_BOOTSTRAP)

    chunk_size = 200

    for start in range(0, N_BOOTSTRAP, chunk_size):

        end = min(start + chunk_size, N_BOOTSTRAP)

        indices = rng.integers(
            0, n,
            size=(end - start, n),
        )

        estimates[start:end] = values[indices].mean(axis=1)

    lower, upper = np.quantile(
        estimates, [0.025, 0.975]
    )

    return {
        "campaigns": n,
        "mean_difference": values.mean(),
        "ci_lower": lower,
        "ci_upper": upper,
        "conclusion": (
            "positive"
            if lower > 0
            else "negative"
            if upper < 0
            else "inconclusive"
        ),
    }


def load_campaigns(directory):

    frame = pd.read_csv(
        directory / "campaigns.csv"
    )

    assert not frame.duplicated([
        "seed",
        "experiment_cost",
        "method",
        "parameter",
    ]).any()

    return frame


def extract_policies(frame):

    selected = frame[
        frame["method"].isin(METHODS)
    ].copy()

    return selected.pivot(
        index=[
            "seed",
            "experiment_cost",
            "base_mode",
            "randomized",
        ],
        columns="method",
        values="total_cost",
    ).sort_index()


def population_groups(frame):

    yield "overall", frame

    yield "all_original", frame[
        ~frame["randomized"]
    ]

    yield "all_randomized", frame[
        frame["randomized"]
    ]

    for (mode, randomized), group in frame.groupby(
        ["base_mode", "randomized"]
    ):

        suffix = (
            "randomized"
            if randomized
            else "original"
        )

        yield f"{mode}_{suffix}", group


def analyze_interaction(original, empirical, rng):

    original = extract_policies(original)
    empirical = extract_policies(empirical)

    pd.testing.assert_index_equal(
        original.index,
        empirical.index,
    )

    assert np.isfinite(original.to_numpy()).all()
    assert np.isfinite(empirical.to_numpy()).all()

    print("Matched belief evaluation campaigns: PASS")

    frame = pd.DataFrame({
        "original_allocation_value": (
            original["stopping_fitted_q"]
            - original["joint_fitted_q"]
        ),
        "empirical_allocation_value": (
            empirical["stopping_fitted_q"]
            - empirical["joint_fitted_q"]
        ),
    })

    frame["interaction"] = (
        frame["empirical_allocation_value"]
        - frame["original_allocation_value"]
    )

    frame = frame.reset_index()

    rows = []

    for cost, group in frame.groupby("experiment_cost"):

        for population, subset in population_groups(group):

            for metric in [
                "original_allocation_value",
                "empirical_allocation_value",
                "interaction",
            ]:

                rows.append({
                    "experiment_cost": cost,
                    "population": population,
                    "metric": metric,
                    **paired_interval(
                        subset[metric],
                        rng,
                    ),
                })

    return pd.DataFrame(rows)


def load_zero_experiments():

    zero = pd.read_csv(
        EMPIRICAL / "zero_experiments.csv"
    )

    print("Zero-experiment columns:", zero.columns.tolist())

    # Support common names for the prior-only regret.
    candidates = [
        "regret",
        "zero_regret",
        "prior_regret",
        "initial_regret",
        "zero_experiment_regret",
        "total_cost",
    ]

    regret_column = next(
        (name for name in candidates if name in zero.columns),
        None,
    )

    if regret_column is None:
        raise ValueError(
            "Could not identify zero-experiment regret column. "
            f"Available columns: {zero.columns.tolist()}"
        )

    zero = zero[
        ["seed", regret_column]
    ].rename(
        columns={regret_column: "zero_regret"}
    )

    # Prior-only regret must not depend on experiment cost.
    assert zero.groupby("seed")[
        "zero_regret"
    ].nunique().eq(1).all()

    zero = zero.drop_duplicates("seed")

    assert np.isfinite(zero["zero_regret"]).all()
    assert zero["zero_regret"].ge(0).all()

    return zero


def analyze_zero_experiments(empirical, rng):

    zero = load_zero_experiments()

    frame = empirical[
        empirical["method"].isin(METHODS)
    ].copy()

    assert set(frame["seed"]) == set(zero["seed"])

    frame = frame.merge(
        zero,
        on="seed",
        how="left",
        validate="many_to_one",
    )

    assert frame["zero_regret"].notna().all()

    # Positive means experimentation is economically worthwhile.
    frame["experiment_value"] = (
        frame["zero_regret"]
        - frame["total_cost"]
    )

    rows = []

    for (cost, method), group in frame.groupby([
        "experiment_cost",
        "method",
    ]):

        for population, subset in population_groups(group):

            rows.append({
                "experiment_cost": cost,
                "method": method,
                "population": population,
                "mean_zero_regret": subset["zero_regret"].mean(),
                "mean_policy_cost": subset["total_cost"].mean(),
                "mean_policy_regret": subset["regret"].mean(),
                "mean_rounds": subset["rounds"].mean(),
                **paired_interval(
                    subset["experiment_value"],
                    rng,
                ),
            })

    print("Zero-experiment campaign alignment: PASS")

    return pd.DataFrame(rows)


def main():

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    original = load_campaigns(ORIGINAL)
    empirical = load_campaigns(EMPIRICAL)

    interaction = analyze_interaction(
        original,
        empirical,
        rng,
    )

    zero_comparison = analyze_zero_experiments(
        empirical,
        rng,
    )

    OUTPUT.mkdir(parents=True, exist_ok=False)

    interaction.to_csv(
        OUTPUT / "interaction_confidence_intervals.csv",
        index=False,
    )

    zero_comparison.to_csv(
        OUTPUT / "zero_experiment_comparison.csv",
        index=False,
    )

    overall_interaction = interaction[
        interaction["population"] == "overall"
    ]

    overall_zero = zero_comparison[
        zero_comparison["population"] == "overall"
    ]

    overall_interaction.to_csv(
        OUTPUT / "overall_interaction.csv",
        index=False,
    )

    overall_zero.to_csv(
        OUTPUT / "overall_zero_comparison.csv",
        index=False,
    )

    print("\nBelief-allocation interaction:")

    print(
        overall_interaction[
            overall_interaction["metric"] == "interaction"
        ].round(3).to_string(index=False)
    )

    print("\nZero-experiment comparison:")

    print(
        overall_zero.pivot(
            index="experiment_cost",
            columns="method",
            values="mean_difference",
        ).round(3).to_string()
    )

    print("\nStopping FQI versus zero experiments:")

    print(
        overall_zero[
            overall_zero["method"] == "stopping_fitted_q"
        ].round(3).to_string(index=False)
    )

    print("\nInteraction records:", len(interaction))
    print("Zero comparison records:", len(zero_comparison))
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()
