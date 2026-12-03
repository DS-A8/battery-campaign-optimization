from pathlib import Path
import sys
import pickle

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from belief import BayesianBelief


CAMPAIGN_ROOT = (
    PROJECT_ROOT
    / "results"
    / "clo_historical"
    / "seed_0_B8_N48"
)


def load_reference(stage):

    path = (
        CAMPAIGN_ROOT
        / "bounds"
        / f"{stage}_bounds.pkl"
    )

    with open(path, "rb") as file:
        protocols, upper, lower, mean = pickle.load(file)

    return (
        np.asarray(protocols),
        np.asarray(upper),
        np.asarray(lower),
        np.asarray(mean),
    )


def load_observations(round_idx):

    path = (
        CAMPAIGN_ROOT
        / "pred"
        / f"{round_idx}.csv"
    )

    return np.loadtxt(
        path,
        delimiter=",",
        ndmin=2,
    )


def verify_state(model, state, stage, beta):

    protocols, ref_upper, ref_lower, ref_mean = (
        load_reference(stage)
    )

    np.testing.assert_array_equal(
        model.protocols[:, :3],
        protocols[:, :3],
    )

    upper, lower = model.confidence_bounds(
        state, beta
    )

    mean_error = np.max(
        np.abs(state.mean - ref_mean)
    )

    upper_error = np.max(
        np.abs(upper - ref_upper)
    )

    lower_error = np.max(
        np.abs(lower - ref_lower)
    )

    reference_std = (
        ref_upper - ref_lower
    ) / (2 * beta)

    std_error = np.max(
        np.abs(state.std - reference_std)
    )

    symmetry_error = np.max(
        np.abs(
            state.covariance - state.covariance.T
        )
    )

    min_eigenvalue = np.min(
        np.linalg.eigvalsh(state.covariance)
    )

    print(f"\nStage {stage}")
    print(f"Beta: {beta}")
    print(f"Mean error:  {mean_error:.8f}")
    print(f"Std error:   {std_error:.8f}")
    print(f"Upper error: {upper_error:.8f}")
    print(f"Lower error: {lower_error:.8f}")
    print(f"Symmetry error: {symmetry_error:.8e}")
    print(f"Min eigenvalue: {min_eigenvalue:.8e}")

    assert mean_error <= 1e-3
    assert upper_error <= 1e-3
    assert lower_error <= 1e-3
    assert std_error <= 1e-3
    assert symmetry_error <= 1e-8
    assert min_eigenvalue >= -1e-6

    print("PASS")

def verify_predictive_model(model):

    print("\nAdditional belief model checks")

    state = model.initial_state(budget=4)

    arms = np.array([0, 1, 2, 3])

    rng = np.random.default_rng(12345)

    expected_mean, expected_covariance = (
        model.predictive_distribution(state, arms)
    )

    samples = model.sample_observations(
        state,
        arms,
        rng,
        n_samples=50000,
    )

    empirical_mean = samples.mean(axis=0)

    empirical_covariance = np.cov(
        samples,
        rowvar=False,
    )

    mean_error = np.max(
        np.abs(empirical_mean - expected_mean)
    )

    covariance_error = (
        np.linalg.norm(
            empirical_covariance - expected_covariance
        )
        / np.linalg.norm(expected_covariance)
    )

    print(f"Predictive mean error: {mean_error:.4f}")
    print(
        f"Relative covariance error: "
        f"{covariance_error:.4%}"
    )

    assert mean_error < 5.0
    assert covariance_error < 0.03

    print("Predictive sampling: PASS")

    # Missing observations.
    state_missing = model.update(
        state,
        [0, 1],
        [1200.0, np.nan],
    )

    state_valid = model.update(
        state,
        [0],
        [1200.0],
    )

    np.testing.assert_allclose(
        state_missing.mean,
        state_valid.mean,
    )

    np.testing.assert_allclose(
        state_missing.covariance,
        state_valid.covariance,
    )

    assert state_missing.remaining_budget == 3

    print("Missing observations: PASS")

    # Entire batch missing.
    state_empty = model.update(
        state,
        [0, 1],
        [np.nan, np.nan],
    )

    np.testing.assert_array_equal(
        state_empty.mean,
        state.mean,
    )

    np.testing.assert_array_equal(
        state_empty.covariance,
        state.covariance,
    )

    assert state_empty.remaining_budget == 3

    print("Empty observations: PASS")

    # Covariance should not depend on observed values.
    state_high = model.update(
        state,
        arms,
        [1400.0] * len(arms),
    )

    state_low = model.update(
        state,
        arms,
        [600.0] * len(arms),
    )

    np.testing.assert_allclose(
        state_high.covariance,
        state_low.covariance,
    )

    assert not np.allclose(
        state_high.mean,
        state_low.mean,
    )

    print("Outcome-independent covariance: PASS")

    # Observing one protocol should update others.
    correlations = state.covariance[:, 0].copy()
    correlations[0] = -np.inf

    related_arm = int(np.argmax(correlations))

    assert (
        state_valid.mean[related_arm]
        > state.mean[related_arm]
    )

    assert (
        state_valid.variance[related_arm]
        < state.variance[related_arm]
    )

    print("Correlated information transfer: PASS")

    # Hypothetical updates must not mutate the real state.
    reference = model.initial_state(budget=4)

    np.testing.assert_array_equal(
        state.mean,
        reference.mean,
    )

    np.testing.assert_array_equal(
        state.covariance,
        reference.covariance,
    )

    assert state.remaining_budget == 4

    print("State preservation: PASS")

    print("\nAll additional belief checks passed.")

def main():

    protocols, _, _, _ = load_reference(0)

    model = BayesianBelief(protocols)

    state = model.initial_state(budget=4)

    protocol_to_index = {
        tuple(protocol[:3]): index
        for index, protocol in enumerate(protocols)
    }

    beta = 5.0

    # Verify the initial belief.
    verify_state(model, state, 0, beta)

    # Verify every posterior update.
    for round_idx in range(4):

        observations = load_observations(round_idx)

        arms = [
            protocol_to_index[tuple(row[:3])]
            for row in observations
        ]

        lifetimes = observations[:, -1]

        state = model.update(
            state,
            arms,
            lifetimes,
        )

        beta = np.round(beta * 0.5, 4)

        verify_state(
            model,
            state,
            round_idx + 1,
            beta,
        )

        assert state.remaining_budget == (
            4 - round_idx - 1
        )

    print("\nAll historical belief checks passed.")
    verify_predictive_model(model)


if __name__ == "__main__":
    main()