import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)

from empirical_belief import (
    EmpiricalBayesianBelief,
)


POLICY_FILE = (
    PROJECT_ROOT.parent
    / "references"
    / "battery-fast-charging-optimization"
    / "reproduction"
    / "policies_all.csv"
)

PRIOR_FILE = (
    PROJECT_ROOT
    / "results"
    / "belief_calibration"
    / "v1"
    / "empirical_prior.npz"
)


def main():

    protocols = pd.read_csv(
        POLICY_FILE,
        header=None,
    ).to_numpy()

    model = EmpiricalBayesianBelief(
        protocols,
        PRIOR_FILE,
    )

    state = model.initial_state(
        budget=4
    )

    with np.load(PRIOR_FILE) as data:

        np.testing.assert_allclose(
            state.mean,
            data["mean"],
        )

        np.testing.assert_allclose(
            state.covariance,
            data["covariance"],
        )

    print("Empirical initialization: PASS")

    arms = np.arange(48)

    predictive_mean, predictive_cov = (
        model.predictive_distribution(
            state,
            arms,
        )
    )

    np.testing.assert_allclose(
        predictive_mean,
        state.mean[arms],
    )

    np.testing.assert_allclose(
        predictive_cov,
        state.covariance[
            np.ix_(arms, arms)
        ]
        + 164**2 * np.eye(len(arms)),
    )

    print("Predictive distribution: PASS")

    # An observation equal to its prediction
    # should not change the posterior mean.

    posterior = model.update(
        state,
        arms,
        predictive_mean,
    )

    np.testing.assert_allclose(
        posterior.mean,
        state.mean,
        atol=1e-8,
    )

    print("Zero innovation: PASS")

    assert np.all(
        posterior.variance
        <= state.variance + 1e-8
    )

    assert np.any(
        posterior.variance
        < state.variance - 1e-8
    )

    print("Uncertainty reduction: PASS")

    np.testing.assert_allclose(
        posterior.covariance,
        posterior.covariance.T,
        atol=1e-8,
    )

    assert np.linalg.eigvalsh(
        posterior.covariance
    ).min() >= -1e-8

    print("Posterior covariance: PASS")

    # Verify the update against the direct
    # Gaussian conditioning equations.

    observations = (
        predictive_mean + 100
    )

    cross_cov = (
        state.covariance[:, arms]
    )

    gain = np.linalg.solve(
        predictive_cov,
        cross_cov.T,
    ).T

    expected_mean = (
        state.mean
        + gain @ (
            observations - predictive_mean
        )
    )

    expected_cov = (
        state.covariance
        - gain @ cross_cov.T
    )

    updated = model.update(
        state,
        arms,
        observations,
    )

    np.testing.assert_allclose(
        updated.mean,
        expected_mean,
        atol=1e-8,
    )

    np.testing.assert_allclose(
        updated.covariance,
        expected_cov,
        atol=1e-8,
    )

    print("Gaussian conditioning: PASS")

    assert updated.remaining_budget == 3

    fresh = model.initial_state(
        budget=4
    )

    np.testing.assert_allclose(
        fresh.mean,
        state.mean,
    )

    np.testing.assert_allclose(
        fresh.covariance,
        state.covariance,
    )

    print("Budget and prior preservation: PASS")

    print("\nAll empirical belief tests passed.")


if __name__ == "__main__":
    main()