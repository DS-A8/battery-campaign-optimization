from pathlib import Path

import numpy as np

from belief import BayesianBelief, BeliefState


class EmpiricalBayesianBelief(BayesianBelief):

    def __init__(
        self,
        protocols,
        prior_path,
    ):

        with np.load(
            Path(prior_path),
            allow_pickle=False,
        ) as data:

            mean = data["mean"].copy()

            covariance = (
                data["covariance"].copy()
            )

            stored_protocols = (
                data["protocols"].copy()
            )

            noise_std = float(
                data["noise_std"]
            )

        np.testing.assert_allclose(
            protocols,
            stored_protocols,
        )

        n = len(protocols)

        assert mean.shape == (n,)

        assert covariance.shape == (n, n)

        assert np.isfinite(mean).all()

        assert np.isfinite(
            covariance
        ).all()

        np.testing.assert_allclose(
            covariance,
            covariance.T,
            atol=1e-8,
        )

        # Verify positive definiteness.

        np.linalg.cholesky(covariance)

        super().__init__(
            protocols,
            gamma=1,
            prior_mean=float(mean.mean()),
            prior_std=float(
                np.sqrt(
                    np.diag(covariance).mean()
                )
            ),
            noise_std=noise_std,
        )

        self.empirical_mean = mean

        self.empirical_covariance = (
            covariance
        )

    def initial_state(self, budget=4):

        return BeliefState(
            mean=self.empirical_mean.copy(),
            covariance=(
                self.empirical_covariance.copy()
            ),
            remaining_budget=budget,
        )