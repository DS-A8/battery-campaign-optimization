from dataclasses import dataclass

import numpy as np
from sklearn.kernel_approximation import Nystroem


@dataclass
class BeliefState:

    mean: np.ndarray
    covariance: np.ndarray
    remaining_budget: int

    @property
    def variance(self):
        return np.maximum(
            np.diag(self.covariance), 0.0
        )

    @property
    def std(self):
        return np.sqrt(self.variance)

    @property
    def recommended_arm(self):
        return int(np.argmax(self.mean))


class BayesianBelief:

    def __init__(
        self,
        protocols,
        gamma=1.0,
        prior_mean=947.0,
        prior_std=164.0,
        noise_std=164.0,
    ):
        self.protocols = np.asarray(
            protocols, dtype=float
        )

        self.num_arms = len(self.protocols)
        self.prior_mean = prior_mean
        self.prior_std = prior_std
        self.noise_std = noise_std

        feature_map = Nystroem(
            gamma=gamma,
            n_components=self.num_arms,
            random_state=1,
        )

        self.features = feature_map.fit_transform(
            self.protocols[:, :3]
        )

    def initial_state(self, budget=4):

        mean = np.full(
            self.num_arms,
            self.prior_mean,
            dtype=float,
        )

        covariance = (
            self.prior_std**2
            * self.features
            @ self.features.T
        )

        return BeliefState(
            mean=mean,
            covariance=covariance,
            remaining_budget=budget,
        )

    def predictive_distribution(self, state, arms):

        arms = np.asarray(arms, dtype=int)

        mean = state.mean[arms]

        covariance = (
            state.covariance[np.ix_(arms, arms)]
            + self.noise_std**2 * np.eye(len(arms))
        )

        return mean, covariance

    def update(self, state, arms, observations):

        if state.remaining_budget <= 0:
            raise ValueError("Experimental budget exhausted.")

        arms = np.asarray(arms, dtype=int)
        observations = np.asarray(
            observations, dtype=float
        ).reshape(-1)

        if len(arms) != len(observations):
            raise ValueError(
                "Arms and observations must have equal length."
            )

        # Ignore missing or invalid observations.
        valid = np.isfinite(observations)
        arms = arms[valid]
        observations = observations[valid]

        if len(arms) == 0:
            return BeliefState(
                mean=state.mean.copy(),
                covariance=state.covariance.copy(),
                remaining_budget=state.remaining_budget - 1,
            )

        predictive_mean, predictive_covariance = (
            self.predictive_distribution(state, arms)
        )

        cross_covariance = state.covariance[:, arms]

        gain = np.linalg.solve(
            predictive_covariance,
            cross_covariance.T,
        ).T

        innovation = observations - predictive_mean

        posterior_mean = (
            state.mean + gain @ innovation
        )

        posterior_covariance = (
            state.covariance
            - gain @ cross_covariance.T
        )

        # Correct numerical asymmetry.
        posterior_covariance = (
            posterior_covariance
            + posterior_covariance.T
        ) / 2

        return BeliefState(
            mean=posterior_mean,
            covariance=posterior_covariance,
            remaining_budget=state.remaining_budget - 1,
        )

    def sample_observations(
        self, state, arms, rng, n_samples=1
    ):

        mean, covariance = (
            self.predictive_distribution(state, arms)
        )

        return rng.multivariate_normal(
            mean,
            covariance,
            size=n_samples,
        )

    def confidence_bounds(self, state, beta):

        # Match rounding in the original CLO implementation.
        centered_mean = state.mean - self.prior_mean

        upper = np.round(
            centered_mean + beta * state.std, 4
        ) + self.prior_mean

        lower = np.round(
            centered_mean - beta * state.std, 4
        ) + self.prior_mean

        return upper, lower