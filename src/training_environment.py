import numpy as np

from environment import CampaignEnvironment


class TrainingLandscapeGenerator:

    def __init__(
        self,
        model,
        base_modes=("hi", "med", "lo"),
        original_probability=0.30,
    ):

        self.model = model
        self.base_modes = tuple(base_modes)
        self.original_probability = original_probability

        if not 0.0 <= original_probability <= 1.0:
            raise ValueError(
                "Original probability must be between 0 and 1."
            )

        self.base_landscapes = {}

        # Cache the original physical simulator landscapes.
        for mode in self.base_modes:

            environment = CampaignEnvironment(
                model.protocols,
                mode=mode,
            )

            self.base_landscapes[mode] = (
                environment.true_lifetimes.copy()
            )

        # Construct a normalized spatial covariance matrix.
        # Nearby charging protocols receive correlated perturbations.
        covariance = (
            model.initial_state().covariance
            / model.prior_std**2
        )

        self.perturbation_factor = np.linalg.cholesky(
            covariance
            + 1e-8 * np.eye(model.num_arms)
        )

    def sample_landscape(self, rng):

        # Select one of the three original landscape families.
        mode = str(rng.choice(self.base_modes))

        base = self.base_landscapes[mode]

        # Occasionally retain the exact original landscape.
        if rng.random() < self.original_probability:

            metadata = {
                "base_mode": mode,
                "randomized": False,
                "center": float(base.mean()),
                "scale": 1.0,
                "perturbation_std": 0.0,
            }

            return base.copy(), metadata

        # Randomize average lifetime around the original mean.
        center = (
            base.mean()
            + rng.uniform(-100.0, 100.0)
        )

        # Randomize the spread between charging protocols.
        scale = rng.uniform(0.6, 1.4)

        # Randomize the local landscape structure.
        perturbation_std = rng.uniform(10.0, 60.0)

        smooth_perturbation = (
            perturbation_std
            * self.perturbation_factor
            @ rng.standard_normal(self.model.num_arms)
        )

        lifetimes = (
            center
            + scale * (base - base.mean())
            + smooth_perturbation
        )

        # Prevent physically meaningless negative lifetimes.
        lifetimes = np.maximum(lifetimes, 100.0)

        metadata = {
            "base_mode": mode,
            "randomized": True,
            "center": center,
            "scale": scale,
            "perturbation_std": perturbation_std,
        }

        return lifetimes, metadata

    def generate_observation_table(
        self,
        lifetimes,
        rng,
        budget=4,
        noise_std=None,
    ):

        lifetimes = np.asarray(lifetimes, dtype=float)

        if lifetimes.shape != (self.model.num_arms,):
            raise ValueError("Invalid lifetime landscape shape.")

        if noise_std is None:
            noise_std = self.model.noise_std

        if noise_std < 0:
            raise ValueError("Noise standard deviation must be nonnegative.")

        noise = rng.normal(
            loc=0.0,
            scale=noise_std,
            size=(budget, self.model.num_arms),
        )

        return lifetimes[None, :] + noise