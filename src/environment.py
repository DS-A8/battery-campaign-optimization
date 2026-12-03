from pathlib import Path

import numpy as np

from simulate_batch import sim


class CampaignEnvironment:

    def __init__(
        self,
        protocols,
        mode="hi",
        noise_std=164.0,
    ):
        mode_aliases = {
            "hi": "hi",
            "high": "hi",
            "med": "med",
            "medium": "med",
            "lo": "lo",
            "low": "lo",
        }

        if mode not in mode_aliases:
            raise ValueError(
                f"Unsupported landscape mode: {mode!r}. "
                "Expected hi, med, or lo."
            )

        mode = mode_aliases[mode]
        self.protocols = np.asarray(
            protocols,
            dtype=float,
        )

        self.mode = mode
        self.noise_std = noise_std

        self.true_lifetimes = np.asarray([
            sim(
                *map(float, protocol[:3]),
                mode=mode,
                variance=False,
                seed=0,
            )
            for protocol in self.protocols
        ], dtype=float)

        self.optimal_arm = int(
            np.argmax(self.true_lifetimes)
        )

        self.optimal_lifetime = float(
            self.true_lifetimes[self.optimal_arm]
        )

    def generate_observation_table(
        self,
        seed,
        budget=4,
    ):

        rng = np.random.default_rng(seed)

        noise = rng.normal(
            loc=0.0,
            scale=self.noise_std,
            size=(budget, len(self.protocols)),
        )

        return self.true_lifetimes[None, :] + noise

    def observe(
        self,
        observation_table,
        stage,
        arms,
    ):

        arms = np.asarray(arms, dtype=int)

        return observation_table[
            stage, arms
        ].copy()

    def evaluate(self, recommended_arm):

        lifetime = float(
            self.true_lifetimes[recommended_arm]
        )

        regret = self.optimal_lifetime - lifetime

        return {
            "recommended_lifetime": lifetime,
            "optimal_lifetime": self.optimal_lifetime,
            "regret": regret,
            "relative_regret": (
                regret / self.optimal_lifetime
            ),
        }