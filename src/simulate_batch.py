from pathlib import Path
import sys
import argparse

import numpy as np


# Locate the original reference implementation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

REFERENCE_ROOT = (
    PROJECT_ROOT.parent
    / "references"
    / "battery-fast-charging-optimization"
)

sys.path.insert(0, str(REFERENCE_ROOT))

from sim_with_seed import sim


def simulate_batch(batch, campaign_seed, round_idx):
    observations = []

    for i, protocol in enumerate(batch):
        c1, c2, c3 = map(float, protocol[:3])

        c4 = 0.2 / (
            1 / 6
            - 0.2 / c1
            - 0.2 / c2
            - 0.2 / c3
        )

        # Distinct, reproducible seed for each test.
        cell_seed = (
            campaign_seed * 100000
            + round_idx * 1000
            + i
        )

        lifetime = sim(
            c1, c2, c3,
            mode="hi",
            variance=True,
            seed=cell_seed
        )

        observations.append(
            [c1, c2, c3, c4, lifetime]
        )

    return np.asarray(observations)

def simulate_batch_historical(batch, campaign_seed, round_idx):
    observations = []

    simulation_seed = campaign_seed + 10 * round_idx
    rng = np.random.RandomState(simulation_seed)

    for protocol in batch:
        c1, c2, c3 = map(float, protocol[:3])

        c4 = 0.2 / (
            1/6 - (0.2/c1 + 0.2/c2 + 0.2/c3)
        )

        lifetime = sim(
            c1, c2, c3,
            mode="hi",
            variance=True,
            seed=simulation_seed
        )

        observations.append([c1, c2, c3, c4, lifetime])

    observations = np.asarray(observations)

    # Reproduce historical missing observations.
    for _ in range(2):
        if rng.random_sample() > 0.5:
            observations = observations[:-1]

    return observations

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_dir = REFERENCE_ROOT / "reproduction"

    batch = np.loadtxt(
        data_dir / "batch" / f"{args.round}.csv",
        delimiter=",",
        ndmin=2
    )

    observations = simulate_batch(
        batch,
        args.seed,
        args.round
    )

    output = data_dir / "pred" / f"{args.round}.csv"

    np.savetxt(
        output,
        observations,
        delimiter=",",
        fmt=["%.3f", "%.3f", "%.3f", "%.6f", "%.0f"]
    )

    print("Tests simulated:", len(observations))
    print("Mean lifetime:", observations[:, 4].mean())
    print("Minimum lifetime:", observations[:, 4].min())
    print("Maximum lifetime:", observations[:, 4].max())
    print("Saved to:", output)