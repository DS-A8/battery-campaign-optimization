from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from belief import BayesianBelief

from allocation import (
    random_allocation,
    greedy_allocation,
    clo_allocation,
)

from test_belief import (
    CAMPAIGN_ROOT,
    load_reference,
    load_observations,
)


def main():

    protocols, _, _, _ = load_reference(0)

    model = BayesianBelief(protocols)

    state = model.initial_state(budget=4)

    protocol_to_index = {
        tuple(protocol[:3]): index
        for index, protocol in enumerate(protocols)
    }

    rng = np.random.default_rng(12345)

    for stage in range(4):

        print(f"\nStage {stage}")

        reference_batch = np.loadtxt(
            CAMPAIGN_ROOT / "batch" / f"{stage}.csv",
            delimiter=",",
            ndmin=2,
        )

        reference_arms = np.array([
            protocol_to_index[tuple(row[:3])]
            for row in reference_batch
        ])

        selected = clo_allocation(
            model,
            state,
            batch_size=48,
            stage=stage,
        )

        ordered_matches = np.sum(
            selected == reference_arms
        )

        unordered_matches = len(
            set(selected) & set(reference_arms)
        )

        print(
            f"CLO ordered matches: "
            f"{ordered_matches}/48"
        )

        print(
            f"CLO unordered matches: "
            f"{unordered_matches}/48"
        )

        np.testing.assert_array_equal(
            selected,
            reference_arms,
        )

        batches = {
            "CLO": selected,
            "Random": random_allocation(
                state, 48, rng
            ),
            "Greedy": greedy_allocation(
                state, 48
            ),
        }

        for name, batch in batches.items():

            assert len(batch) == 48
            assert len(np.unique(batch)) == 48
            assert np.all(batch >= 0)
            assert np.all(batch < model.num_arms)

            print(f"{name} constraints: PASS")

        observations = load_observations(stage)

        observed_arms = [
            protocol_to_index[tuple(row[:3])]
            for row in observations
        ]

        state = model.update(
            state,
            observed_arms,
            observations[:, -1],
        )

    print("\nAll allocation checks passed.")


if __name__ == "__main__":
    main()