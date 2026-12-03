from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from belief import BayesianBelief
from allocation import clo_allocation

from stopping import (
    expected_improvement,
    myopic_stop,
    fixed_horizon_stop,
)

from test_belief import (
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

    costs = [0, 5, 10, 15, 20, 30, 50]

    for stage in range(4):

        arms = clo_allocation(
            model,
            state,
            batch_size=48,
            stage=stage,
        )

        improvement, se = expected_improvement(
            model,
            state,
            arms,
            np.random.default_rng(12345),
            n_samples=16384,
        )

        print(f"\nCompleted rounds: {stage}")

        print(
            f"Expected improvement: "
            f"{improvement:.4f}"
        )

        print(f"Monte Carlo SE: {se:.4f}")

        # Expected value of information is
        # nonnegative under the Gaussian model,
        # allowing for Monte Carlo error.
        assert improvement >= -4 * se - 1e-8

        for cost in costs:

            stop, diagnostics = myopic_stop(
                model,
                state,
                arms,
                cost,
                np.random.default_rng(12345),
                n_samples=16384,
            )

            decision = "STOP" if stop else "CONTINUE"

            print(
                f"Cost {cost:2d} | "
                f"{decision:8s} | "
                f"Net value: "
                f"{diagnostics['net_value']:.4f}"
            )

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

    assert state.remaining_budget == 0

    assert fixed_horizon_stop(state, stage=4)

    stop, _ = myopic_stop(
        model,
        state,
        [],
        0,
        np.random.default_rng(12345),
    )

    assert stop

    print("\nTerminal stopping check: PASS")

    print("\nAll stopping checks passed.")


if __name__ == "__main__":
    main()