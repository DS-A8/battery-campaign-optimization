
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)

from belief import BayesianBelief

from allocation import (
    clo_allocation,
    greedy_allocation,
    random_allocation,
)

from joint_allocation import (
    ALLOCATION_ACTIONS,
    select_allocation,
    uncertainty_allocation,
    ucb_allocation,
)


POLICY_FILE = (
    PROJECT_ROOT.parent
    / "references"
    / "battery-fast-charging-optimization"
    / "reproduction"
    / "policies_all.csv"
)

BATCH_SIZE = 48
BUDGET = 4


def main():

    protocols = pd.read_csv(
        POLICY_FILE,
        header=None,
    ).to_numpy(dtype=float)

    assert protocols.shape == (224, 4)

    model = BayesianBelief(protocols)

    initial_state = model.initial_state(
        budget=BUDGET,
    )

    # Construct an informative posterior using synthetic
    # observations. These are test fixtures, not training data.

    initial_arms = clo_allocation(
        model,
        initial_state,
        BATCH_SIZE,
        stage=0,
    )

    rng = np.random.default_rng(12345)

    observations = rng.normal(
        loc=947,
        scale=200,
        size=BATCH_SIZE,
    )

    state = model.update(
        initial_state,
        initial_arms,
        observations,
    )

    original_mean = state.mean.copy()
    original_covariance = state.covariance.copy()

    batches = {}

    print("\n1. Batch feasibility")

    for action in ALLOCATION_ACTIONS:

        arms = select_allocation(
            action,
            model,
            state,
            BATCH_SIZE,
            stage=1,
            rng=np.random.default_rng(42),
        )

        assert len(arms) == BATCH_SIZE
        assert len(np.unique(arms)) == BATCH_SIZE
        assert np.all(arms >= 0)
        assert np.all(arms < len(protocols))

        batches[action] = arms

        print(f"{action:12s}: PASS")

    print("\n2. Existing allocation consistency")

    np.testing.assert_array_equal(
        batches["clo"],
        clo_allocation(
            model,
            state,
            BATCH_SIZE,
            stage=1,
        ),
    )

    np.testing.assert_array_equal(
        batches["greedy"],
        greedy_allocation(
            state,
            BATCH_SIZE,
        ),
    )

    np.testing.assert_array_equal(
        batches["random"],
        random_allocation(
            state,
            BATCH_SIZE,
            np.random.default_rng(42),
        ),
    )

    print("CLO, greedy and random: PASS")

    print("\n3. Exploration and exploitation checks")

    selected = uncertainty_allocation(
        state,
        BATCH_SIZE,
    )

    expected = np.argsort(
        -state.std,
        kind="stable",
    )[:BATCH_SIZE]

    np.testing.assert_array_equal(
        selected,
        expected,
    )

    print("Maximum uncertainty selection: PASS")

    np.testing.assert_array_equal(
        ucb_allocation(
            state,
            BATCH_SIZE,
            beta=0,
        ),
        greedy_allocation(
            state,
            BATCH_SIZE,
        ),
    )

    print("UCB beta=0 reduces to greedy: PASS")

    print("\n4. State preservation")

    np.testing.assert_array_equal(
        state.mean,
        original_mean,
    )

    np.testing.assert_array_equal(
        state.covariance,
        original_covariance,
    )

    assert state.remaining_budget == BUDGET - 1

    print("Allocation does not modify belief: PASS")

    print("\n5. Batch overlap")

    overlap = pd.DataFrame(
        index=ALLOCATION_ACTIONS,
        columns=ALLOCATION_ACTIONS,
        dtype=int,
    )

    for action_a in ALLOCATION_ACTIONS:
        for action_b in ALLOCATION_ACTIONS:

            overlap.loc[action_a, action_b] = len(
                np.intersect1d(
                    batches[action_a],
                    batches[action_b],
                )
            )

    print(overlap.astype(int).to_string())

    unique_batches = {
        tuple(sorted(arms))
        for arms in batches.values()
    }

    print(
        "\nDistinct batches:",
        len(unique_batches),
        "/",
        len(ALLOCATION_ACTIONS),
    )

    assert len(unique_batches) >= 2

    print("\n6. Terminal budget constraint")

    terminal_state = model.initial_state(
        budget=0,
    )

    for action in ALLOCATION_ACTIONS:

        try:
            select_allocation(
                action,
                model,
                terminal_state,
                BATCH_SIZE,
                stage=BUDGET,
                rng=np.random.default_rng(42),
            )

        except ValueError:
            pass

        else:
            raise AssertionError(
                f"{action} allowed a terminal allocation"
            )

    print("All terminal allocations rejected: PASS")

    print("\nAll joint allocation tests passed.")


if __name__ == "__main__":
    main()
