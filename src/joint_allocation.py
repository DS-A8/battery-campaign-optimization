
import numpy as np

from allocation import (
    clo_allocation,
    greedy_allocation,
    random_allocation,
)


ALLOCATION_ACTIONS = (
    "clo",
    "greedy",
    "uncertainty",
    "random",
    "ucb",
)

UCB_BETA = 2.0


def uncertainty_allocation(state, batch_size):
    """Select protocols with the largest posterior uncertainty."""

    return np.argsort(
        -state.std,
        kind="stable",
    )[:batch_size].astype(int)


def ucb_allocation(state, batch_size, beta=UCB_BETA):
    """Select protocols using an upper confidence bound."""

    if beta < 0:
        raise ValueError("beta must be nonnegative")

    scores = state.mean + beta * state.std

    return np.argsort(
        -scores,
        kind="stable",
    )[:batch_size].astype(int)


def validate_batch(arms, num_arms, batch_size):
    """Verify experimental batch feasibility."""

    arms = np.asarray(arms)

    if arms.shape != (batch_size,):
        raise ValueError("Incorrect batch size")

    if not np.issubdtype(arms.dtype, np.integer):
        raise ValueError("Arm indices must be integers")

    if len(np.unique(arms)) != batch_size:
        raise ValueError("Duplicate protocols in batch")

    if np.any(arms < 0) or np.any(arms >= num_arms):
        raise ValueError("Invalid protocol index")

    return arms.astype(int)


def select_allocation(
    action,
    model,
    state,
    batch_size,
    stage,
    rng=None,
):
    """Convert a strategy-level action into a feasible batch."""

    num_arms = len(state.mean)

    if not 1 <= batch_size <= num_arms:
        raise ValueError("Invalid batch size")

    if state.remaining_budget <= 0:
        raise ValueError("No experimental budget remaining")

    if action == "clo":
        arms = clo_allocation(
            model,
            state,
            batch_size,
            stage,
        )

    elif action == "greedy":
        arms = greedy_allocation(
            state,
            batch_size,
        )

    elif action == "uncertainty":
        arms = uncertainty_allocation(
            state,
            batch_size,
        )

    elif action == "random":
        if rng is None:
            raise ValueError("Random allocation requires an RNG")

        arms = random_allocation(
            state,
            batch_size,
            rng,
        )

    elif action == "ucb":
        arms = ucb_allocation(
            state,
            batch_size,
        )

    else:
        raise ValueError(f"Unknown allocation action: {action}")

    return validate_batch(
        arms,
        num_arms,
        batch_size,
    )
