import numpy as np


def random_allocation(state, batch_size, rng):

    return rng.choice(
        len(state.mean),
        size=batch_size,
        replace=False,
    )


def greedy_allocation(state, batch_size):

    ranked_arms = np.argsort(
        -state.mean,
        kind="stable",
    )

    return ranked_arms[:batch_size]


def confidence_multiplier(
    stage,
    initial_beta=5.0,
    epsilon=0.5,
):

    beta = initial_beta

    for _ in range(stage):
        beta = np.round(beta * epsilon, 4)

    return beta


def clo_allocation(
    model,
    state,
    batch_size,
    stage,
    initial_beta=5.0,
    epsilon=0.5,
):

    num_arms = model.num_arms

    if not 1 <= batch_size < num_arms:
        raise ValueError("Invalid batch size.")

    beta = confidence_multiplier(
        stage,
        initial_beta,
        epsilon,
    )

    upper, lower = model.confidence_bounds(
        state,
        beta,
    )

    # Work with centered bounds, as in the original code.
    upper = np.round(upper - model.prior_mean, 4)
    lower = np.round(lower - model.prior_mean, 4)

    diameters = upper - lower

    # Compute each arm's potential optimality gap.
    gaps = np.empty(num_arms)

    for k in range(num_arms):

        best_competitor = np.max(
            np.delete(upper, k)
        )

        gaps[k] = best_competitor - lower[k]

    candidates = np.ones(
        num_arms,
        dtype=bool,
    )

    selected = []

    for _ in range(batch_size):

        # Most promising recommendation.
        J = int(np.argmin(
            np.where(candidates, gaps, np.inf)
        ))

        # Strongest competing candidate.
        competitors = candidates.copy()
        competitors[J] = False

        j = int(np.argmax(
            np.where(competitors, upper, -np.inf)
        ))

        # Experiment on the more uncertain of the two.
        if diameters[J] >= diameters[j]:
            chosen = J
        else:
            chosen = j

        selected.append(chosen)
        candidates[chosen] = False

    return np.asarray(selected, dtype=int)