import numpy as np


def fixed_horizon_stop(state, stage, horizon=4):

    return (
        state.remaining_budget <= 0
        or stage >= horizon
    )


def uncertainty_stop(state, threshold):

    if state.remaining_budget <= 0:
        return True

    return state.std.mean() <= threshold


def expected_improvement(
    model,
    state,
    arms,
    rng,
    n_samples=4096,
):

    if n_samples < 2:
        raise ValueError("At least two samples required.")

    _, predictive_covariance = (
        model.predictive_distribution(state, arms)
    )

    cross_covariance = state.covariance[:, arms]

    L = np.linalg.cholesky(
        predictive_covariance
    )

    gain = np.linalg.solve(
        predictive_covariance,
        cross_covariance.T,
    ).T

    transformation = gain @ L

    z = rng.standard_normal(
        (n_samples, len(arms))
    )

    # Simulate hypothetical posterior means.
    posterior_means = (
        state.mean[None, :]
        + z @ transformation.T
    )

    improvements = (
        posterior_means.max(axis=1)
        - state.mean.max()
    )

    estimate = float(improvements.mean())

    standard_error = float(
        improvements.std(ddof=1)
        / np.sqrt(n_samples)
    )

    return estimate, standard_error


def myopic_stop(
    model,
    state,
    arms,
    experiment_cost,
    rng,
    n_samples=4096,
):

    if state.remaining_budget <= 0:

        return True, {
            "expected_improvement": 0.0,
            "standard_error": 0.0,
            "net_value": 0.0,
        }

    improvement, standard_error = (
        expected_improvement(
            model,
            state,
            arms,
            rng,
            n_samples,
        )
    )

    net_value = improvement - experiment_cost

    stop = net_value <= 0

    return stop, {
        "expected_improvement": improvement,
        "standard_error": standard_error,
        "net_value": net_value,
    }