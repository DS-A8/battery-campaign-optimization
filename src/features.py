import numpy as np

from stopping import expected_improvement


def extract_features(
    model,
    state,
    arms,
    observation_history,
    rng,
    n_samples=512,
):

    arms = np.asarray(arms, dtype=int)

    mean = state.mean
    std = state.std

    ranked = np.argsort(-mean)

    best = ranked[0]

    best_mean = float(mean[best])

    best_std = float(std[best])

    top_two_gap = (
        best_mean - mean[ranked[1]]
    )

    top_ten_gap = (
        best_mean - mean[ranked[9]]
    )

    top_ten = ranked[:10]

    # ----------------------------------------
    # Characteristics of the belief state
    # ----------------------------------------

    features = {

        "posterior_mean": float(
            mean.mean()
        ),

        "posterior_mean_std": float(
            mean.std()
        ),

        "posterior_mean_range": float(
            mean.max() - mean.min()
        ),

        "best_mean": best_mean,

        "best_std": best_std,

        "top_two_gap": float(
            top_two_gap
        ),

        "top_ten_gap": float(
            top_ten_gap
        ),

        "mean_posterior_std": float(
            std.mean()
        ),

        "max_posterior_std": float(
            std.max()
        ),

        "top_ten_mean_std": float(
            std[top_ten].mean()
        ),

        "remaining_budget": int(
            state.remaining_budget
        ),
    }

    # ----------------------------------------
    # Characteristics of observed evidence
    # ----------------------------------------

    history = np.asarray(
        observation_history,
        dtype=float,
    ).reshape(-1)

    if history.size == 0:
        raise ValueError(
            "Observation history cannot be empty."
        )

    features.update({

        "observed_mean": float(
            history.mean()
        ),

        "observed_std": float(
            history.std()
        ),

        "observed_range": float(
            history.max() - history.min()
        ),
    })

    # ----------------------------------------
    # Characteristics of candidate action
    # ----------------------------------------

    features.update({

        "batch_mean": float(
            mean[arms].mean()
        ),

        "batch_mean_std": float(
            mean[arms].std()
        ),

        "batch_mean_uncertainty": float(
            std[arms].mean()
        ),

        "batch_max_uncertainty": float(
            std[arms].max()
        ),

        "batch_contains_best": int(
            np.any(arms == best)
        ),

        "batch_top_ten_fraction": float(
            np.isin(
                arms,
                top_ten,
            ).sum() / len(top_ten)
        ),
    })

    # ----------------------------------------
    # Model-based information value
    # ----------------------------------------

    improvement, standard_error = (
        expected_improvement(
            model,
            state,
            arms,
            rng,
            n_samples=n_samples,
        )
    )

    features.update({

        "expected_improvement": float(
            improvement
        ),

        "improvement_standard_error": float(
            standard_error
        ),
    })

    return features