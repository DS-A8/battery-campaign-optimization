
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist

from belief import BayesianBelief
from training_environment import TrainingLandscapeGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[1]

POLICY_FILE = (
    PROJECT_ROOT.parent
    / "references"
    / "battery-fast-charging-optimization"
    / "reproduction"
    / "policies_all.csv"
)

N_LANDSCAPES = 5000
SEED_START = 820000


def main():

    start_time = time.perf_counter()

    output = (
        PROJECT_ROOT
        / "results"
        / "belief_calibration"
        / "v1"
    )

    if output.exists():
        raise FileExistsError(output)

    protocols = pd.read_csv(
        POLICY_FILE,
        header=None,
    ).to_numpy()

    reference_model = BayesianBelief(
        protocols,
        gamma=1,
        prior_mean=947,
        prior_std=164,
        noise_std=164,
    )

    generator = TrainingLandscapeGenerator(
        reference_model
    )

    landscapes = []
    metadata_records = []

    for seed in range(
        SEED_START,
        SEED_START + N_LANDSCAPES,
    ):

        rng = np.random.default_rng(
            np.random.SeedSequence(
                [seed, 100]
            )
        )

        truth, metadata = (
            generator.sample_landscape(rng)
        )

        landscapes.append(truth)

        metadata_records.append({
            "seed": seed,
            "base_mode": metadata["base_mode"],
            "randomized": metadata["randomized"],
            "landscape_mean": truth.mean(),
            "landscape_std": truth.std(),
        })

    landscapes = np.asarray(
        landscapes,
        dtype=float,
    )

    n_protocols = len(protocols)

    assert landscapes.shape == (
        N_LANDSCAPES,
        n_protocols,
    )

    assert np.isfinite(landscapes).all()

    # Model A: constant mean and stationary covariance.

    stationary_mean = float(
        landscapes.mean()
    )

    # Center around the stationary mean rather
    # than the protocol-specific empirical mean.

    centered = (
        landscapes - stationary_mean
    )

    stationary_target = (
        centered.T @ centered
        / N_LANDSCAPES
    )

    stationary_std = float(
        np.sqrt(
            np.diag(stationary_target).mean()
        )
    )

    distances_squared = cdist(
        protocols[:, :3],
        protocols[:, :3],
        metric="sqeuclidean",
    )

    gamma_grid = np.geomspace(
        0.001,
        10,
        100,
    )

    gamma_grid = np.unique(
        np.append(gamma_grid, 1.0)
    )

    calibration_records = []

    target_norm = np.linalg.norm(
        stationary_target,
        ord="fro",
    )

    for gamma in gamma_grid:

        kernel = np.exp(
            -gamma * distances_squared
        )

        covariance = (
            stationary_std**2 * kernel
        )

        relative_error = (
            np.linalg.norm(
                stationary_target - covariance,
                ord="fro",
            )
            / target_norm
        )

        calibration_records.append({
            "gamma": gamma,
            "relative_covariance_error": (
                relative_error
            ),
        })

    calibration = pd.DataFrame(
        calibration_records
    )

    best = calibration.loc[
        calibration[
            "relative_covariance_error"
        ].idxmin()
    ]

    stationary_gamma = float(
        best["gamma"]
    )

    # Model B: empirical Gaussian prior.

    empirical_mean = landscapes.mean(
        axis=0
    )

    empirical_covariance = np.cov(
        landscapes,
        rowvar=False,
        ddof=1,
    )

    # Small numerical regularization.
    # This is not observation noise.

    empirical_covariance += (
        1e-6 * np.eye(n_protocols)
    )

    eigenvalues = np.linalg.eigvalsh(
        empirical_covariance
    )

    assert eigenvalues.min() > 0

    empirical_std = np.sqrt(
        np.diag(empirical_covariance)
    )

    assert np.isfinite(
        empirical_mean
    ).all()

    assert np.isfinite(
        empirical_covariance
    ).all()

    # Compare prior prediction errors on the
    # calibration data. These are training
    # diagnostics, not independent validation.

    original_rmse = np.sqrt(
        np.mean(
            (landscapes - 947)**2,
            axis=1,
        )
    ).mean()

    stationary_rmse = np.sqrt(
        np.mean(
            (
                landscapes - stationary_mean
            )**2,
            axis=1,
        )
    ).mean()

    empirical_rmse = np.sqrt(
        np.mean(
            (
                landscapes - empirical_mean
            )**2,
            axis=1,
        )
    ).mean()

    configuration = {
        "training_landscapes": N_LANDSCAPES,
        "seed_start": SEED_START,
        "prior_mean": stationary_mean,
        "prior_std": stationary_std,
        "gamma": stationary_gamma,
        "noise_std": 164.0,
        "relative_covariance_error": float(
            best["relative_covariance_error"]
        ),
    }

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    with open(
        output / "stationary_prior.json",
        "w",
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4,
        )

    np.savez_compressed(
        output / "empirical_prior.npz",
        mean=empirical_mean,
        covariance=empirical_covariance,
        protocols=protocols,
        noise_std=164.0,
    )

    calibration.to_csv(
        output / "gamma_calibration.csv",
        index=False,
    )

    metadata = pd.DataFrame(
        metadata_records
    )

    metadata.groupby(
        ["base_mode", "randomized"]
    ).agg(
        landscapes=("seed", "count"),
        mean_lifetime=(
            "landscape_mean",
            "mean",
        ),
        mean_landscape_std=(
            "landscape_std",
            "mean",
        ),
    ).reset_index().to_csv(
        output / "landscape_summary.csv",
        index=False,
    )

    print("Training landscapes:", N_LANDSCAPES)

    print("\nStationary prior:")

    for key, value in configuration.items():
        print(f"{key}: {value}")

    print("\nEmpirical prior:")

    print(
        "Prior mean range:",
        empirical_mean.min(),
        empirical_mean.max(),
    )

    print(
        "Prior std range:",
        empirical_std.min(),
        empirical_std.max(),
    )

    print(
        "Minimum covariance eigenvalue:",
        eigenvalues.min(),
    )

    print(
        "Maximum covariance eigenvalue:",
        eigenvalues.max(),
    )

    print("\nTraining prior RMSE:")

    print(
        f"Original: {original_rmse:.3f}"
    )

    print(
        f"Stationary: {stationary_rmse:.3f}"
    )

    print(
        f"Empirical: {empirical_rmse:.3f}"
    )

    print("\nLandscape generation: PASS")
    print("Prior covariance validation: PASS")

    elapsed = (
        time.perf_counter() - start_time
    )

    print(f"Elapsed time: {elapsed:.2f} s")
    print("Saved to:", output)


if __name__ == "__main__":
    main()
