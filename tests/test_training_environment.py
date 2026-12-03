from pathlib import Path
from collections import Counter
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)

from belief import BayesianBelief
from benchmark_runner import POLICY_FILE
from training_environment import TrainingLandscapeGenerator


def describe(name, values):

    print(
        f"{name:22s} | "
        f"min={values.min():8.2f} | "
        f"max={values.max():8.2f} | "
        f"mean={values.mean():8.2f} | "
        f"std={values.std():8.2f} | "
        f"best_arm={np.argmax(values):3d}"
    )


def main():

    protocols = np.loadtxt(
        POLICY_FILE,
        delimiter=",",
        ndmin=2,
    )

    assert protocols.shape[0] == 224

    model = BayesianBelief(protocols)

    generator = TrainingLandscapeGenerator(model)
    print("Actual landscape keys:", list(generator.base_landscapes))
    print("Configured modes:", generator.base_modes)
    assert set(generator.base_landscapes) == {
    "hi", "med", "lo"
    }

    # --------------------------------------------------
    # 1. Inspect original landscapes
    # --------------------------------------------------

    print("\nBase landscapes:\n")

    for mode, values in generator.base_landscapes.items():

        assert values.shape == (224,)
        assert np.all(np.isfinite(values))
        assert np.all(values > 0)

        describe(mode, values)

    # --------------------------------------------------
    # 2. Inspect individual sampled landscapes
    # --------------------------------------------------

    print("\nSampled landscapes:\n")

    optima = set()
    randomized_optima = set()

    for seed in range(30):

        rng = np.random.default_rng(seed)

        lifetimes, metadata = (
            generator.sample_landscape(rng)
        )

        assert lifetimes.shape == (224,)
        assert np.all(np.isfinite(lifetimes))
        assert np.all(lifetimes > 0)

        best_arm = int(np.argmax(lifetimes))
        optima.add(best_arm)

        mode = metadata["base_mode"]

        if metadata["randomized"]:

            randomized_optima.add(best_arm)

            label = f"{seed} {mode} randomized"

            assert np.all(lifetimes >= 100.0)

        else:

            label = f"{seed} {mode} original"

            np.testing.assert_array_equal(
                lifetimes,
                generator.base_landscapes[mode],
            )

        describe(label, lifetimes)

        # Verify observation table shape.
        observations = (
            generator.generate_observation_table(
                lifetimes,
                rng,
            )
        )

        assert observations.shape == (4, 224)
        assert np.all(np.isfinite(observations))

        # Verify deterministic reproduction.
        repeated, repeated_metadata = (
            generator.sample_landscape(
                np.random.default_rng(seed)
            )
        )

        np.testing.assert_array_equal(
            lifetimes,
            repeated,
        )

        assert metadata == repeated_metadata

    print(
        "\nDistinct optimal protocols:",
        len(optima),
    )

    print(
        "Distinct randomized optimal protocols:",
        len(randomized_optima),
    )

    assert len(optima) > 1
    assert len(randomized_optima) > 1

    # --------------------------------------------------
    # 3. Verify the training distribution
    # --------------------------------------------------

    print("\nTraining distribution diagnostics:\n")

    rng = np.random.default_rng(12345)

    counts = Counter()
    family_counts = Counter()

    n_samples = 1000

    for _ in range(n_samples):

        lifetimes, metadata = (
            generator.sample_landscape(rng)
        )

        mode = metadata["base_mode"]

        landscape_type = (
            "randomized"
            if metadata["randomized"]
            else "original"
        )

        counts[(mode, landscape_type)] += 1
        family_counts[mode] += 1

    for mode in generator.base_modes:

        for landscape_type in ("original", "randomized"):

            count = counts[(mode, landscape_type)]

            print(
                f"{mode:4s} "
                f"{landscape_type:12s}: "
                f"{count:4d} "
                f"({100 * count / n_samples:5.1f}%)"
            )

            assert count > 0

    original_count = sum(
        count
        for (mode, kind), count in counts.items()
        if kind == "original"
    )

    original_fraction = original_count / n_samples

    print(
        f"\nOriginal landscape fraction: "
        f"{original_fraction:.3f}"
    )

    assert abs(
        original_fraction
        - generator.original_probability
    ) < 0.06

    expected_family_fraction = (
        1.0 / len(generator.base_modes)
    )

    for mode in generator.base_modes:

        observed_fraction = (
            family_counts[mode] / n_samples
        )

        assert abs(
            observed_fraction
            - expected_family_fraction
        ) < 0.06

    # --------------------------------------------------
    # 4. Verify the observation noise
    # --------------------------------------------------

    print("\nObservation noise diagnostics:\n")

    rng = np.random.default_rng(54321)

    lifetimes = generator.base_landscapes["hi"]

    observations = (
        generator.generate_observation_table(
            lifetimes,
            rng,
            budget=1000,
        )
    )

    residuals = observations - lifetimes[None, :]

    observed_mean = residuals.mean()
    observed_std = residuals.std()

    print(
        f"Expected noise mean: 0.000"
    )

    print(
        f"Observed noise mean: {observed_mean:.3f}"
    )

    print(
        f"Expected noise std: {model.noise_std:.3f}"
    )

    print(
        f"Observed noise std: {observed_std:.3f}"
    )

    assert abs(observed_mean) < 2.0

    assert abs(
        observed_std - model.noise_std
    ) < 2.0

    # --------------------------------------------------
    # 5. Verify the zero-noise limiting case
    # --------------------------------------------------

    noiseless_observations = (
        generator.generate_observation_table(
            lifetimes,
            np.random.default_rng(1),
            budget=4,
            noise_std=0.0,
        )
    )

    np.testing.assert_array_equal(
        noiseless_observations,
        np.tile(lifetimes, (4, 1)),
    )

    print("\nZero-noise limiting case: PASS")

    print(
        "\nAll training environment checks passed."
    )


if __name__ == "__main__":
    main()