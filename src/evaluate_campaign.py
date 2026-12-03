import argparse
import re

import numpy as np

from simulate_batch import (
    sim,
    PROJECT_ROOT,
    REFERENCE_ROOT,
)


def true_lifetime(protocol):
    c1, c2, c3 = map(float, protocol[:3])

    return sim(
        c1, c2, c3,
        mode="hi",
        variance=False,
        seed=0
    )


def evaluate_campaign(seed=0, budget=4, batch_size=48):

    data_dir = (
        PROJECT_ROOT / "results" / "clo"
        / f"seed_{seed}_B{budget}_N{batch_size}"
    )

    protocols = np.loadtxt(
        data_dir / "policies_all.csv",
        delimiter=",",
        ndmin=2
    )

    # Validate the candidate space.
    assert protocols.shape == (224, 4)
    assert len(np.unique(protocols[:, :3], axis=0)) == 224
    assert np.isfinite(protocols).all()
    assert (protocols > 0).all()

    charging_times = (
        np.sum(0.2 / protocols, axis=1) * 3600
    )

    print("PROTOCOL VALIDATION")
    print("Candidate protocols:", len(protocols))
    print("C4 range:",
          protocols[:, 3].min(),
          protocols[:, 3].max())
    print("Maximum charging time error (s):",
          np.max(np.abs(charging_times - 600)))

    # Exhaustive, noise-free evaluation.
    lifetimes = np.array([
        true_lifetime(p) for p in protocols
    ])

    best_idx = np.argmax(lifetimes)
    optimum = lifetimes[best_idx]

    print("\nSIMULATOR OPTIMUM")
    print("Optimal protocol:", protocols[best_idx])
    print("Optimal lifetime:", optimum)

    # Save the ground-truth landscape.
    np.savetxt(
        data_dir / "ground_truth.csv",
        np.column_stack((protocols, lifetimes)),
        delimiter=",",
        header="C1,C2,C3,C4,true_lifetime",
        comments=""
    )

    metrics = []
    all_observations = []

    print("\nCAMPAIGN PERFORMANCE")

    for stage in range(1, budget + 1):

        observations = np.loadtxt(
            data_dir / "pred" / f"{stage - 1}.csv",
            delimiter=",",
            ndmin=2
        )

        all_observations.append(observations)
        cumulative = np.vstack(all_observations)

        log = (
            data_dir / "logs" / f"round_{stage}.txt"
        ).read_text()

        match = re.search(
            r"Best arm until round \d+ is \[([^\]]+)\]",
            log
        )

        if match is None:
            raise ValueError(
                f"Missing recommendation at stage {stage}"
            )

        recommendation = np.fromstring(
            match.group(1), sep=" "
        )

        assert recommendation.shape == (3,)

        value = true_lifetime(recommendation)
        regret = optimum - value
        relative_regret = 100 * regret / optimum

        unique_count = len(
            np.unique(cumulative[:, :3], axis=0)
        )

        metrics.append([
            stage,
            len(cumulative),
            unique_count,
            observations[:, 4].mean(),
            cumulative[:, 4].max(),
            value,
            regret,
            relative_regret
        ])

        print(f"\nStage {stage}")
        print("Total tests:", len(cumulative))
        print("Unique protocols tested:", unique_count)
        print("Recommendation:", recommendation)
        print("True lifetime:", value)
        print("Simple regret:", regret)
        print(f"Relative regret: {relative_regret:.2f}%")

    np.savetxt(
        data_dir / "metrics.csv",
        np.asarray(metrics),
        delimiter=",",
        header=(
            "stage,total_tests,unique_protocols,"
            "batch_mean,best_observed_lifetime,"
            "recommended_lifetime,simple_regret,"
            "relative_regret_pct"
        ),
        comments="",
        fmt="%.6f"
    )

    print("\nEvaluation complete.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--bsize", type=int, default=48)

    args = parser.parse_args()

    evaluate_campaign(
        args.seed,
        args.budget,
        args.bsize
    )