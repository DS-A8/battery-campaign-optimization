from pathlib import Path
import argparse
import shutil
import subprocess
import sys

import numpy as np

from simulate_batch import (
    simulate_batch,
    simulate_batch_historical,
    PROJECT_ROOT,
    REFERENCE_ROOT
)


def run_campaign(
    seed=0,
    budget=4,
    batch_size=48,
    mode="standard"
):

    method_dir = "clo" if mode == "standard" else "clo_historical"

    data_dir = (
        PROJECT_ROOT
        / "results"
        / method_dir
        / f"seed_{seed}_B{budget}_N{batch_size}"
    )

    # Prevent mixing results from different executions.
    data_dir.mkdir(parents=True, exist_ok=False)

    for folder in ["batch", "bounds", "pred", "logs"]:
        (data_dir / folder).mkdir()

    shutil.copy2(
        REFERENCE_ROOT / "reproduction" / "policies_all.csv",
        data_dir / "policies_all.csv"
    )

    # Include the final posterior update.
    for round_idx in range(budget + 1):

        print(f"\nCLO round {round_idx}/{budget}")

        command = [
            sys.executable,
            str(REFERENCE_ROOT / "closed_loop_oed.py"),
            f"--round_idx={round_idx}",
            f"--data_dir={data_dir}",
            "--next_batch_dir=batch",
            "--arm_bounds_dir=bounds",
            "--early_pred_dir=pred",
            f"--seed={seed}",
            f"--budget={budget}",
            f"--bsize={batch_size}",
        ]

        log_path = (
            data_dir / "logs" / f"round_{round_idx}.txt"
        )

        with log_path.open("w") as log:
            subprocess.run(
                command,
                cwd=REFERENCE_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True
            )

        # Display the relevant CLO output.
        lines = log_path.read_text().splitlines()

        for line in lines[-6:]:
            print(line)

        # Final update: no additional cells tested.
        if round_idx == budget:
            break

        batch = np.loadtxt(
            data_dir / "batch" / f"{round_idx}.csv",
            delimiter=",",
            ndmin=2
        )

        assert batch.shape == (batch_size, 3)

        if mode == "historical":
            observations = simulate_batch_historical(
                batch, seed, round_idx
            )

            assert observations.ndim == 2
            assert observations.shape[1] == 5
            assert batch_size - 2 <= len(observations) <= batch_size

        else:
            observations = simulate_batch(
                batch, seed, round_idx
            )

            assert observations.shape == (batch_size, 5)

        assert np.isfinite(observations).all()
        assert (observations[:, 4] > 0).all()

        print("Scheduled tests this round:", len(batch))
        print("Available observations:", len(observations))
        print("Missing observations:", len(batch) - len(observations))

        output_format = (
            "%.3f"
            if mode == "historical"
            else ["%.3f", "%.3f", "%.3f", "%.6f", "%.0f"]
        )

        np.savetxt(
            data_dir / "pred" / f"{round_idx}.csv",
            observations,
            delimiter=",",
            fmt=output_format
        )

        print("Tests completed:",
              (round_idx + 1) * batch_size)

        print("Batch mean lifetime:",
              observations[:, 4].mean())

    print("\nCampaign complete.")
    print("Total cell tests:", budget * batch_size)
    print("Results saved to:", data_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--bsize", type=int, default=48)
    parser.add_argument(
    "--mode",
    choices=["standard", "historical"],
    default="standard"
    )
    args = parser.parse_args()

    run_campaign(
    seed=args.seed,
    budget=args.budget,
    batch_size=args.bsize,
    mode=args.mode
    )