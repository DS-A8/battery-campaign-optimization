import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train_fitted_q import (
    COSTS,
    FEATURE_COLUMNS,
    make_regressor,
    expand_costs,
)

from benchmark_runner import PROJECT_ROOT


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--name",
        required=True,
    )

    args = parser.parse_args()

    start = time.perf_counter()

    transitions = pd.read_csv(
        args.dataset
    )

    data = expand_costs(
        transitions
    )

    models = {}

    diagnostics = []

    for stage in (3, 2, 1):

        current = data[
            data["stage"] == stage
        ].copy()

        X = current[FEATURE_COLUMNS]

        targets = (
            current["reward"].to_numpy()
        )

        assert np.isfinite(targets).all()

        regressor = make_regressor(
            seed=42 + stage
        )

        regressor.fit(
            X,
            targets,
        )

        models[stage] = regressor

        predictions = regressor.predict(X)

        diagnostics.append({

            "stage": stage,

            "samples": len(current),

            "mean_reward": float(
                targets.mean()
            ),

            "training_rmse": float(
                np.sqrt(
                    np.mean(
                        (predictions - targets)**2
                    )
                )
            ),

            "training_continue_fraction": float(
                np.mean(predictions > 0)
            ),

        })

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "learning"
        / "models"
        / args.name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    bundle = {

        "models": models,

        "feature_columns": FEATURE_COLUMNS,

        "costs": COSTS,

        "horizon": 4,

        "allocation": "clo",

        "method": "learned_myopic",

    }

    joblib.dump(
        bundle,
        output_dir / "learned_myopic.joblib",
        compress=3,
    )

    diagnostics = pd.DataFrame(
        diagnostics
    )

    diagnostics.to_csv(
        output_dir / "training_diagnostics.csv",
        index=False,
    )

    print("\nLearned myopic diagnostics:\n")

    print(
        diagnostics.round(3).to_string(
            index=False
        )
    )

    print(
        f"\nTraining time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print(
        f"Model saved to: {output_dir}"
    )


if __name__ == "__main__":
    main()