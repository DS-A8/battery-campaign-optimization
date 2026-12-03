import numpy as np
import pandas as pd

from benchmark_runner import PROJECT_ROOT


RESULT_FILE = (
    PROJECT_ROOT
    / "results"
    / "stopping"
    / "hi"
    / "S10_start0_MC4096"
    / "trajectories.csv"
)


def main():

    data = pd.read_csv(RESULT_FILE)

    data = data.sort_values(
        ["seed", "stage"]
    ).copy()

    data["next_regret"] = (
        data.groupby("seed")["regret"]
        .shift(-1)
    )

    data["realized_improvement"] = (
        data["regret"]
        - data["next_regret"]
    )

    valid = data.dropna(
        subset=[
            "expected_improvement",
            "realized_improvement",
        ]
    ).copy()

    valid["prediction_error"] = (
        valid["expected_improvement"]
        - valid["realized_improvement"]
    )

    summary = (
        valid.groupby("stage")
        .agg(
            mean_expected_improvement=(
                "expected_improvement", "mean"
            ),
            mean_realized_improvement=(
                "realized_improvement", "mean"
            ),
            mean_prediction_error=(
                "prediction_error", "mean"
            ),
            std_prediction_error=(
                "prediction_error", "std"
            ),
            count=("seed", "count"),
        )
        .reset_index()
    )

    print("\nInformation value diagnostics:\n")

    print(
        summary.round(3)
        .to_string(index=False)
    )

    correlation = valid[
        [
            "expected_improvement",
            "realized_improvement",
        ]
    ].corr().iloc[0, 1]

    print(
        "\nExpected vs realized improvement "
        f"correlation: {correlation:.4f}"
    )

    print("\nIndividual campaign diagnostics:\n")

    print(
        valid[
            [
                "seed",
                "stage",
                "expected_improvement",
                "realized_improvement",
                "prediction_error",
            ]
        ].round(3).to_string(index=False)
    )

    summary.to_csv(
        RESULT_FILE.parent
        / "information_value_summary.csv",
        index=False,
    )

    valid.to_csv(
        RESULT_FILE.parent
        / "information_value_diagnostics.csv",
        index=False,
    )


if __name__ == "__main__":
    main()