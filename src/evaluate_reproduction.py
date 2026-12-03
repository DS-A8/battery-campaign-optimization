
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REFERENCE_ROOT = (
    PROJECT_ROOT.parent
    / "references"
    / "battery-fast-charging-optimization"
)

# Load published hyperparameter sensitivity results.
published = pd.read_csv(
    REFERENCE_ROOT
    / "figures"
    / "SI"
    / "hp_sensitivity"
    / "log.csv",
    names=[
        "beta", "gamma", "epsilon", "seed",
        *[f"l{i}" for i in range(1, 11)]
    ]
)

# Select the configuration used in our reproduction.
target = published[
    (published["beta"] == 5.0)
    & (published["gamma"] == 1.0)
    & (published["epsilon"] == 0.5)
].sort_values("seed")

assert len(target) == 10
assert target["seed"].tolist() == list(range(10))

results = []

# Extract the lifetime of each recommended protocol.
for seed in range(10):
    campaign_dir = (
        PROJECT_ROOT
        / "results"
        / "clo_historical"
        / f"seed_{seed}_B8_N48"
    )

    for stage in range(1, 9):
        log = (
            campaign_dir
            / "logs"
            / f"round_{stage}.txt"
        ).read_text()

        match = re.search(
            r"Lifetime of current best arm as per data simulator:\s*(\d+)",
            log
        )

        if match is None:
            raise ValueError(
                f"Missing lifetime: seed={seed}, stage={stage}"
            )

        reproduced = int(match.group(1))

        expected = int(
            target.loc[
                target["seed"] == seed,
                f"l{stage}"
            ].iloc[0]
        )

        results.append({
            "seed": seed,
            "stage": stage,
            "published": expected,
            "reproduced": reproduced,
            "error": reproduced - expected
        })

results = pd.DataFrame(results)

# Primary reproduction target: first four stages.
primary = results[results["stage"] <= 4]
stage_four = results[results["stage"] == 4]

print("FOUR-STAGE REPRODUCTION")
print(primary.to_string(index=False))

print("\nMEAN TRAJECTORY")
print(
    primary.groupby("stage")[
        ["published", "reproduced"]
    ].mean()
)

print("\nSTAGE FOUR AGGREGATE")
print("Published mean:", stage_four["published"].mean())
print("Reproduced mean:", stage_four["reproduced"].mean())
print("Published std:", stage_four["published"].std())
print("Reproduced std:", stage_four["reproduced"].std())

print("\nREPRODUCTION ERRORS")
print("Exact matches:", (primary["error"] == 0).sum())
print("Total comparisons:", len(primary))
print("MAE:", primary["error"].abs().mean())
print("RMSE:", np.sqrt((primary["error"] ** 2).mean()))
print("Maximum error:", primary["error"].abs().max())

# Secondary diagnostic: all eight reconstructed stages.
print("\nEIGHT-STAGE DIAGNOSTIC")
print("Exact matches:", (results["error"] == 0).sum())
print("Total comparisons:", len(results))

output = (
    PROJECT_ROOT
    / "results"
    / "clo_historical"
    / "reproduction_comparison.csv"
)

results.to_csv(output, index=False)

print("\nResults saved to:", output)
