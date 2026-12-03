"""
Interactive reanalysis of the published
hyperparameter sensitivity dataset.

The reference configuration was independently
reproduced. Other configurations use the
original authors' simulation results.
"""

import json

import numpy as np
import pandas as pd

from visualize_final_results import (
    ROOT,
    OUTPUT,
    save_interactive_figure,
)


REFERENCE_ROOT = (
    ROOT.parent
    / "references"
    / "battery-fast-charging-optimization"
)

DATA_FILE = (
    REFERENCE_ROOT
    / "figures"
    / "SI"
    / "hp_sensitivity"
    / "log.csv"
)

OPTIMUM = 1208

REFERENCE_BETA = 5.0
REFERENCE_GAMMA = 1.0
REFERENCE_EPSILON = 0.5

STAGES = list(range(1, 9))


def main():

    # The original dataset does not contain
    # a header row.
    data = pd.read_csv(
        DATA_FILE,
        names=[
            "beta",
            "gamma",
            "epsilon",
            "seed",
            *[f"l{i}" for i in range(1, 11)],
        ],
    )

    # Preserve the original dataset checks.
    assert len(data) == 2100

    assert not data.duplicated(
        ["beta", "gamma", "epsilon", "seed"]
    ).any()

    beta_values = sorted(
        data["beta"].unique().tolist()
    )

    gamma_values = sorted(
        data["gamma"].unique().tolist()
    )

    epsilon_values = sorted(
        data["epsilon"].unique().tolist()
    )

    assert len(beta_values) == 6
    assert len(gamma_values) == 7
    assert len(epsilon_values) == 5

    # Convert the wide dataset into one
    # observation per seed and stage.
    long = data.melt(
        id_vars=[
            "beta",
            "gamma",
            "epsilon",
            "seed",
        ],
        value_vars=[
            f"l{i}" for i in STAGES
        ],
        var_name="stage",
        value_name="lifetime",
    )

    long["stage"] = (
        long["stage"]
        .str[1:]
        .astype(int)
    )

    # Summarize the ten campaigns associated
    # with each hyperparameter configuration.
    summary = (
        long.groupby(
            [
                "stage",
                "gamma",
                "epsilon",
                "beta",
            ]
        )["lifetime"]
        .agg(
            mean="mean",
            std="std",
            minimum="min",
            maximum="max",
            count="count",
        )
        .reset_index()
    )

    assert summary["count"].eq(10).all()

    summary["regret"] = (
        OPTIMUM - summary["mean"]
    )

    # Verify the independently reproduced
    # reference configuration.
    reference = summary.loc[
        (summary["stage"] == 4)
        & (
            summary["gamma"]
            == REFERENCE_GAMMA
        )
        & (
            summary["beta"]
            == REFERENCE_BETA
        )
        & (
            summary["epsilon"]
            == REFERENCE_EPSILON
        )
    ].iloc[0]

    assert np.isclose(
        reference["mean"],
        1172.8,
    )

    assert np.isclose(
        reference["std"],
        28.576602706098956,
    )

    summary.to_csv(
        OUTPUT / "sensitivity_summary.csv",
        index=False,
    )

    # The color scale is fixed across every
    # stage and gamma selection.
    zmin = float(summary["mean"].min())
    zmax = OPTIMUM

    beta_labels = [
        f"{value:g}"
        for value in beta_values
    ]

    epsilon_labels = [
        f"{value:g}"
        for value in epsilon_values
    ]

    heatmaps = []

    for stage in STAGES:

        for gamma in gamma_values:

            subset = summary.loc[
                (summary["stage"] == stage)
                & (summary["gamma"] == gamma)
            ]

            def matrix(column):

                return (
                    subset.pivot(
                        index="epsilon",
                        columns="beta",
                        values=column,
                    )
                    .reindex(
                        index=epsilon_values,
                        columns=beta_values,
                    )
                    .to_numpy()
                )

            means = matrix("mean")

            customdata = np.stack(
                [
                    matrix("std"),
                    matrix("minimum"),
                    matrix("maximum"),
                    matrix("regret"),
                ],
                axis=-1,
            )

            heatmaps.append({
                "stage": int(stage),
                "gamma": float(gamma),
                "means": means.tolist(),
                "customdata": customdata.tolist(),
            })

    # Derive the reference cell position
    # from the actual category ordering.
    # This avoids hard-coded plot coordinates.
    reference_x = beta_values.index(
        REFERENCE_BETA
    )

    reference_y = epsilon_values.index(
        REFERENCE_EPSILON
    )

    controls_html = """
    <div class="control-group">

        <div class="control-label">
            Kernel parameter (gamma)
        </div>

        <div
            class="button-row"
            id="gamma-buttons"
        ></div>

    </div>

    <div class="control-group">

        <div class="control-label">
            Completed experimental rounds
        </div>

        <div
            class="button-row"
            id="stage-buttons"
        ></div>

    </div>
    """

    extra_html = """
    <div class="summary-grid">

        <div class="summary-item">

            <div class="summary-label">
                Best configuration at selection
            </div>

            <div
                class="summary-value"
                id="best-lifetime"
            ></div>

        </div>

        <div class="summary-item">

            <div class="summary-label">
                Initial beta
            </div>

            <div
                class="summary-value"
                id="best-beta"
            ></div>

        </div>

        <div class="summary-item">

            <div class="summary-label">
                Epsilon
            </div>

            <div
                class="summary-value"
                id="best-epsilon"
            ></div>

        </div>

    </div>
    """

    javascript = """
const heatmaps = __HEATMAPS__;

const gammaValues = __GAMMAS__;
const stages = __STAGES__;

const betaLabels = __BETAS__;
const epsilonLabels = __EPSILONS__;

const zmin = __ZMIN__;
const zmax = __ZMAX__;

const referenceX = __REFERENCE_X__;
const referenceY = __REFERENCE_Y__;
const referenceGamma = __REFERENCE_GAMMA__;

const state = {
    gamma: 1,
    stage: 4
};


function draw() {

    const selected = heatmaps.find(
        row =>
            row.gamma === state.gamma &&
            row.stage === state.stage
    );

    const mobile = window.innerWidth < 600;

    const trace = {

        type: "heatmap",

        x: betaLabels,

        y: epsilonLabels,

        z: selected.means,

        customdata: selected.customdata,

        text: selected.means,

        texttemplate: "%{text:.0f}",

        textfont: {
            size: mobile ? 9 : 12
        },

        colorscale: "Viridis",

        zmin: zmin,

        zmax: zmax,

        xgap: 3,

        ygap: 3,

        colorbar: {

            title: {
                text: "Mean<br>lifetime<br>(cycles)",
                font: {size: 11}
            },

            thickness: mobile ? 12 : 18,

            len: 0.95,

            tickfont: {
                size: 10
            }

        },

        hovertemplate:

            `Round: ${state.stage}<br>` +

            `Gamma: ${state.gamma}<br>` +

            "Initial beta: %{x}<br>" +

            "Epsilon: %{y}<br>" +

            "Mean lifetime: %{z:.1f}<br>" +

            "Std. deviation: %{customdata[0]:.1f}<br>" +

            "Minimum: %{customdata[1]:.0f}<br>" +

            "Maximum: %{customdata[2]:.0f}<br>" +

            "Mean regret: %{customdata[3]:.1f}<br>" +

            "Campaigns: 10" +

            "<extra></extra>"

    };

    const shapes = [];

    // Highlight the reference configuration
    // only when its gamma value is selected.
    if (state.gamma === referenceGamma) {

        shapes.push({

            type: "rect",

            xref: "x",

            yref: "y",

            x0: referenceX - 0.47,

            x1: referenceX + 0.47,

            y0: referenceY - 0.47,

            y1: referenceY + 0.47,

            line: {
                color: "#16354B",
                width: 3
            },

            fillcolor: "rgba(0,0,0,0)",

            layer: "above"

        });

    }

    const layout = {

        ...baseLayout,

        height: mobile ? 350 : 420,

        margin: {
            l: mobile ? 50 : 75,
            r: mobile ? 65 : 85,
            t: 15,
            b: 65
        },

        xaxis: {

            title: {
                text: "Initial beta",
                font: {size: 12}
            },

            type: "category",

            categoryorder: "array",

            categoryarray: betaLabels,

            tickfont: {
                size: mobile ? 10 : 12
            }

        },

        yaxis: {

            title: {
                text: "Epsilon — confidence decay",
                font: {size: 12}
            },

            type: "category",

            categoryorder: "array",

            categoryarray: epsilonLabels,

            tickfont: {
                size: mobile ? 10 : 12
            },

            automargin: true

        },

        shapes: shapes

    };

    Plotly.react(
        "publication-chart",
        [trace],
        layout,
        plotConfig
    );

    // Find the highest mean lifetime within
    // the selected gamma and stage.
    let bestValue = -Infinity;

    let bestBeta = null;

    let bestEpsilon = null;

    selected.means.forEach((row, i) => {

        row.forEach((value, j) => {

            if (value > bestValue) {

                bestValue = value;

                bestBeta = betaLabels[j];

                bestEpsilon = epsilonLabels[i];

            }

        });

    });

    document.getElementById(
        "best-lifetime"
    ).textContent =
        bestValue.toFixed(1) + " cycles";

    document.getElementById(
        "best-beta"
    ).textContent = bestBeta;

    document.getElementById(
        "best-epsilon"
    ).textContent = bestEpsilon;

}


createButtonGroup(

    "gamma-buttons",

    gammaValues.map(gamma => ({
        label: String(gamma),
        value: gamma
    })),

    state.gamma,

    value => {
        state.gamma = value;
        draw();
    }

);


createButtonGroup(

    "stage-buttons",

    stages.map(stage => ({
        label: String(stage),
        value: stage
    })),

    state.stage,

    value => {
        state.stage = value;
        draw();
    }

);


draw();

window.addEventListener("resize", draw);
"""

    replacements = {
        "__HEATMAPS__": json.dumps(heatmaps),
        "__GAMMAS__": json.dumps(gamma_values),
        "__STAGES__": json.dumps(STAGES),
        "__BETAS__": json.dumps(beta_labels),
        "__EPSILONS__": json.dumps(epsilon_labels),
        "__ZMIN__": str(zmin),
        "__ZMAX__": str(zmax),
        "__REFERENCE_X__": str(reference_x),
        "__REFERENCE_Y__": str(reference_y),
        "__REFERENCE_GAMMA__": str(
            REFERENCE_GAMMA
        ),
    }

    for key, value in replacements.items():

        javascript = javascript.replace(
            key,
            value,
        )

    save_interactive_figure(
        filename="sensitivity.html",

        title="Hyperparameter sensitivity",

        subtitle=(
            "Attia et al. (2020) — "
            "210 configurations, 10 seeds each "
            "and 8 visualized experimental rounds."
        ),

        controls_html=controls_html,

        javascript=javascript,

        extra_html=extra_html,

        note=(
            "The color scale is fixed across "
            "all selections. The outlined cell "
            "identifies the independently reproduced "
            "reference configuration when gamma is 1. "
            "The best configuration displayed above "
            "is selected within the current heatmap, "
            "not across all possible gamma values. "
            "All other configurations are based on "
            "the published simulation dataset."
        ),
    )

    print("Dataset size:", len(data))
    print("Hyperparameter configurations:", 210)
    print("Visualized stages:", len(STAGES))
    print("Reference mean:", reference["mean"])
    print("Reference std:", reference["std"])


if __name__ == "__main__":

    main()