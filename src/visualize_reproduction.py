"""
Interactive reproduction of the published
battery optimization benchmark.
"""

import json

import pandas as pd

from visualize_final_results import (
    ROOT,
    OUTPUT,
    dataframe_records,
    save_interactive_figure,
)


DATA_FILE = (
    ROOT
    / "results"
    / "clo_historical"
    / "reproduction_comparison.csv"
)

OPTIMUM = 1208


def main():

    data = pd.read_csv(DATA_FILE)

    # Preserve the original reproduction checks.
    assert len(data) == 80
    assert data["error"].eq(0).all()

    mean = (
        data.groupby("stage")[
            ["published", "reproduced"]
        ]
        .mean()
        .reset_index()
    )

    records = dataframe_records(data)
    mean_records = dataframe_records(mean)

    controls_html = """
    <div class="control-group">
        <div class="control-label">
            Campaign selection
        </div>

        <div
            class="button-row"
            id="campaign-buttons"
        ></div>
    </div>
    """

    javascript = """
const records = __RECORDS__;
const means = __MEANS__;
const optimum = __OPTIMUM__;

const seeds = [
    ...new Set(records.map(row => row.seed))
].sort((a, b) => a - b);

const state = {
    selection: "all"
};


function draw() {

    const traces = [];

    const showMeans =
        state.selection === "all" ||
        state.selection === "mean";

    const mobile = window.innerWidth < 600;

    seeds.forEach(seed => {

        const visible =
            state.selection === "all" ||
            state.selection === String(seed);

        if (!visible) return;

        const rows = records.filter(
            row => row.seed === seed
        ).sort(
            (a, b) => a.stage - b.stage
        );

        const individual =
            state.selection !== "all";

        traces.push({

            type: "scatter",

            mode: "lines+markers",

            name: `Seed ${seed}`,

            x: rows.map(row => row.stage),

            y: rows.map(row => row.reproduced),

            line: {
                color: individual
                    ? "#4477AA"
                    : "#94a3b8",

                width: individual ? 3 : 1.5
            },

            marker: {
                size: individual ? 8 : 5
            },

            opacity: individual ? 1 : 0.5,

            showlegend: individual,

            customdata: rows.map(row => [
                row.stage * 48,
                row.published,
                row.error
            ]),

            hovertemplate:
                `Seed ${seed}<br>` +
                "Round: %{x}<br>" +
                "Reproduced: %{y} cycles<br>" +
                "Published: %{customdata[1]} cycles<br>" +
                "Error: %{customdata[2]} cycles<br>" +
                "Scheduled tests: %{customdata[0]}" +
                "<extra></extra>"

        });

    });

    if (showMeans) {

        traces.push({

            type: "scatter",

            mode: "lines+markers",

            name: "Published mean",

            x: means.map(row => row.stage),

            y: means.map(row => row.published),

            line: {
                color: "#929CAB",
                width: 6
            },

            marker: {size: 10},

            hovertemplate:
                "Round %{x}<br>" +
                "Published mean: %{y:.1f} cycles" +
                "<extra></extra>"

        });

        traces.push({

            type: "scatter",

            mode: "lines+markers",

            name: "Reproduced mean",

            x: means.map(row => row.stage),

            y: means.map(row => row.reproduced),

            line: {
                color: "#4477AA",
                width: 3,
                dash: "dash"
            },

            marker: {size: 6},

            hovertemplate:
                "Round %{x}<br>" +
                "Reproduced mean: %{y:.1f} cycles" +
                "<extra></extra>"

        });

    }

    const layout = {

        ...baseLayout,

        height: mobile ? 420 : 460,

        margin: {
            l: 65,
            r: 20,
            t: 20,
            b: 100
        },

        xaxis: {
            title: {
                text: "Completed experimental rounds",
                font: {size: 12}
            },
            dtick: 1,
            range: [0.8, 8.2],
            gridcolor: "#eef0f3"
        },

        yaxis: {
            title: {
                text: "Recommended lifetime (cycles)",
                font: {size: 12}
            },
            range: [600, 1300],
            gridcolor: "#eef0f3",
            automargin: true
        },

        shapes: [

            {
                type: "line",
                xref: "paper",
                x0: 0,
                x1: 1,
                y0: optimum,
                y1: optimum,
                line: {
                    color: "#228833",
                    dash: "dot",
                    width: 2
                }
            },

            {
                type: "line",
                x0: 4,
                x1: 4,
                yref: "paper",
                y0: 0,
                y1: 1,
                line: {
                    color: "#929CAB",
                    dash: "dot",
                    width: 1.5
                }
            }

        ],

        annotations: [

            {
                xref: "paper",
                x: 1,
                y: optimum,
                text: "Global optimum: 1208 cycles",
                showarrow: false,
                xanchor: "right",
                yanchor: "bottom",
                font: {
                    size: 11,
                    color: "#228833"
                }
            },

            {
                x: 4,
                yref: "paper",
                y: 1,
                text: "Four-round evaluation",
                showarrow: false,
                xanchor: "left",
                yanchor: "top",
                font: {
                    size: 10,
                    color: "#667085"
                }
            }

        ],

        legend: {
            orientation: "h",
            x: 0,
            y: -0.23,
            font: {size: 11}
        },

        hovermode: "closest"

    };

    Plotly.react(
        "publication-chart",
        traces,
        layout,
        plotConfig
    );

}


const options = [

    {
        label: "All campaigns",
        value: "all"
    },

    {
        label: "Mean comparison",
        value: "mean"
    },

    ...seeds.map(seed => ({
        label: `Seed ${seed}`,
        value: String(seed)
    }))

];


createButtonGroup(

    "campaign-buttons",

    options,

    state.selection,

    value => {
        state.selection = value;
        draw();
    }

);


draw();

window.addEventListener("resize", draw);
"""

    javascript = javascript.replace(
        "__RECORDS__",
        json.dumps(records),
    ).replace(
        "__MEANS__",
        json.dumps(mean_records),
    ).replace(
        "__OPTIMUM__",
        str(OPTIMUM),
    )

    save_interactive_figure(
        filename="reproduction.html",

        title="Reproducing sequential battery optimization",

        subtitle=(
            "Attia et al. (2020) — "
            "10 seeds, 8 experimental rounds "
            "and 80 exact lifetime matches."
        ),

        controls_html=controls_html,

        javascript=javascript,

        note=(
            "The published and reproduced mean "
            "trajectories overlap exactly. "
            "The four-round reference corresponds "
            "to the primary experimental budget. "
            "The eight-round extension provides "
            "additional computational validation."
        ),
    )

    print("Validation: 80/80 exact matches.")


if __name__ == "__main__":

    main()