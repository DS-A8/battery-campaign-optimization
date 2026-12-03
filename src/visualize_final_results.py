"""
Generate interactive publication figures for State & Action.

The figures use saved experimental results and do not
rerun simulations or retrain any models.

HTML controls are placed outside the Plotly chart area
to provide independent, responsive button groups.
"""

from pathlib import Path
import json

import pandas as pd
import plotly.graph_objects as go


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
OUTPUT = ROOT / "website" / "figures"

ANALYSIS = RESULTS / "belief_analysis" / "final_v1"
DIAGNOSTICS = RESULTS / "belief_diagnostics"

OUTPUT.mkdir(parents=True, exist_ok=True)

COSTS = [0, 5, 10, 15, 20, 30, 50]

BATCH_SIZE = 48
DAYS_PER_ROUND = 4

COLORS = {
    "original": "#4477AA",
    "stationary": "#CCBB44",
    "empirical": "#228833",
    "reference": "#929CAB",
}

CONFIG = {
    "responsive": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "lasso2d",
        "select2d",
    ],
}


# ==================================================
# SHARED HTML STYLE
# ==================================================

CSS = """
<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 16px;
    background: #ffffff;
    color: #243142;
    font-family: Arial, sans-serif;
    font-size: 14px;
}

.figure-container {
    width: 100%;
    max-width: 1200px;
    margin: 0 auto;
}

.figure-title {
    font-size: 21px;
    font-weight: 600;
    margin: 0 0 8px 0;
    line-height: 1.35;
}

.figure-subtitle {
    font-size: 14px;
    color: #667085;
    line-height: 1.5;
    margin-bottom: 22px;
}

.control-group {
    margin-bottom: 16px;
}

.control-label {
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 8px;
}

.button-row {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
}

.control-button {
    border: 1px solid #d0d5dd;
    border-radius: 20px;
    background: #ffffff;
    color: #475467;
    padding: 8px 15px;
    font-size: 13px;
    font-family: inherit;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.15s,
                border-color 0.15s,
                color 0.15s;
}

.control-button:hover {
    background: #eef2f7;
    border-color: #98a2b3;
}

.control-button.active {
    background: #344e70;
    border-color: #344e70;
    color: #ffffff;
}

.control-button:focus-visible {
    outline: 2px solid #4477AA;
    outline-offset: 3px;
}

.chart-container {
    width: 100%;
}

.summary-heading {
    margin-top: 24px;
    font-size: 14px;
    font-weight: 600;
    color: #344054;
}

.summary-grid {
    display: grid;
    grid-template-columns:
        repeat(3, minmax(0, 1fr));
    gap: 16px;
    border-top: 1px solid #e4e7ec;
    padding-top: 24px;
    margin-top: 12px;
}

.summary-item {
    padding: 5px 0;
}

.summary-label {
    display: block;
    font-size: 14px;
    color: #667085;
    margin-bottom: 6px;
    line-height: 1.4;
}

.summary-value {
    font-size: 27px;
    font-weight: 600;
    color: #228833;
}

.figure-note {
    color: #667085;
    font-size: 12px;
    line-height: 1.6;
    margin-top: 16px;
}

.legend-row {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    margin: 10px 0;
    font-size: 12px;
    color: #667085;
}

.legend-item {
    display: flex;
    align-items: center;
    gap: 6px;
}

.legend-color {
    width: 12px;
    height: 12px;
    border-radius: 3px;
}

@media (max-width: 600px) {

    body {
        padding: 8px;
    }

    .figure-title {
        font-size: 18px;
    }

    .control-button {
        font-size: 12px;
        padding: 7px 11px;
    }

    .summary-grid {
        grid-template-columns: 1fr;
        gap: 8px;
    }

    .summary-value {
        font-size: 23px;
    }
}

</style>
"""


# ==================================================
# SHARED JAVASCRIPT
# ==================================================

# Each control group manages one independent setting.
# Changing a button updates that setting and redraws
# the chart without resetting other selections.

JAVASCRIPT = """
function createButtonGroup(
    containerId,
    options,
    initialValue,
    onChange
) {

    const container =
        document.getElementById(containerId);

    container.innerHTML = "";

    options.forEach(option => {

        const button =
            document.createElement("button");

        button.type = "button";

        button.className = "control-button";

        button.textContent = option.label;

        button.dataset.value =
            String(option.value);

        const selected =
            String(option.value) ===
            String(initialValue);

        button.classList.toggle(
            "active",
            selected
        );

        button.setAttribute(
            "aria-pressed",
            String(selected)
        );

        button.addEventListener("click", () => {

            container.querySelectorAll(
                ".control-button"
            ).forEach(item => {

                item.classList.remove("active");

                item.setAttribute(
                    "aria-pressed",
                    "false"
                );

            });

            button.classList.add("active");

            button.setAttribute(
                "aria-pressed",
                "true"
            );

            onChange(option.value);

        });

        container.appendChild(button);

    });

}
"""


# ==================================================
# SHARED UTILITIES
# ==================================================

def dataframe_records(frame):
    """
    Convert a DataFrame into JSON-compatible records.

    Pandas converts missing numerical values to null,
    avoiding invalid JavaScript NaN values.
    """

    return json.loads(
        frame.to_json(
            orient="records",
            double_precision=12,
        )
    )


def base_layout():
    """
    Common chart appearance.

    Titles and controls are handled by the surrounding
    HTML rather than positioned inside Plotly.
    """

    return dict(
        template="plotly_white",
        font=dict(
            family="Arial, sans-serif",
            size=13,
            color="#243142",
        ),
        margin=dict(
            l=20,
            r=35,
            t=15,
            b=55,
        ),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        hoverlabel=dict(
            namelength=-1,
        ),
        autosize=True,
    )


def save_interactive_figure(
    filename,
    title,
    subtitle,
    controls_html,
    javascript,
    note="",
    extra_html="",
):
    """
    Write a self-contained interactive HTML document.

    Plotly is embedded locally so the figure does not
    depend on an external JavaScript CDN.
    """

    placeholder = go.Figure()

    placeholder.update_layout(
        **base_layout(),
        height=400,
    )

    chart_html = placeholder.to_html(
        full_html=False,
        include_plotlyjs=True,
        config=CONFIG,
        div_id="publication-chart",
    )

    html = f"""
<!DOCTYPE html>
<html lang="en">

<head>

    <meta charset="utf-8">

    <meta
        name="viewport"
        content="width=device-width, initial-scale=1"
    >

    <title>{title}</title>

    {CSS}

</head>

<body>

<div class="figure-container">

    <h2 class="figure-title">
        {title}
    </h2>

    <div class="figure-subtitle">
        {subtitle}
    </div>

    {controls_html}

    <div class="chart-container">
        {chart_html}
    </div>

    {extra_html}

    <div class="figure-note">
        {note}
    </div>

</div>

<script>

{JAVASCRIPT}

const baseLayout = {json.dumps(base_layout())};

const plotConfig = {json.dumps(CONFIG)};

{javascript}

</script>

</body>

</html>
"""

    path = OUTPUT / filename

    path.write_text(
        html,
        encoding="utf-8",
    )

    print(f"Created {filename}")


# ==================================================
# FIGURE 1 — EXPERIMENTAL EFFICIENCY
# ==================================================

def experimental_efficiency():

    # All controllers use the same final joint-evaluation campaign seeds.
    frames = []
    for belief, run in [("original", "final_test_v1"),
                        ("empirical", "empirical_final_test_v1")]:
        folder = RESULTS / "joint" / "evaluations" / run
        data = pd.read_csv(folder / "summary.csv")
        data = data.loc[(data["parameter"] == 0) |
                        ((data["method"] == "fixed_clo") & (data["parameter"] == 4))].copy()
        data["belief"] = belief
        data["method"] = data["method"].replace({
            "fixed_clo": "fixed_4", "stopping_fitted_q": "fitted_q",
            "stopping_learned_myopic": "learned_myopic"})
        data = data.rename(columns={"mean_rounds": "rounds", "mean_tests": "tests",
                                    "mean_regret": "regret", "mean_total_cost": "total_cost"})
        frames.append(data)
    zero = pd.read_csv(RESULTS / "joint" / "evaluations" /
                       "empirical_final_test_v1" / "zero_experiments.csv")
    assert len(zero) == 5000 and zero["seed"].is_unique
    frames.append(pd.DataFrame([dict(belief="empirical", method="zero_experiments",
        experiment_cost=c, rounds=0, tests=0, regret=zero.regret.mean(),
        total_cost=zero.regret.mean(), campaigns=len(zero)) for c in COSTS]))
    summary = pd.concat(frames, ignore_index=True)
    summary["duration_days"] = DAYS_PER_ROUND * summary["rounds"]

    policies = [
        (
            "original",
            "fixed_4",
            "Original fixed budget",
        ),
        (
            "original",
            "bayesian_myopic",
            "Original Bayesian",
        ),
        (
            "original",
            "fitted_q",
            "Original stopping FQI",
        ),
        (
            "empirical",
            "fixed_4",
            "Empirical fixed budget",
        ),
        (
            "empirical",
            "bayesian_myopic",
            "Empirical Bayesian",
        ),
        (
            "empirical",
            "learned_myopic",
            "Empirical learned myopic",
        ),
        (
            "empirical",
            "fitted_q",
            "Empirical stopping FQI",
        ),
        (
            "empirical",
            "joint_fitted_q",
            "Empirical joint FQI",
        ),
        (
            "empirical",
            "zero_experiments",
            "Empirical prior alone",
        ),
    ]

    records = []

    for cost in COSTS:

        for belief, method, label in policies:

            row = summary.loc[
                (summary["belief"] == belief)
                & (summary["method"] == method)
                & (
                    summary["experiment_cost"]
                    == cost
                )
            ]

            if len(row) != 1:

                raise ValueError(
                    "Expected one result for "
                    f"{belief}, {method}, cost {cost}. "
                    f"Found {len(row)}."
                )

            record = row.iloc[0].to_dict()

            record["label"] = label

            if method == "fixed_4":

                record["color"] = COLORS["reference"]

            else:

                record["color"] = COLORS[belief]

            records.append(record)

    records = dataframe_records(
        pd.DataFrame(records)
    )

    controls_html = """
    <div class="control-group">

        <div class="control-label">
            Experimental cost per round
        </div>

        <div
            class="button-row"
            id="cost-buttons"
        ></div>

    </div>

    <div class="control-group">

        <div class="control-label">
            Performance metric
        </div>

        <div
            class="button-row"
            id="metric-buttons"
        ></div>

    </div>

    <div class="legend-row">

        <div class="legend-item">

            <span
                class="legend-color"
                style="background:#929CAB"
            ></span>

            Fixed budget

        </div>

        <div class="legend-item">

            <span
                class="legend-color"
                style="background:#4477AA"
            ></span>

            Original belief

        </div>

        <div class="legend-item">

            <span
                class="legend-color"
                style="background:#228833"
            ></span>

            Empirical belief

        </div>

    </div>
    """

    extra_html = """
    <div class="summary-heading" id="selected-controller"></div>
    <div class="summary-grid">

        <div class="summary-item">

            <div class="summary-label">
                Campaign time saved
            </div>

            <div
                class="summary-value"
                id="time-saved"
            ></div>

        </div>

        <div class="summary-item">

            <div class="summary-label">
                Scheduled tests saved
            </div>

            <div
                class="summary-value"
                id="tests-saved"
            ></div>

        </div>

        <div class="summary-item">

            <div class="summary-label">
                Experimental resources saved
            </div>

            <div
                class="summary-value"
                id="resources-saved"
            ></div>

        </div>

    </div>
    """

    javascript = """
const records = __RECORDS__;

const costs = __COSTS__;

const state = {
    cost: 5,
    metric: "duration_days"
};

const metrics = {
    duration_days: {
        label: "Days",
        axis: "Campaign duration (days)",
        decimals: 2,
        suffix: " days"
    },
    tests: {
        label: "Tests",
        axis: "Scheduled battery tests",
        decimals: 1,
        suffix: ""
    },
    rounds: {
        label: "Rounds",
        axis: "Completed experimental rounds",
        decimals: 2,
        suffix: ""
    },
    regret: {
        label: "Regret",
        axis: "Recommendation regret (cycles)",
        decimals: 2,
        suffix: ""
    },
    total_cost: {
        label: "Economic cost",
        axis: "Economic objective (cycle equivalents)",
        decimals: 2,
        suffix: ""
    }
};


function draw() {

    const rows = records.filter(
        row => row.experiment_cost === state.cost
    );

    const metric = metrics[state.metric];

    const values = rows.map(
        row => row[state.metric]
    );

    const maxValue = Math.max(...values, 1);

    const mobile = window.innerWidth < 600;

    const trace = {

        type: "bar",

        orientation: "h",

        x: values,

        y: rows.map(row => row.label),

        marker: {
            color: rows.map(row => row.color)
        },

        text: values.map(
            value =>
                value.toFixed(metric.decimals)
                + metric.suffix
        ),

        textposition: "outside",

        cliponaxis: false,

        customdata: rows.map(row => [
            row.rounds,
            row.tests,
            row.duration_days,
            row.regret,
            row.total_cost
        ]),

        hovertemplate:
            "<b>%{y}</b><br>" +
            "Rounds: %{customdata[0]:.3f}<br>" +
            "Tests: %{customdata[1]:.1f}<br>" +
            "Days: %{customdata[2]:.2f}<br>" +
            "Regret: %{customdata[3]:.3f}<br>" +
            "Objective: %{customdata[4]:.3f}" +
            "<extra></extra>"

    };

    const layout = {

        ...baseLayout,

        height: mobile ? 520 : 480,

        showlegend: false,

        bargap: 0.40,

        margin: {
            l: mobile ? 10 : 20,
            r: mobile ? 45 : 65,
            t: 10,
            b: 75
        },

        xaxis: {
            title: {
                text: metric.axis,
                font: {size: 12}
            },
            range: [0, maxValue * 1.30],
            gridcolor: "#eef0f3",
            zeroline: false
        },

        yaxis: {
            autorange: "reversed",
            automargin: true,
            tickfont: {
                size: mobile ? 10 : 12
            }
        }

    };

    // Reserve the actual chart height before rendering.
    document.getElementById("publication-chart").style.height =
        layout.height + "px";

    Plotly.react(
        "publication-chart",
        [trace],
        layout,
        plotConfig
    );

    // Compare the combined approach against the
    // original four-round simulation benchmark.

    const reference = rows.find(
        row =>
            row.belief === "original" &&
            row.method === "fixed_4"
    );

    // Select the lowest observed mean economic objective among
    // displayed experimental controllers, not the prior-only benchmark.
    const candidate = rows.filter(row => row.method !== "zero_experiments")
        .sort((a, b) => a.total_cost - b.total_cost || a.tests - b.tests)[0];

    document.getElementById("selected-controller").textContent =
        "Lowest mean economic cost among experimental controllers: " +
        candidate.label + " — savings versus original fixed budget";

    const daysSaved =
        reference.duration_days
        - candidate.duration_days;

    const testsSaved =
        reference.tests
        - candidate.tests;

    const percentageSaved =
        100 * (
            1 - candidate.tests / reference.tests
        );

    document.getElementById(
        "time-saved"
    ).textContent =
        daysSaved.toFixed(2) + " days";

    document.getElementById(
        "tests-saved"
    ).textContent =
        testsSaved.toFixed(1);

    document.getElementById(
        "resources-saved"
    ).textContent =
        percentageSaved.toFixed(1) + "%";

}


createButtonGroup(

    "cost-buttons",

    costs.map(cost => ({
        label: String(cost),
        value: cost
    })),

    state.cost,

    value => {
        state.cost = value;
        draw();
    }

);


createButtonGroup(

    "metric-buttons",

    Object.entries(metrics).map(
        ([value, metric]) => ({
            label: metric.label,
            value: value
        })
    ),

    state.metric,

    value => {
        state.metric = value;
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
        "__COSTS__",
        json.dumps(COSTS),
    )

    save_interactive_figure(
        filename="experimental_efficiency.html",

        title=(
            "How much experimentation "
            "do we actually need?"
        ),

        subtitle=(
            "5,000 paired simulated campaigns. "
            "Compare experimental resources, "
            "recommendation quality and economic cost."
        ),

        controls_html=controls_html,

        javascript=javascript,

        extra_html=extra_html,

        note=(
            "Duration estimates assume four days per "
            "round and 48 parallel testing channels. "
            "Tests are scheduled battery experiments, "
            "not necessarily unique protocols. "
            "Resource savings compare the displayed experimental controller with the lowest mean economic objective at the selected cost "
            "against the original fixed-budget "
            "simulation benchmark. The prior-only "
            "benchmark is external to the mandatory "
            "first-batch formulation. Zero cost is a diagnostic limiting case: "
            "resource consumption remains physical but is not penalized in the objective."
        ),
    )

    pd.DataFrame(records).to_csv(
        OUTPUT / "experimental_efficiency.csv",
        index=False,
    )


# ==================================================
# FIGURE 2 — BELIEF DIAGNOSTICS
# ==================================================

def belief_diagnostics():

    models = [
        (
            "original_v1",
            "Original belief",
            COLORS["original"],
        ),
        (
            "stationary_v1",
            "Calibrated stationary",
            COLORS["stationary"],
        ),
        (
            "empirical_v1",
            "Empirical belief",
            COLORS["empirical"],
        ),
    ]

    # These column names correspond to the confirmed
    # schema of the diagnostic summary files.
    metrics = {
        "all_rmse": {
            "label": "RMSE",
            "axis": "Posterior RMSE (cycles)",
        },
        "untested_rmse": {
            "label": "Untested RMSE",
            "axis": "Untested protocol RMSE (cycles)",
        },
        "all_coverage_95": {
            "label": "Coverage",
            "axis": "95% interval coverage",
        },
        "rank_correlation": {
            "label": "Rank correlation",
            "axis": "Spearman rank correlation",
        },
        "regret": {
            "label": "Regret",
            "axis": "Recommendation regret (cycles)",
        },
    }

    frames = []

    for folder, label, color in models:

        frame = pd.read_csv(
            DIAGNOSTICS
            / folder
            / "summary.csv"
        )

        required = [
            "stage",
            *metrics.keys(),
        ]

        missing = [
            column
            for column in required
            if column not in frame.columns
        ]

        if missing:

            raise ValueError(
                f"Missing diagnostic columns "
                f"in {folder}: {missing}"
            )

        frame = frame[required].copy()

        frame["model"] = label

        frame["color"] = color

        frames.append(frame)

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    records = dataframe_records(combined)

    controls_html = """
    <div class="control-group">

        <div class="control-label">
            Diagnostic metric
        </div>

        <div
            class="button-row"
            id="diagnostic-buttons"
        ></div>

    </div>
    """

    javascript = """
const records = __RECORDS__;

const metrics = __METRICS__;

const state = {
    metric: "all_rmse"
};

const models = [
    ...new Set(
        records.map(row => row.model)
    )
];


function draw() {

    const metric = metrics[state.metric];

    const traces = models.map(model => {

        const rows = records.filter(
            row => row.model === model
        ).sort(
            (a, b) => a.stage - b.stage
        );

        return {

            type: "scatter",

            mode: "lines+markers",

            name: model,

            x: rows.map(row => row.stage),

            y: rows.map(
                row => row[state.metric]
            ),

            line: {
                color: rows[0].color,
                width: 3
            },

            marker: {
                size: 8
            },

            connectgaps: false,

            hovertemplate:
                "Round %{x}<br>" +
                "%{y:.3f}" +
                "<extra>%{fullData.name}</extra>"

        };

    });

    const coverage =
        state.metric === "all_coverage_95";

    const correlation =
        state.metric === "rank_correlation";

    const yaxis = {
        title: {
            text: metric.axis,
            font: {size: 12}
        },
        automargin: true,
        gridcolor: "#eef0f3"
    };

    // Coverage is a proportion, while Spearman
    // correlation is bounded between -1 and 1.

    if (coverage) {

        yaxis.tickformat = ".0%";

        yaxis.range = [0, 1.02];

    } else if (correlation) {

        yaxis.range = [-1, 1.02];

    } else {

        yaxis.rangemode = "tozero";

    }

    const shapes = coverage ? [

        {
            type: "line",
            xref: "paper",
            x0: 0,
            x1: 1,
            y0: 0.95,
            y1: 0.95,
            line: {
                dash: "dash",
                color: "#888888",
                width: 1.5
            }
        }

    ] : [];

    const layout = {

        ...baseLayout,

        height: 390,

        margin: {
            l: 65,
            r: 20,
            t: 15,
            b: 100
        },

        xaxis: {
            title: {
                text: "Completed experimental rounds",
                font: {size: 12}
            },
            dtick: 1,
            gridcolor: "#eef0f3"
        },

        yaxis: yaxis,

        shapes: shapes,

        legend: {
            orientation: "h",
            x: 0,
            y: -0.25,
            font: {size: 11}
        },

        hovermode: "x unified"

    };

    Plotly.react(
        "publication-chart",
        traces,
        layout,
        plotConfig
    );

}


createButtonGroup(

    "diagnostic-buttons",

    Object.entries(metrics).map(
        ([value, metric]) => ({
            label: metric.label,
            value: value
        })
    ),

    state.metric,

    value => {
        state.metric = value;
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
        "__METRICS__",
        json.dumps(metrics),
    )

    save_interactive_figure(
        filename="belief_diagnostics.html",

        title="How does knowledge improve?",

        subtitle=(
            "Comparison of three belief models "
            "across 1,000 independent simulated "
            "diagnostic campaigns."
        ),

        controls_html=controls_html,

        javascript=javascript,

        note=(
            "The dashed line in the coverage view "
            "represents nominal 95% interval coverage. "
            "Rank correlation may be undefined when "
            "all prior predictions are identical. "
            "Experimental allocations can differ "
            "between belief models."
        ),
    )

    combined.drop(
        columns="color"
    ).to_csv(
        OUTPUT / "belief_diagnostics.csv",
        index=False,
    )


# ==================================================
# FIGURE 3 — SOURCES OF ECONOMIC VALUE
# ==================================================

def contribution_explorer():

    intervals = pd.read_csv(
        ANALYSIS / "paired_confidence_intervals.csv"
    )

    intervals = intervals.loc[
        intervals["metric"]
        == "economic_cost_saved"
    ].copy()

    comparisons = [
        (
            "belief_improvement_bayesian_myopic",
            "Better belief",
            COLORS["empirical"],
        ),
        (
            "original_learning",
            "Learning — original belief",
            COLORS["original"],
        ),
        (
            "original_planning",
            "Planning — original belief",
            COLORS["original"],
        ),
        (
            "empirical_learning",
            "Learning — empirical belief",
            COLORS["empirical"],
        ),
        (
            "empirical_planning",
            "Planning — empirical belief",
            COLORS["empirical"],
        ),
    ]

    groups = [
        ("overall", "All campaigns"),
        ("all_randomized", "Randomized landscapes"),
        ("all_original", "Original landscapes"),
    ]

    records = []

    for group, group_label in groups:

        for cost in COSTS:

            for comparison, label, color in comparisons:

                row = intervals.loc[
                    (
                        intervals["comparison"]
                        == comparison
                    )
                    & (
                        intervals["landscape_group"]
                        == group
                    )
                    & (
                        intervals["experiment_cost"]
                        == cost
                    )
                ]

                if len(row) != 1:

                    raise ValueError(
                        "Expected one interval for "
                        f"{comparison}, {group}, "
                        f"cost {cost}. "
                        f"Found {len(row)}."
                    )

                record = row.iloc[0].to_dict()

                record["label"] = label

                record["color"] = color

                records.append(record)

    records = dataframe_records(
        pd.DataFrame(records)
    )

    controls_html = """
    <div class="control-group">

        <div class="control-label">
            Evaluation population
        </div>

        <div
            class="button-row"
            id="population-buttons"
        ></div>

    </div>

    <div class="control-group">

        <div class="control-label">
            Experimental cost per round
        </div>

        <div
            class="button-row"
            id="contribution-cost-buttons"
        ></div>

    </div>
    """

    javascript = """
const records = __RECORDS__;

const costs = __COSTS__;

const groups = __GROUPS__;

const state = {
    group: "overall",
    cost: 5
};


function draw() {

    const rows = records.filter(
        row =>
            row.landscape_group === state.group &&
            row.experiment_cost === state.cost
    );

    const mobile = window.innerWidth < 600;

    const trace = {

        type: "scatter",

        mode: "markers",

        x: rows.map(row => row.mean),

        y: rows.map(row => row.label),

        marker: {
            color: rows.map(row => row.color),
            size: 10
        },

        error_x: {

            type: "data",

            symmetric: false,

            array: rows.map(
                row => row.ci_upper - row.mean
            ),

            arrayminus: rows.map(
                row => row.mean - row.ci_lower
            ),

            thickness: 2,

            width: 5

        },

        customdata: rows.map(row => [
            row.ci_lower,
            row.ci_upper,
            row.campaigns
        ]),

        hovertemplate:
            "<b>%{y}</b><br>" +
            "Savings: %{x:.3f}<br>" +
            "95% CI: " +
            "[%{customdata[0]:.3f}, " +
            "%{customdata[1]:.3f}]<br>" +
            "Campaigns: %{customdata[2]:.0f}" +
            "<extra></extra>"

    };

    // Always include zero so visitors can distinguish
    // positive from negative economic improvements.

    const lower = Math.min(
        0,
        ...rows.map(row => row.ci_lower)
    );

    const upper = Math.max(
        0,
        ...rows.map(row => row.ci_upper)
    );

    const padding = Math.max(
        (upper - lower) * 0.10,
        0.2
    );

    const layout = {

        ...baseLayout,

        height: 350,

        showlegend: false,

        margin: {
            l: 10,
            r: 25,
            t: 15,
            b: 65
        },

        xaxis: {

            title: {
                text: "Economic cost saved (cycle equivalents)",
                font: {size: 12}
            },

            range: [
                lower - padding,
                upper + padding
            ],

            gridcolor: "#eef0f3",

            zeroline: false

        },

        yaxis: {

            autorange: "reversed",

            automargin: true,

            tickfont: {
                size: mobile ? 10 : 12
            }

        },

        shapes: [

            {
                type: "line",
                x0: 0,
                x1: 0,
                yref: "paper",
                y0: 0,
                y1: 1,
                line: {
                    dash: "dash",
                    color: "#888888",
                    width: 1.5
                }
            }

        ]

    };

    Plotly.react(
        "publication-chart",
        [trace],
        layout,
        plotConfig
    );

}


createButtonGroup(

    "population-buttons",

    groups.map(group => ({
        label: group[1],
        value: group[0]
    })),

    state.group,

    value => {
        state.group = value;
        draw();
    }

);


createButtonGroup(

    "contribution-cost-buttons",

    costs.map(cost => ({
        label: String(cost),
        value: cost
    })),

    state.cost,

    value => {
        state.cost = value;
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
        "__COSTS__",
        json.dumps(COSTS),
    ).replace(
        "__GROUPS__",
        json.dumps(groups),
    )

    save_interactive_figure(
        filename="contribution_explorer.html",

        title="Where does the economic value come from?",

        subtitle=(
            "Separate the contributions of belief "
            "estimation, learned immediate information "
            "value and nonmyopic planning."
        ),

        controls_html=controls_html,

        javascript=javascript,

        note=(
            "Positive values favor the candidate "
            "method. Horizontal intervals represent "
            "pointwise 95% paired bootstrap confidence "
            "intervals based on 10,000 resamples. "
            "Better belief compares Bayesian stopping "
            "under the two belief models. Learning "
            "compares learned myopic with Bayesian "
            "stopping. Planning compares fitted Q-learning "
            "with learned myopic stopping. These are "
            "conditional policy comparisons, not an "
            "additive causal decomposition."
        ),
    )

    intervals.to_csv(
        OUTPUT / "contribution_intervals.csv",
        index=False,
    )


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    experimental_efficiency()

    # Secondary figures remain available as functions for future use.

    print("\nPublication figures complete.")