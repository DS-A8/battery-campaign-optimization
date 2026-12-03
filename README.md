# Learning When to Stop

### Belief estimation and reinforcement learning for resource-aware battery experimentation

[**Explore the interactive research website**](https://stateandaction.com/battery-optimization.html)

## Overview

How much experimental evidence is worth acquiring before making a technical decision?

This project investigates the application of statistical learning, stochastic optimal control and reinforcement learning to battery fast-charging development.

Building on Attia et al. (2020), sequential experimentation is formulated as a belief-state optimal-stopping and budgeted-allocation problem. The objective is to balance recommendation quality against experimental resource consumption.

## Key findings

Across 5,000 matched simulated campaigns, at an experimental cost of five lifetime-cycle equivalents per round:

- **40.3% reduction in economic objective** through improved statistical belief estimation under Bayesian myopic control.
- **53.9% reduction in experimental resources** using empirical stopping FQI relative to the original fixed-budget benchmark.
- **224/224 deterministic protocol lifetimes reproduced** from the reference simulator.
- **80/80 historical stage-level lifetime comparisons reproduced** across ten random seeds.

| Controller | Duration (days) | Economic objective |
|---|---:|---:|
| Original fixed budget | 16.00 | 58.67 |
| Empirical fixed budget | 16.00 | 40.42 |
| Empirical Bayesian myopic | 8.80 | 34.92 |
| Empirical learned myopic | 6.76 | 33.62 |
| Empirical stopping FQI | 7.37 | 33.43 |
| Empirical joint FQI | 8.43 | 33.57 |
| Empirical prior alone | 0.00 | 30.95 |

The results highlight the importance of learning statistical beliefs alongside optimizing experimental decisions. They also motivate the extension of sequential experimental control to campaign-initiation decisions.

## Methodology

The research combines:

1. Reproduction of the published battery simulator and closed-loop optimization algorithm.
2. Gaussian belief-state modeling and Bayesian inference.
3. Economic optimal stopping and knowledge-gradient control.
4. Finite-horizon fitted Q-iteration.
5. Joint experimental allocation and stopping.
6. Empirical prior estimation across simulated lifetime landscapes.

## Repository structure

| Directory | Description |
|---|---|
| `src/` | Simulation, Bayesian inference, experimental allocation, learning and evaluation |
| `tests/` | Unit tests and implementation verification |
| `results/` | Experimental configurations, aggregate results and statistical analysis |
| `website/` | Interactive research website and educational visualizations |

## Computational environment

The implementation uses Python 3.10, NumPy, SciPy, pandas, scikit-learn, Matplotlib and Plotly.

The website is built using Quarto.

A portable environment specification is provided in `environment-portable.yml`. The original environment configurations are retained for reference.

```bash
conda env create -f environment-portable.yml
conda activate battery-research
foreach ($test in Get-ChildItem tests/test_*.py) {
    Write-Host "`nRunning $($test.Name)" -ForegroundColor Cyan
    python $test.FullName

    if ($LASTEXITCODE -ne 0) {
        throw "Verification failed: $($test.Name)"
    }
}
```

To render the research website with Quarto installed:

```bash
quarto render website
```

## Experimental reproducibility

| Experiment | Campaigns | Starting seed |
|---|---:|---:|
| Stopping-policy training | 10,000 | 100000 |
| Stopping-policy development | 2,000 | 200000 |
| Initial stopping-policy evaluation | 5,000 | 300000 |
| Joint-policy training | 5,000 | 500000 |
| Joint-policy development | 2,000 | 600000 |
| Matched final joint evaluation | 5,000 | 700000 |
| Empirical prior calibration | 5,000 | 820000 |

Learned information-value features use 512 Monte Carlo samples. The Bayesian myopic comparator uses 4,096 samples.

Statistical comparisons use 10,000 paired campaign-level bootstrap resamples.

The repository preserves experimental configurations, aggregate results, confidence intervals and the empirical prior. Large training datasets, individual learned-policy outcomes and serialized regression models are generated locally.

The original battery simulator and reference implementation are available through the authors' research repository linked below.

## Research directions

- Transfer of learned statistical beliefs across battery systems.
- Adaptive per-cell stopping using partial degradation trajectories.
- Sequential acquisition of transferable experimental knowledge.
- Integration of laboratory expenditure and implementation costs into the economic objective.

## References

Attia, P. M., et al. (2020). Closed-loop optimization of fast-charging protocols for batteries with machine learning. *Nature*, 578, 397–402.

- [Publication](https://doi.org/10.1038/s41586-020-1994-5)
- [Original research repository](https://github.com/chueh-ermon/battery-fast-charging-optimization)
- [Battery lifetime prediction dataset](https://data.matr.io/1/)
- [Interactive project website](https://stateandaction.com/battery-optimization.html)
