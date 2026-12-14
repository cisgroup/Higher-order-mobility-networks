# Higher-order mobility networks

Code and result files for the paper

> C. Zhang and J. Hackl, *Complex Pathways in Urban Transportation Systems: Higher-Order Network
> Analysis of Mobility Patterns* (submitted).

The package builds weighted and unweighted higher-order (de Bruijn) network models of orders one to
ten from vehicle trajectories on road networks, selects the memory order from the data, and evaluates
the models on four objectives: representation (betweenness centrality and PageRank against observed
node visitation), inference (order selection), prediction (next step), and transfer between
observation periods.

## Overview

**Higher-order networks.** A trip is recorded as the sequence of road-network nodes it passes. In a
network of order *k*, a node is a sequence of *k* consecutive road nodes and an edge is one further
step, so the next step of a trip depends on its last *k* nodes. Order one is the road network and
order two its line graph (Figure 1). A multi-order model combines the orders one to *K*: the first
steps of a trip, which have a shorter history, are described by the lower orders (Figure 2).

<p align="center">
  <img src="paper/figures/figure_1.png" alt="Construction of a higher-order network in three layers" height="330">
  &nbsp;&nbsp;&nbsp;
  <img src="paper/figures/figure_2.png" alt="A path across the layers of a multi-order network" height="330">
</p>
<p align="center"><em>Figure 1 (left): construction of a higher-order network. Figure 2 (right): multi-order network.</em></p>

**Datasets.** Eleven simulated datasets (Sioux Falls and ten MATSim scenarios) and four observed
datasets from traffic cameras (Jinan and three observation periods in Shenzhen).

<p align="center">
  <img src="paper/figures/figure_3.png" alt="Road networks of Sioux Falls and Shenzhen, and path length distributions" width="820">
</p>
<p align="center"><em>Figure 3: road networks with example trajectories (A, B) and path lengths of the simulated (C) and observed (D) datasets.</em></p>

**Experiments.** For each dataset, weighted and unweighted networks of orders one to ten are built
and evaluated on four objectives: representation, inference, prediction and transfer.

<p align="center">
  <img src="paper/figures/figure_4.png" alt="Experimental workflow: data, methodology and four objectives" width="820">
</p>
<p align="center"><em>Figure 4: experimental workflow.</em></p>

## Contents

```
configs/           experiment parameters and one file per dataset
src/hon_ans/       the package
  io/              trajectory and network readers, network metrics
  hon/             de Bruijn construction, order selection
  analysis/        node visitation, metrics, betweenness, PageRank, prediction
  experiments/     one module per experiment
  report/          tables and figures across datasets
scripts/
  analysis/        order selection (Bayesian, subsets), transfer and further analyses
  matsim/          extraction of node paths from a MATSim run
  validation/      checks of the betweenness implementation
tests/
results/           result files of the paper, one folder per dataset
paper/figures/     Figures 1 to 4 of the paper, shown above
```

## Install

```bash
conda env create -f environment.yml
conda activate hon-ans
pip install -e .
pytest
```

`pathpyG` is needed only for the likelihood-ratio order test. Betweenness on a GPU needs RAPIDS
cuGraph in a separate environment; see the comments in `environment.yml`.

## Datasets

Fifteen trajectory datasets. The trajectory files are not part of this repository. Each dataset
config in `configs/datasets/` names the two files it expects under `data/<dataset>/`: one node path
per line, and the road network.

| Dataset | Config | Source |
|---|---|---|
| Sioux Falls | `sioux_falls_100pct` | Sioux Falls ML benchmark, version 3.4 (MATSim) |
| Berlin, Dresden, Hannover, Kyoto, Leipzig, Stuttgart, Velbert | `matsim_<city>_10pct` | MATSim open scenarios, 10% population sample, <https://github.com/matsim-scenarios> |
| Kelheim, Lausitz, Vulkaneifel | `matsim_<city>_25pct` | MATSim open scenarios, 25% population sample |
| Jinan | `jinan` | Traffic camera trajectories, <https://doi.org/10.6084/m9.figshare.c.6676199> |
| Shenzhen I, II, III | `shenzhen_20201104`, `shenzhen_20210416`, `shenzhen_20210824` | Traffic camera trajectories, same collection |

The MATSim scenarios are run for 300 iterations and reduced to node paths with
`scripts/matsim/extract_trip_ngrams.py`.

## Run

```bash
hon-ans env                                   # hardware and library versions
hon-ans datasets                              # configured datasets, and whether their files exist
hon-ans run --dataset jinan                   # the default experiments on one dataset
hon-ans run --dataset jinan -e prediction     # one experiment
hon-ans run --dataset jinan -e betweenness_od # an optional experiment
scripts/run_all.sh                            # every dataset, sequentially
SMOKE=1 scripts/run_all.sh                    # 5,000 paths, order three: a few minutes
```

Each experiment writes `results/<dataset>/<experiment>.json` with its configuration, library
versions, machine class and runtime.

| Experiment | Computes | In the paper |
|---|---|---|
| `describe` | dataset statistics, network metrics, path lengths | Table 1, Figure 3 |
| `order` | likelihood-ratio test, AIC, BIC, size of each order | Table 3, node counts of Table 6 |
| `scripts/analysis/bayes_order.py` | Bayesian order selection | Tables 2 and 3 |
| `scripts/analysis/lrt_sample_size.py` | order selection on subsets of the trajectories | Supplementary Material |
| `betweenness_fo` | higher-order betweenness of the road-network nodes | Figures 5 and 6 |
| `betweenness_od` | the same with origin-destination demand | Figures 5 and 6 |
| `pagerank` | higher-order PageRank | Figures 5 and 6 |
| `prediction` | next-step loss and accuracy on held-out trajectories | Table 4, Figure 8 |
| `scripts/analysis/demand_swap.py` | networks of one day with the demand of another | Table 5, Figure 9 |
| `scripts/analysis/cross_day_prediction.py` | next-step prediction across days | Section 6.4 |

Runtimes are recorded by the experiments themselves (Table 6). The Bayesian order selection uses the
code of Petrovic and Scholtes (2022), fetched by `scripts/analysis/fetch_bayes_code.sh`.

Exact betweenness on a MATSim dataset takes 7 to 24 hours on 32 cores. It is a sum over origins and
can be split into parts that are added afterwards:

```bash
hon-ans run -d matsim_leipzig_10pct -e betweenness_fo_shard --bc-shard 1/16   # ... to 16/16
hon-ans run -d matsim_leipzig_10pct -e betweenness_fo_merge
```

## Terms

The paper says *weighted* and *unweighted* networks and *datasets*. The code and the result files
use `attributed` and `non_attributed` for the two network variants and `corpus` for a dataset.

## License

Code: MIT, see `LICENSE`. Result files in `results/`: Creative Commons Attribution 4.0 International
(CC BY 4.0), see `results/LICENSE`.

## Citation

See `CITATION.cff`.
