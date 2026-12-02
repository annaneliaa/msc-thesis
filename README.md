# Symbolic Rule Mining for Alert Triage

Code for the experiments in the accompanying paper. The system mines symbolic
rules (contrast sets and decision-tree rules over alert-group attributes) that
describe benign behaviour, uses them as features for alert-group classifiers
and anomaly detectors, and monitors them for drift in deployment.

## Setup

Python 3.10 or newer.

```bash
pip install -e ".[dev]"
pytest
```

AlertBERT grouping additionally needs `graph-tool`, which is not installable
with pip (conda: `conda install -c conda-forge graph-tool`). DeepCASE is
installed as a pinned git dependency (see `pyproject.toml`).

## Data

Experiments use the public AIT Alert Data Set (AIT-ADS) and a second, private
SOC alert dataset (CSCAS) that is not distributed with this repository. The
private dataset's experiments are included for completeness and cannot be
re-run.

Place data under `data/` (git-ignored). Paths are defined in
`src/thesis/paths.py`.

## Layout

```
src/thesis/
├── preprocessing/    alert tokenization and ingestion
├── grouping/         alert grouping (time-window, AlertBERT, DeepCASE)
├── mining/           contrast-set, decision-tree and itemset miners
├── features/         base and symbolic feature schemas, dynamic schema
├── training/         classifier and anomaly-detector training
├── monitor/          drift monitor
├── baselines/        baseline models for both datasets
├── system_eval/      experiment implementations
├── scripts/          command-line entry points for the experiments
├── shell-scripts/    wrappers that run the experiments end to end
├── metrics/          evaluation metrics
├── visualization/    plotting helpers
└── notebooks/        analysis notebooks and figure scripts
configs/              base and grouping configuration
tests/                unit tests
```

## Reproducing the experiments

Each experiment has a wrapper in `src/thesis/shell-scripts/`:

| Directory | Contents |
|---|---|
| `baselines/` | classifier, anomaly and zero-shot baselines on both datasets |
| `mining_sweep/` | mining parameter sweeps |
| `system_eval/` | model comparison, temporal decay, rolling walk-forward |
| `paper/` | the remaining experiments reported in the paper |

Run a wrapper from the repository root, for example:

```bash
bash src/thesis/shell-scripts/paper/run_rule_precision_gate.sh
```

Results are written to `artifacts/` and `results/`. The notebooks in
`src/thesis/notebooks/` read those outputs and produce the paper's tables and
figures.

## Configuration

`configs/base.yaml` holds defaults, with `dev.yaml` and `prod.yaml` as
overrides. `configs/alertbert_training.yaml` configures AlertBERT training.

## External code

AlertBERT (alert embedding and grouping) is included as a git submodule in
`external/AlertBERT`; initialise it with `git submodule update --init`.
