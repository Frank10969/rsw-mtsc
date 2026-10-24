# rsw-mtsc

Code accompanying a Master's thesis on multivariate time series classification for resistance spot welding quality
inspection. The experiments are organised in three axes:

| Axis | Question | Entry point |
|---|---|---|
| 1 | Preprocessing: trimming and normalisation pipelines for MiniRocket | `axes.axis1_preprocessing.run_axis1` |
| 2 | Architecture scaling: model families over growing train sizes | `axes.axis2_architecture_scaling.run_axis2` |
| 3 | Heterogeneity: TabPFN on pooled, material-group and thickness-bin training bases | `axes.axis3_heterogeneity.run_axis3` |

The welding data is not part of this repository. All paths are read from a local `.env` file.

## Requirements

- Linux for the experiment runs (the run scripts record peak memory via the `resource` module). The tests also run on
  Windows.
- Python 3.11 and [uv](https://docs.astral.sh/uv/).
- An NVIDIA GPU with CUDA 12.8 for the GPU models. Without a GPU, use the `cpu` extra.
- Docker with the NVIDIA container toolkit for the TensorFlow models of axis 2 (`litemv`, `fcnn`).

## Installation

```bash
git clone https://github.com/Frank10969/rsw-mtsc.git
cd rsw-mtsc
uv sync --extra cu128            # or: uv sync --extra cpu
./build_docker.sh                # image rsw-mtsc:tf-25.02 for axis 2
```

Pass the same extra to every `uv run`, otherwise uv replaces the installed torch build. All commands below use
`cu128`.

Check the installation (no data and no `.env` needed):

```bash
uv run --extra cu128 pytest
```

## Data setup

```bash
cp .env.example .env
cp metadata_exclusions.example.toml metadata_exclusions.toml
```

Fill in `.env`:

| Variable | Content |
|---|---|
| `FACTORY_A_FILE`, `FACTORY_B_FILE` | Raw parquet file of each factory |
| `DATA_DIR` | Working folder for splits, subsamples, pools and feature caches |
| `METADATA_EXCLUSIONS_FILE` | Path to your `metadata_exclusions.toml` |
| `RESULTS_DIR` | Optional, results folder (default `src/results`) |

Check that everything is in place before the first real run:

```bash
uv run --extra cu128 pytest tests/setup --run-setup
```

The check names missing variables, paths, sections of the exclusion file, the GPU and the Docker image.

## Reproducing the experiments

Run the steps in this order. Each step reads the outputs of the earlier ones. Every entry point lists its options
with `--help`.

### Axis 1: preprocessing

```bash
uv run --extra cu128 python -m axes.axis1_preprocessing.run_axis1 --run-dir <axis1_run_dir> --train-size 100000
uv run --extra cu128 python -m axes.axis1_preprocessing.run_main_effects_plot <axis1_run_dir>
```

The first run also creates the frozen train/test split in `DATA_DIR`, which axes 2 and the reference baselines use.
A run restarts where it stopped. The second command writes `main_effects.png` into the run folder.

### Reference baselines

```bash
uv run --extra cu128 python -m axes.run_reference_baselines
```

Majority-class and point-majority baselines on the frozen test split.

### Axis 2: architecture scaling

```bash
uv run --extra cu128 python -m lib.splits.axis2.val_creation
uv run --extra cu128 python -m lib.splits.axis2.subsample_creation
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_axis2
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_summary
```

1. Validation set and nested training subsamples from the frozen split.
2. All models at all train sizes, one subprocess or container per cell, with timeout and resume.
3. Summary tables and figures in the run folder.

One model or train size only:

```bash
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_axis2 --models quant hybrid --train-sizes 10000
```

The XGBoost parameters of the hybrid model are fixed in the code. The grid search that produced them can be
repeated with:

```bash
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_xgb_meta_hpo
```

### Axis 3: heterogeneity

```bash
uv run --extra cu128 python -m lib.splits.axis3.create_pools
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_axis3 --run-dir <axis3_run_dir>
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_evaluation --run-dir <axis3_run_dir>
```

1. Pools, splits and heterogeneity levels from the factory files. `lib.splits.axis3.rebuild_splits` rebuilds splits
   and levels on existing pools.
2. TabPFN on all ten training bases. `--training-base dhi dm_ahss` runs a subset.
3. Pooled evaluation with paired bootstrap comparisons, written to `<axis3_run_dir>/pooled`.

Baselines on the same training bases, in their own run folder:

```bash
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_axis3 --estimator baseline_majority
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_axis3 --estimator baseline_point
```

## Outputs

| Step | Default location |
|---|---|
| Axis 1 | `<axis1_run_dir>` (metrics, predictions, `main_effects.png`) |
| Reference baselines | `<RESULTS_DIR>/axes/baselines/pooled` |
| Axis 2 | `<RESULTS_DIR>/axes/axis2/pooled` (one folder per train size and model, summary and figures) |
| Grid search | `<RESULTS_DIR>/axes/axis2/xgb_meta_hpo` |
| Axis 3 | `<RESULTS_DIR>/axes/axis3/heterogeneity_<date>` and its `pooled` folder |

## Repository layout

```text
src/
├── axes/<axis>/
│   ├── run_*.py   entry points
│   ├── core/      experiment code, including the axis 2 cell process
│   └── plots/     figures (axes 1 and 2)
├── lib/           data loading, splits, features, metrics, imbalance handling
└── models/        estimators (MiniRocket, QUANT, Hydra, LITEMV, FCNN, TabPFN, hybrid ensemble)
tests/
├── unit/          data-free tests with fakes
├── integration/   smoke runs on synthetic data
└── setup/         readiness checks, run with --run-setup
```

## Citation

See [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
