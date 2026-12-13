# rsw-mtsc

Code accompanying a Master's thesis on multivariate time series classification for resistance spot welding quality inspection. The experiments are organized in three axes:

| Axis | Question | Entry point |
|---|---|---|
| 1 | Preprocessing: trimming and normalization pipelines for MiniRocket | `axes.axis1_preprocessing.run_axis1` |
| 2 | Architecture scaling: model families over growing train sizes | `axes.axis2_architecture_scaling.run_axis2` |
| 3 | Heterogeneity: TabPFN on pooled, material-group and thickness-bin training bases | `axes.axis3_heterogeneity.run_axis3` |

![Research design overview](docs/research_design.png)

The welding data is not part of this repository. All paths are read from a local `.env` file.

## Requirements

- Linux or Windows for running the full unit and integration test suite. Peak memory tracking in `run_*.py` falls back to `psutil` when the POSIX `resource` module is unavailable. Full-scale experiment runs target Linux.
- Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).
- An NVIDIA GPU with CUDA 12.8 for the GPU models. Without a GPU, use the `cpu` extra.
- Docker with the NVIDIA Container Toolkit for the TensorFlow models of axis 2 (`litemv`, `fcnn`).

## Installation

```bash
git clone https://github.com/Frank10969/rsw-mtsc.git
cd rsw-mtsc
uv sync --extra cu128            # or: uv sync --extra cpu
./build_docker.sh                # image rsw-mtsc:tf-25.02 for axis 2
```

Pass the same extra to every `uv run`, otherwise uv replaces the installed torch build. All commands below use `cu128`.

Check the installation without data or `.env`; the first tests check Python, package versions, imports and model construction:

```bash
uv run --extra cu128 pytest
uv run --locked --extra cpu pytest    # on a machine without a GPU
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
| `RESULTS_DIR` | Optional results folder, defaults to `src/results` |

Check that everything is in place before the first real run:

```bash
uv run --extra cu128 pytest tests/setup --run-setup
```

The check names missing variables, unreadable paths, a faulty exclusion file, missing columns in the factory files, missing TabPFN weights, no GPU and a missing Docker image or stopped Docker daemon. It also trains `litemv` and `fcnn` for one epoch in the Docker image. `DATA_DIR` and `RESULTS_DIR` need not exist, but they must be writable or creatable.

TabPFN downloads its weights on the first `fit` after a one-time license acceptance in the browser that opens, or with `TABPFN_TOKEN` set to your API key in a shell without a browser. `TABPFN_MODEL_CACHE_DIR` sets the download folder.

## Input data schema

The pipeline expects two raw parquet files, `FACTORY_A_FILE` and `FACTORY_B_FILE`, sharing a common schema across `Factory A` and `Factory B`. On load, rows are filtered to steel welds without pre-impulse (`preimpulse == False` and at least one positive `material_type_*` steel column), non-null labels, complete metadata and signals, and excluding `Location/Offset` and `Not Evaluable` in `Factory A`. Pooling concatenates `Factory B` before `Factory A`, keeps only columns present in both files, sets `factory` to `"A"` or `"B"`, and assigns stable `sample_id` keys `"a:<row>"` or `"b:<row>"` from the raw row position.

- **Sensor channels and sequence lengths.** Each weld stores three unnormalized time series channels: `displacement` in mm, `force` in kN and `resistance` in micro-ohm. Stored tensors have shape `(n_cases, 3, 800)` in `float32`. Both `displacement` and `force` span `800` timesteps across three welding phases (`PRE [0, 100)`, `MAIN [100, 650)`, `POST [650, 800)`), while `resistance` covers `550` timesteps in `MAIN` and is zero-padded by `100` leading and `150` trailing zeros.
- **Quality classes.** The target column `defect_group` holds four harmonized classes: `OK`, `Surface Defect`, `Burnt Spot` and `Critical Error`, merging `Open/Loose/Small Nugget` and `No/Adhesive Bond` into `Critical Error`. The column `defect_class` holds the fine-grained defect label, merging `Burn-through` into `Burnt Spot` and `Surface Melting` into `Deep Electrode Indentation`, and is excluded from features.
- **Metadata categories.** Tabular metadata consists of scalar non-datetime columns covering sheet material indicators (`material_type_*`, mapped to `phs`, `ahss` and `conv_steel` in axis 3), total stack thickness (`total_thickness` in mm, median-binned into `t1` and `t2` in axis 3), weld point identifier (`point`), and welding/electrode process parameters and scalar curve summaries.
- **Metadata exclusion contract.** `METADATA_EXCLUSIONS_FILE` points to a TOML file read with `tomllib`, see [metadata_exclusions.example.toml](metadata_exclusions.example.toml):

```toml
[metadata]
columns = ["defect_class", "timestamp"]   # exact column names excluded everywhere
keywords = ["station"]                    # case-insensitive substrings excluded everywhere

[axis2]
columns = []                              # extra exact columns excluded in axes 2 and 3
```

In addition to the TOML rules, the pipeline always excludes `ALWAYS_EXCLUDED_COLUMNS` (`defect_group`, `defect_class`, `sample_id`, `factory`), the target column, the channel columns, array-valued columns and datetime columns.

## Reproducing the experiments

Run the steps in this order. Each step reads the outputs of the earlier ones. Every entry point lists its options with `--help`.

### Axis 1: preprocessing

```bash
uv run --extra cu128 python -m axes.axis1_preprocessing.run_axis1 --run-dir <axis1_run_dir> --train-size 100000
uv run --extra cu128 python -m axes.axis1_preprocessing.run_attribution --run-dir <axis1_run_dir>
```

1. Fits MiniRocket across the 8 `trim x norm` pipelines and 5 seeds (`42` to `46`). The first run also creates the frozen 80/20 split in `DATA_DIR`, which axis 2 and the reference baselines use. A run restarts where it stopped.
2. Standalone attribution and normalization step (`run_attribution`): fits the Seed-42 N2 MiniRocket models (`pad_global_z` and `main_global_z`) directly, runs 25-step non-overlapping window Occlusion and multivariate LIME (`n_perturbations=1000`, up to `200` correctly classified test welds per class), and writes channel-wise N1 through N4 quartiles and separation ratios to `<axis1_run_dir>/xai`.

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
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_prior_correction
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_tabpfn_subsets
```

1. Validation set and nested training subsamples from the frozen split.
2. All six models and the two baselines at all three train sizes (`10000`, `100000`, `1000000`), one subprocess or container per cell, with timeout and resume.
3. Summary tables and figures in the run folder.
4. Prior-correction analysis (`run_prior_correction`): fits default-parameter `xgboost_unweighted` and `xgboost_balanced` on the tabular TabPFN feature space, or reads `--xgb-cells-dir`, reverses balanced prior shift on saved `tabpfn_icl` probabilities, applies empirical prior shift to `xgboost_unweighted`, and writes `tabpfn_prior_states.csv` and `a2_prior_correction_matrix.csv`.
5. TabPFN five-subset feature ablation (`run_tabpfn_subsets`): refits `tabpfn_icl` on `metadata_only`, `catch22_only`, `all`, `point_only` and `without_point` across the three train sizes and writes `a2_tabpfn_feature_subsets.csv`.

One model or train size only:

```bash
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_axis2 --models quant hybrid --train-sizes 10000
```

The XGBoost parameters of the hybrid model are fixed in the code. The grid search that produced them can be repeated with:

```bash
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_xgb_meta_hpo
```

### Axis 3: heterogeneity

```bash
uv run --extra cu128 python -m lib.splits.axis3.create_pools
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_axis3 --run-dir <axis3_run_dir>
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_evaluation --run-dir <axis3_run_dir>
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_context_scaling --main-run-dir <axis3_run_dir>
```

1. Pools, splits and heterogeneity levels (`D-LO`, `D-M`, `D-HI`) from the factory files. `lib.splits.axis3.rebuild_splits` rebuilds splits and levels on existing pools.
2. TabPFN on all ten training bases. `--training-base dhi dm_ahss` runs a subset; `--drop-class "Critical Error"` runs the three-class variant.
3. Pooled evaluation with paired bootstrap comparisons, written to `<axis3_run_dir>/pooled`.
4. Context scaling (`run_context_scaling`): evaluates stratified draws across the five doubling context sizes (`50000`, `100000`, `200000`, `400000`, `800000`) and three seeds (`40`, `42`, `44`) with per-class minimum floors (`5` at `50000`, `10` otherwise), aggregates directly into `context_scaling_points.csv`, and accepts `--drop-class "Critical Error"` for the three-class `context_scaling_no_ce` run.

Baselines on the same training bases, in their own run folder:

```bash
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_axis3 --estimator baseline_majority
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_axis3 --estimator baseline_point
```

## Results and figures

The figures and tables of the results chapter are stored per axis in `src/results/<axis>/`: `data/` holds one CSV per figure with the plotted values, `figures/` the rendered PNG files and `tables/` the tables as CSV. Rendering needs neither data nor a `.env` file:

```bash
uv run --extra cu128 python -m axes.axis1_preprocessing.run_figures
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_figures
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_figures
```

Committed artifacts per axis:

- **Axis 1 (`src/results/axis1/`).** `primary_metrics`, `generalization_gap`, `confusion_matrices`, `attribution_mean_occlusion` and `normalization_force`. The Burnt Spot curve overlay `attribution_curves_burnt_spot` ships with exporter, renderer and tests, and requires real test arrays from `run_attribution`, so no synthetic CSV or PNG is checked in.
- **Axis 2 (`src/results/axis2/`).** Figures `a2_training_size_metrics`, `a2_class_recall`, `a2_generalization_train_test`, `a2_prior_correction_matrix` and `a2_tabpfn_feature_subsets`, plus tables `a2_compute_time` including `QUANT@1M`, `a2_critical_error_1m` with `recall_factory_a` and `recall_factory_b`, and `a2_hybrid_base_model` comparing Hybrid-Ensemble and metadata-only XGBoost from `base_learner_pred_xgboost_meta`.
- **Axis 3 (`src/results/axis3/`).** Figures `metric_comparison_levels`, `confusion_matrices_levels`, `generalization_gap_levels`, `material_groups`, `metadata_ablation`, `context_scaling` and `context_scaling_no_ce`, plus table `critical_error_argmax`.

After your own runs, `export_figure_data --run-dir <run_dir>` in the same packages writes the CSV files from a run folder:

- Axis 1 accepts `--xai-dir` for `attribution_mean_occlusion`, `normalization_force` and `attribution_curves_burnt_spot`.
- Axis 2 accepts `--probe-run-dir`, `--factory-table`, `--factory-a`, `--factory-b`, `--prior-cells-dir` and `--tabpfn-subsets-dir`.
- Axis 3 accepts `--baseline-run-dir`, `--ablation-run-dir`, `--context-scaling-points`, `--no-ce-run-dir` and `--no-ce-context-scaling-points`.

`--help` lists all options for each exporter.

## Outputs

| Step | Default location |
|---|---|
| Axis 1 | `<axis1_run_dir>` (metrics, predictions) and `<axis1_run_dir>/xai` (attributions, quartiles) |
| Reference baselines | `<RESULTS_DIR>/axes/baselines/pooled` |
| Axis 2 | `<RESULTS_DIR>/axes/axis2/pooled` (one folder per train size and model, summary and figures) |
| Axis 2 prior correction | `<RESULTS_DIR>/axes/axis2/prior_correction` |
| Axis 2 TabPFN subsets | `<RESULTS_DIR>/axes/axis2/tabpfn_subsets` |
| Grid search | `<RESULTS_DIR>/axes/axis2/xgb_meta_hpo` |
| Axis 3 | `<RESULTS_DIR>/axes/axis3/heterogeneity_<date>` and its `pooled` folder |
| Axis 3 context scaling | `<RESULTS_DIR>/axes/axis3/context_scaling_<date>` or `context_scaling_no_ce_<date>` |

## Repository layout

```text
docs/
├── research_design.drawio   editable methodology overview diagram
└── research_design.png      high-DPI methodology overview rendered for README
src/
├── axes/<axis>/
│   ├── run_*.py             entry points
│   ├── export_figure_data.py
│   ├── core/                experiment code, including the axis 2 cell process
│   └── plots/               figures
├── lib/                     data loading, splits, features, metrics, imbalance handling, xai, visualization
├── models/                  estimators (MiniRocket, QUANT, Hydra, LITEMV, FCNN, TabPFN, hybrid ensemble)
└── results/<axis>/          committed figure CSVs, rendered PNGs and table CSVs
tests/
├── unit/                    data-free tests with fakes
├── integration/             smoke runs on synthetic data
└── setup/                   installation checks; readiness checks run with --run-setup
```

## Citation

[CITATION.cff](CITATION.cff)

## License

MIT, see [LICENSE](LICENSE), except for two files under GPL-3.0-only.

- `src/models/hydra/monster_ridge.py` and `src/models/quant/pasting.py` adapt GPL-3.0 code from [angus924/aaltd2024](https://github.com/angus924/aaltd2024) and stay under GPL-3.0-only, see [LICENSES/GPL-3.0-only.txt](LICENSES/GPL-3.0-only.txt). Distributed together with these two files, the package as a whole falls under GPL-3.0.
- The dependency [pycatch22](https://github.com/DynamicsAndNeuralSystems/pycatch22) comes under GPL-3.0.
- `src/models/hydra/gpu_hydra.py` and `src/models/quant/gpu_quant.py` adapt BSD-3-Clause code from [aeon](https://github.com/aeon-toolkit/aeon), see [LICENSES/aeon-BSD-3-Clause.txt](LICENSES/aeon-BSD-3-Clause.txt).
- The Docker image builds on the [NVIDIA TensorFlow container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tensorflow), which comes under NVIDIA's own license terms.
- The [TabPFN-3 weights](https://huggingface.co/Prior-Labs/tabpfn_3) come under the TABPFN-3 License v1.0 of Prior Labs, which allows non-commercial and non-production use only.
