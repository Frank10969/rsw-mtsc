# rsw-mtsc

Code accompanying a Master's thesis on multivariate time series classification for resistance spot welding quality
inspection.

## Setup

```bash
uv sync --extra cu128   # without a CUDA GPU: uv sync --extra cpu
cp .env.example .env    # then fill in the paths
```

Modules run with `uv run --extra cu128 python -m <module>` (or `--extra cpu`); without the extra, `uv run` replaces the
installed torch build.

## Environment

`.env.example` lists the variables:

- `FACTORY_A_FILE`
- `FACTORY_B_FILE`
- `DATA_DIR`
- `RESULTS_DIR` (optional, default `src/results`)
- `METADATA_EXCLUSIONS_FILE`

## Run order

Each step is a module run with `python -m`; `--help` lists its options.

1. `axes.axis1_preprocessing.run_axis1 --run-dir <run_dir> --train-size 100000`: axis 1 run over the trim x norm
   pipelines; creates the frozen train/test split if it is missing.
2. `axes.axis1_preprocessing.run_main_effects_plot <run_dir>`: main-effect plot of an axis 1 run.
3. `axes.run_reference_baselines`: majority and point-majority baselines on the frozen test split.
4. `lib.splits.axis2.val_creation`: external validation set of axis 2.
5. `lib.splits.axis2.subsample_creation`: nested training subsamples of axis 2.
6. `axes.axis2_architecture_scaling.run_xgb_meta_hpo`: grid search of the hybrid XGBoost metadata learner on the
   axis 2 validation set; `best_params.json` holds the values of `XGB_META_TUNED_PARAMS`.
7. `./build_docker.sh`: container image `rsw-mtsc:tf-25.02` for the TensorFlow models of axis 2.
8. `axes.axis2_architecture_scaling.run_axis2`: axis 2 cells, one subprocess per model and train size.
9. `axes.axis2_architecture_scaling.run_summary`: axis 2 tables and figures.
10. `lib.splits.axis3.create_pools`: axis 3 pools, splits and levels from the factory files.
11. `lib.splits.axis3.rebuild_splits`: rebuilds the axis 3 splits and levels on existing pools.
12. `axes.axis3_heterogeneity.run_axis3`: axis 3 training bases.
13. `axes.axis3_heterogeneity.run_evaluation`: pooled axis 3 evaluation.

`run_summary` reads only the current result names. Rename older result trees before summarizing them:

- `tabpfn3_icl` → `tabpfn_icl`
- `gap_*` → `generalization_gap_*`
- `base_pred_*` → `base_learner_pred_*`
- `hybrid_base_*.joblib` → `hybrid_base_learner_*.joblib`
- `comparison_f1_mcc_generalization_gap_effective_n*` → `comparison_f1_mcc_effective_n*`

## Layout

```text
src/
├── axes/<axis>/
│   ├── run_*.py   entry points
│   ├── core/      experiment modules, including the axis 2 cell process
│   └── plots/     figures (axes 1 and 2)
├── lib/           data, splits, features, metrics
└── models/        estimators
```

## Tests

```bash
uv run --extra cpu pytest                            # installation check, no data and no .env needed
uv run --extra cu128 pytest tests/setup --run-setup  # readiness before real runs
```

- `tests/unit/`: data-free tests with fakes.
- `tests/integration/`: smoke runs on synthetic data across several modules.
- `tests/setup/`: `.env` variables set, files and directories present, GPU visible, Docker image built; skipped
  without `--run-setup`.

## Citation

See [CITATION.cff](CITATION.cff).
