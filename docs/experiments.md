# Experiment parameters and outputs

This reference documents the default parameters, output folders and code layout for the commands listed in [README.md](../README.md#reproducing-the-experiments). Every command that accepts CLI flags prints its full option list with `--help`.

## Axis 1 preprocessing

- `axes.axis1_preprocessing.run_axis1` fits MiniRocket across the 8 `trim x norm` pipelines and 5 seeds from `42` to `46`. On the first run, it also creates the frozen 80/20 split in `DATA_DIR`, which axis 2 and the reference baselines reuse. Rerunning with the same `--run-dir` skips the pipelines that already finished all seeds.
- `axes.axis1_preprocessing.run_attribution` runs the standalone attribution and normalization step. It fits the seed 42 N2 MiniRocket models `pad_global_z` and `main_global_z` directly, then runs 25-step non-overlapping window Occlusion and multivariate LIME with `--n-perturbations 1000` on up to `200` correctly classified test welds per quality class. It writes the attributions together with channel-wise N1 to N4 quartiles and separation ratios to `<axis1_run_dir>/xai`.

## Reference baselines

- `axes.run_reference_baselines` evaluates the majority-class and point-majority reference baselines on the frozen test split created by axis 1.

## Axis 2 architecture scaling

- `lib.splits.axis2.val_creation` and `lib.splits.axis2.subsample_creation` create the external validation set and the nested training subsamples from the frozen training split.
- `axes.axis2_architecture_scaling.run_axis2` evaluates all six models and both reference baselines at the three training sizes `10000`, `100000` and `1000000`. Each model and training-size cell runs in its own subprocess or Docker container with a per-cell timeout and resume support.
- The `litemv` point at `1000000` comes from a separate probe run, because the main run stops that cell at the 24-hour cell timeout. The probe sets `MIXED_PRECISION_POLICY = "mixed_bfloat16"` and `USE_XLA = True` in `src/models/litemv/config.py` and the early-stopping threshold `EARLY_STOPPING_MIN_DELTA = 3e-4` in `src/lib/constants.py`, which `fcnn` shares, so restore both files after the probe. It then runs `run_axis2 --models litemv --train-sizes 1000000 --run-dir <probe_run_dir> --timeout <seconds>`, with a timeout above the 4,910 minutes the cell trained and the run folder under `RESULTS_DIR`. The axis 2 exporter reads the finished cell through `--probe-run-dir <probe_run_dir>`.
- `axes.axis2_architecture_scaling.run_summary` writes the aggregated summary tables and figures into the run folder.
- `axes.axis2_architecture_scaling.run_factory_metrics` scores `tabpfn_icl`, `hybrid`, `litemv`, `quant` and `fcnn` at `1000000` on the test welds of Factory A, Factory B and all test welds. It uses the same post-hoc-corrected or raw predictions as the effective metrics of the run, stops if the total row misses the effective Balanced Accuracy stored with the cell, and writes Critical Error cases, Balanced Accuracy and Critical Error recall to `a2_factory_metrics_1m.csv`. Pass `--probe-run-dir` to take finished cells such as `litemv` from a probe run.
- `axes.axis2_architecture_scaling.run_prior_correction` fits default-parameter `xgboost_unweighted` and `xgboost_balanced` on the tabular TabPFN feature space, or reads existing cells via `--xgb-cells-dir`. It reverses balanced prior shift on saved `tabpfn_icl` probabilities, applies empirical prior shift to `xgboost_unweighted`, and writes `tabpfn_prior_states.csv` and `a2_prior_correction_matrix.csv`.
- `axes.axis2_architecture_scaling.run_tabpfn_subsets` refits `tabpfn_icl` on the five feature subsets `metadata_only`, `catch22_only`, `all`, `point_only` and `without_point` across all three training sizes and writes `a2_tabpfn_feature_subsets.csv`.
- `axes.axis2_architecture_scaling.run_group_shapley` evaluates all 16 coalitions of the feature groups `process`, `sheet`, `point` and `time_series` for `tabpfn_icl` and `hybrid` at all three training sizes with seed `42`. The empty coalition gets the Balanced Accuracy `0.25` without a fit. TabPFN is refitted on the columns of each non-empty coalition, with the 66 catch22 features as the time series group. For the hybrid ensemble, each group outside the coalition is permuted across test welds without refitting: the stored Hydra and QUANT votes are reordered together, and the fitted XGBoost learner predicts again on the permuted metadata. The step writes the coalition values to `a2_group_shapley_coalitions.csv` and the exact Shapley contributions to Balanced Accuracy minus `0.25` to `a2_group_shapley.csv`.
- `axes.axis2_architecture_scaling.run_xgb_meta_hpo` repeats the grid search that produced the fixed XGBoost hyperparameters of the hybrid ensemble.

## Axis 3 heterogeneity

- `lib.splits.axis3.create_pools` builds the pools, the splits and the heterogeneity levels `D-LO`, `D-M` and `D-HI` from the factory files and takes no CLI flags. To rebuild splits and levels on existing pools, run `lib.splits.axis3.rebuild_splits`.
- `axes.axis3_heterogeneity.run_axis3` fits TabPFN across all ten training bases. Pass `--training-base dhi dm_ahss` to run a subset, or `--drop-class "Critical Error"` for the three-class variant. Pass `--predict-train` to predict the training split as well, which the generalization gap needs. Both `--drop-class` and `--predict-train` work with TabPFN only. Passing `--estimator baseline_majority` or `--estimator baseline_point` evaluates the reference baselines on the same training bases in separate run folders.
- `axes.axis3_heterogeneity.run_evaluation` computes pooled evaluation tables with paired bootstrap comparisons and writes them to `<run_dir>/pooled`. Run it on each TabPFN run folder, including a three-class run passed to `--no-ce-run-dir`, and on the `baseline_point` run folder, whose pooled tables the exporter reads through `--baseline-run-dir`.
- `axes.axis3_heterogeneity.run_factory_metrics` reads the test predictions of a four-class run and takes the factory from the `a:` or `b:` prefix of `sample_id`. For each factory and level, it writes the test welds, the Critical Error cases and the Balanced Accuracy to `factory_levels.csv` in `<run_dir>/pooled` or in the folder given by `--out-dir`.
- `axes.axis3_heterogeneity.run_context_scaling` evaluates stratified draws across the five doubling context sizes `50000`, `100000`, `200000`, `400000` and `800000` and the three seeds `40`, `42` and `44`, with per-class minimum floors of `5` welds at `50000` and `10` otherwise. It aggregates directly into `context_scaling_points.csv` and accepts `--drop-class "Critical Error"` for the three-class `context_scaling_no_ce` run.

## Default output folders

Axis 1 and `axes.axis3_heterogeneity.run_factory_metrics` require `--run-dir`. The split steps `val_creation`, `subsample_creation`, `create_pools` and `rebuild_splits` write to `DATA_DIR`. The other steps write to default folders under `RESULTS_DIR` unless you pass `--run-dir`, `--output-dir` or `--out-dir`. An axis 2 run folder must lie under `RESULTS_DIR`, because the Docker cells reach it through the mounted results folder.

| Step | Default folder |
|---|---|
| Axis 1 | `<axis1_run_dir>` for metrics and predictions, `<axis1_run_dir>/xai` for attributions and quartiles |
| Reference baselines | `<RESULTS_DIR>/axes/baselines/pooled` |
| Axis 2 | `<RESULTS_DIR>/axes/axis2/pooled`, with one subfolder per training size and model plus summary tables and figures |
| Axis 2 factory metrics | `<RESULTS_DIR>/axes/axis2/factory_metrics` |
| Axis 2 prior correction | `<RESULTS_DIR>/axes/axis2/prior_correction` |
| Axis 2 TabPFN subsets | `<RESULTS_DIR>/axes/axis2/tabpfn_subsets` |
| Axis 2 group Shapley | `<RESULTS_DIR>/axes/axis2/group_shapley` |
| Grid search | `<RESULTS_DIR>/axes/axis2/xgb_meta_hpo` |
| Axis 3 | `<RESULTS_DIR>/axes/axis3/heterogeneity_<date>` and its `pooled` subfolder |
| Axis 3 factory metrics | `pooled` subfolder of the run passed to `--run-dir` |
| Axis 3 without Critical Error | `<RESULTS_DIR>/axes/axis3/heterogeneity_no_ce_<date>` |
| Axis 3 reference baselines | `<RESULTS_DIR>/axes/axis3/heterogeneity_baseline_majority_<date>` and `heterogeneity_baseline_point_<date>` |
| Axis 3 context scaling | `<RESULTS_DIR>/axes/axis3/context_scaling_<date>` or `context_scaling_no_ce_<date>` |

## Code and test structure

- [research_design.drawio](research_design.drawio) holds the editable methodology overview diagram.
- Inside `src/axes/<axis>/`, `run_*.py` modules are the CLI entry points, `export_figure_data.py` exports figure and table CSVs from run folders, `core/` holds experiment code including the axis 2 cell process, and `plots/` renders figures.
- Under `tests/`, `unit/` holds data-free tests with fakes, `integration/` runs smoke tests on synthetic data, and `setup/` holds installation checks covering Python, package versions, imports and model construction together with readiness checks enabled by `--run-setup`.
