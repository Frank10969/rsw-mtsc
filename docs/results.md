# Committed results and figure exporters

Each axis stores its aggregated outputs under `src/results/<axis>/`. Inside each axis folder, `data/` holds one CSV file per figure with the plotted values, `figures/` holds the rendered PNG files, and `tables/` holds result tables as CSV files where present. The `run_figures` commands in [README.md](../README.md#quick-start-without-data) render every committed figure from its CSV file without production data or a `.env` file.

## Committed artifacts per axis

### Axis 1

[src/results/axis1/](../src/results/axis1/) holds the figure CSVs and rendered PNGs `primary_metrics`, `generalization_gap`, `confusion_matrices`, `attribution_mean_occlusion` and `normalization_force`.

The Burnt Spot curve overlay `attribution_curves_burnt_spot` ships with its exporter and renderer. Because it requires real test arrays from `run_attribution`, no synthetic CSV or PNG file is checked in.

### Axis 2

[src/results/axis2/](../src/results/axis2/) holds the figure CSVs and rendered PNGs `a2_training_size_metrics`, `a2_class_recall`, `a2_generalization_train_test`, `a2_prior_correction_matrix` and `a2_tabpfn_feature_subsets`.

The `tables/` subfolder holds six CSV tables. `a2_compute_time` records training and prediction runtimes in minutes per model and training size, including `quant` at `1000000`. `a2_critical_error_1m` includes `recall_factory_a` and `recall_factory_b`, which the exporter takes from `a2_factory_metrics_1m` through `--factory-table` with `--factory-a A --factory-b B`. `a2_factory_metrics_1m` holds test welds, Critical Error cases, Balanced Accuracy and Critical Error recall per architecture for Factory A, Factory B and `total`, written by `run_factory_metrics`. `a2_hybrid_base_model` compares the hybrid ensemble against metadata-only XGBoost from `base_learner_pred_xgboost_meta`. `axes.axis2_architecture_scaling.run_group_shapley` writes `a2_group_shapley_coalitions`, the Balanced Accuracy of all 16 coalitions of the feature groups per model and training size, and `a2_group_shapley`, the exact group Shapley contributions computed from them.

### Axis 3

[src/results/axis3/](../src/results/axis3/) holds the figure CSVs and rendered PNGs `metric_comparison_levels`, `confusion_matrices_levels`, `generalization_gap_levels`, `material_groups`, `metadata_ablation`, `context_scaling` and `context_scaling_no_ce`.

The `tables/` subfolder holds `critical_error_argmax` and `factory_levels`, written by `axes.axis3_heterogeneity.run_factory_metrics`.

## Exporting figure data from custom runs

After your own experiment runs, run the exporter of the matching axis with `uv run --extra cu128 python -m <module> --run-dir <run_dir>` to write updated figure and table CSV files from a run folder. Each exporter accepts axis-specific flags for auxiliary inputs:

- `axes.axis1_preprocessing.export_figure_data` accepts `--xai-dir` for `attribution_mean_occlusion`, `normalization_force` and `attribution_curves_burnt_spot`.
- `axes.axis2_architecture_scaling.export_figure_data` accepts `--probe-run-dir`, `--factory-table`, `--factory-a`, `--factory-b`, `--prior-cells-dir` and `--tabpfn-subsets-dir`.
- `axes.axis3_heterogeneity.export_figure_data` accepts `--baseline-run-dir`, `--ablation-run-dir`, `--context-scaling-points`, `--no-ce-run-dir` and `--no-ce-context-scaling-points`.
  The catch22 ablation run produces the input of `--ablation-run-dir`. Run `run_axis3 --feature-space catch22 --run-dir <ablation_run_dir>` and then `run_evaluation --run-dir <ablation_run_dir> --reference-dir <axis3_run_dir>`, which writes the paired run comparison into `<ablation_run_dir>/pooled/run_comparison`.

Pass `--help` to any exporter to list all supported options. By default, the exporters write into `src/results/<axis>/`.
