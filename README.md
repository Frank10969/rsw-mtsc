# rsw-mtsc

This repository holds the code and the aggregated result tables of the Master's thesis "Generalization and scalability of multivariate time series classifiers for resistance spot welding". The thesis is written in German under the title "Generalisierung und Skalierbarkeit multivariater Zeitreihenklassifikatoren für das Widerstandspunktschweißen" and was submitted at Humboldt-Universität zu Berlin, Institut für Informatik. The tag `v1.0.0` marks the state at submission on 14 December 2026.

The experiments classify weld defects from multivariate process signals and fall into three axes.

| Axis | Question | Entry point |
|---|---|---|
| 1 | Preprocessing: trimming and normalization pipelines for MiniRocket | `axes.axis1_preprocessing.run_axis1` |
| 2 | Architecture scaling: model families over growing training sizes | `axes.axis2_architecture_scaling.run_axis2` |
| 3 | Heterogeneity: TabPFN on pooled, material-group and thickness-bin training bases | `axes.axis3_heterogeneity.run_axis3` |

![Research design overview](docs/research_design.png)

The production welding data and the trained models are confidential and not part of this repository. Without production data and without a `.env` file, the `pytest` suite runs and the figures render from the committed CSV files.

## Quick start without data

Install the environment with [uv](https://docs.astral.sh/uv/), run the data-free test suite and render every committed figure from `src/results/<axis>/data/`. The `cpu` extra needs no GPU:

```bash
git clone https://github.com/Frank10969/rsw-mtsc.git
cd rsw-mtsc
uv sync --locked --extra cpu
uv run --locked --extra cpu pytest
uv run --locked --extra cpu python -m axes.axis1_preprocessing.run_figures
uv run --locked --extra cpu python -m axes.axis2_architecture_scaling.run_figures
uv run --locked --extra cpu python -m axes.axis3_heterogeneity.run_figures
```

## Requirements and installation

The unit and integration tests run on Linux or Windows. On Windows, the peak memory readings in `src/axes/system_info.py` fall back to `psutil` because the POSIX module `resource` is missing. Full-scale experiments target Linux. The project needs Python 3.11 or 3.12, and `uv` installs the versions locked in `uv.lock`. GPU models need an NVIDIA GPU with CUDA 12.8, and on a machine without a GPU the `cpu` extra replaces `cu128`.

The TensorFlow models `litemv` and `fcnn` of axis 2 need Docker with the NVIDIA Container Toolkit. `./build_docker.sh` builds the image `rsw-mtsc:tf-25.02` from the NVIDIA TensorFlow container 25.02. The published runs used an AMD Ryzen 9 9950X with 16 cores, 64 GB RAM and an NVIDIA RTX PRO 6000 Blackwell with 96 GB VRAM. [src/results/axis2/tables/a2_compute_time.csv](src/results/axis2/tables/a2_compute_time.csv) records the runtimes of axis 2.

For the experiments, install the `cu128` extra, check the installation with the test suite and build the image:

```bash
uv sync --locked --extra cu128
uv run --extra cu128 pytest
./build_docker.sh
```

Pass the same extra to every `uv run`, or `uv` replaces the installed torch build. All commands below use `cu128`.

## Data setup

```bash
cp .env.example .env
cp metadata_exclusions.example.toml metadata_exclusions.toml
uv run --extra cu128 pytest tests/setup --run-setup   # after filling in .env
```

Copy both templates, fill in `.env` and run the readiness check above before the first experiment. [docs/data-schema.md](docs/data-schema.md) lists the `.env` variables, readiness checks, input parquet schema, filtering rules, quality classes and metadata exclusions. TabPFN downloads its weights on the first `fit` after a one-time license acceptance in the browser that opens, or with `TABPFN_TOKEN` set to your API key in a shell without a browser. `TABPFN_MODEL_CACHE_DIR` sets the download folder.

## Reproducing the experiments

Run the steps in order because later steps read the outputs of earlier ones. Commands that accept CLI flags list them with `--help`, and [docs/experiments.md](docs/experiments.md) documents the main step parameters and the default output folders.

### Axis 1 preprocessing and reference baselines

```bash
uv run --extra cu128 python -m axes.axis1_preprocessing.run_axis1 --run-dir <axis1_run_dir> --train-size 100000
uv run --extra cu128 python -m axes.axis1_preprocessing.run_attribution --run-dir <axis1_run_dir>
uv run --extra cu128 python -m axes.run_reference_baselines
```

`run_axis1` creates the frozen split in `DATA_DIR` when absent, fits MiniRocket across all trimming and normalization pipelines with resume support and writes the run to `<axis1_run_dir>`. From that run folder, `run_attribution` writes Occlusion and LIME attributions together with channel-wise normalization statistics to `<axis1_run_dir>/xai`. On the same frozen test split, `run_reference_baselines` evaluates the majority-class and point-majority reference baselines.

### Axis 2 architecture scaling

```bash
uv run --extra cu128 python -m lib.splits.axis2.val_creation
uv run --extra cu128 python -m lib.splits.axis2.subsample_creation
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_axis2
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_summary
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_factory_metrics
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_prior_correction
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_tabpfn_subsets
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_group_shapley
```

```bash
# optional: selected models or training sizes, and hybrid XGBoost grid search
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_axis2 --models quant hybrid --train-sizes 10000
uv run --extra cu128 python -m axes.axis2_architecture_scaling.run_xgb_meta_hpo
```

`val_creation` draws the external validation set from the frozen training split. From the remaining training welds, `subsample_creation` builds nested training subsamples. `run_axis2` trains all six models and both reference baselines at all three training sizes. Each model and training-size cell runs in its own subprocess or Docker container with a timeout and resume support, and `--models` and `--train-sizes` narrow a run. Once cells complete, `run_summary` writes summary tables and run-level figures into the run folder. `run_factory_metrics` scores `tabpfn_icl`, `hybrid`, `litemv`, `quant` and `fcnn` at `1000000` on Factory A, Factory B and all test welds. On the tabular TabPFN feature space, `run_prior_correction` compares TabPFN prior reversal against default XGBoost. `run_tabpfn_subsets` refits `tabpfn_icl` on five feature subsets across all three training sizes. `run_group_shapley` computes exact group Shapley values of `tabpfn_icl` and the hybrid ensemble over the process, sheet, point and time series feature groups. For the hybrid ensemble, `run_xgb_meta_hpo` repeats the grid search that produced its fixed XGBoost hyperparameters.

### Axis 3 heterogeneity

```bash
uv run --extra cu128 python -m lib.splits.axis3.create_pools
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_axis3 --run-dir <axis3_run_dir> --predict-train
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_evaluation --run-dir <axis3_run_dir>
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_factory_metrics --run-dir <axis3_run_dir>
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_context_scaling --main-run-dir <axis3_run_dir>
# reference baselines on the same training bases, each in its own run folder
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_axis3 --estimator baseline_majority
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_axis3 --estimator baseline_point --run-dir <point_run_dir>
uv run --extra cu128 python -m axes.axis3_heterogeneity.run_evaluation --run-dir <point_run_dir>
```

`create_pools` builds the homogeneous pools, the splits and the heterogeneity levels directly from the factory files, and `lib.splits.axis3.rebuild_splits` rebuilds the splits and levels on existing pools. On the ten resulting training bases, `run_axis3` fits TabPFN or either reference baseline across all or selected bases. Dropped classes and `--predict-train`, which adds the training-split predictions for the generalization gap, work with TabPFN only. From the training-base outputs, `run_evaluation` writes pooled evaluation metrics and paired bootstrap comparisons to `<axis3_run_dir>/pooled` and `<point_run_dir>/pooled`. `run_factory_metrics` adds test welds, Critical Error cases and Balanced Accuracy per factory and level to `<axis3_run_dir>/pooled`. `run_context_scaling` evaluates stratified draws over growing context sizes and aggregates the scaling curve.

## Main result

![Test metrics over growing training sizes](src/results/axis2/figures/a2_training_size_metrics.png)

The figure shows test Balanced Accuracy, F1-Macro and MCC of the six models and both reference baselines over growing training sizes, after post-hoc correction where a model has one. `axes.axis2_architecture_scaling.run_figures` renders it from the committed CSV. `src/results/<axis>/` stores the figures and tables of the results chapter of the thesis, and [docs/results.md](docs/results.md) lists the figure CSVs, rendered PNGs, result tables and `export_figure_data` options per axis.

## Repository layout

```text
docs/                        data-schema.md, experiments.md, results.md, research_design.drawio and .png
src/
├── axes/                    run_reference_baselines.py, system_info.py
│   └── <axis>/              run_*.py, export_figure_data.py, core/, plots/
├── lib/                     data loading, splits, features, metrics, imbalance handling, xai, visualization
├── models/                  MiniRocket, QUANT, Hydra, LITEMV, FCNN, TabPFN, metadata-only XGBoost, hybrid ensemble,
│                            point-majority baseline
└── results/<axis>/          committed figure CSVs, rendered PNGs and table CSVs
tests/                       unit/, integration/ and setup/ tests
```

## Citation

```bibtex
@mastersthesis{hachenberger2026rsw,
  author = {Hachenberger, Frank},
  title  = {{Generalisierung und Skalierbarkeit multivariater Zeitreihenklassifikatoren f{\"u}r das Widerstandspunktschwei{\ss}en}},
  school = {Humboldt-Universit{\"a}t zu Berlin, Institut f{\"u}r Informatik},
  year   = {2026}
}
```

[CITATION.cff](CITATION.cff) holds the same reference in Citation File Format.

## Contact

Use GitHub Issues in this repository for questions and bug reports.

## License

MIT, see [LICENSE](LICENSE), except for two files under GPL-3.0-only.

- `src/models/hydra/monster_ridge.py` and `src/models/quant/pasting.py` adapt GPL-3.0 code from [angus924/aaltd2024](https://github.com/angus924/aaltd2024) and stay under GPL-3.0-only, see [LICENSES/GPL-3.0-only.txt](LICENSES/GPL-3.0-only.txt). Distributed together with these two files, the package as a whole falls under GPL-3.0.
- The dependency [pycatch22](https://github.com/DynamicsAndNeuralSystems/pycatch22) comes under GPL-3.0.
- `src/models/hydra/gpu_hydra.py` and `src/models/quant/gpu_quant.py` adapt BSD-3-Clause code from [aeon](https://github.com/aeon-toolkit/aeon), see [LICENSES/aeon-BSD-3-Clause.txt](LICENSES/aeon-BSD-3-Clause.txt).
- The Docker image builds on the [NVIDIA TensorFlow container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tensorflow), which comes under NVIDIA's own license terms.
- The [TabPFN-3 weights](https://huggingface.co/Prior-Labs/tabpfn_3) come under the TABPFN-3 License v1.0 of Prior Labs, which allows non-commercial and non-production use only.
