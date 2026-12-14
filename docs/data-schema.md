# Input data schema

The pipeline reads all paths from a local `.env` file, set up as described in [Data setup](../README.md#data-setup). Its inputs are two raw parquet files, `FACTORY_A_FILE` and `FACTORY_B_FILE`, which represent `Factory A` and `Factory B` and share a common column schema for welding signals, labels and tabular metadata.

## Environment variables and readiness checks

Copy [.env.example](../.env.example) to `.env` and [metadata_exclusions.example.toml](../metadata_exclusions.example.toml) to `metadata_exclusions.toml`, then fill in `.env`:

| Variable | Content |
|---|---|
| `FACTORY_A_FILE`, `FACTORY_B_FILE` | Raw parquet file of each factory |
| `DATA_DIR` | Working folder for splits, subsamples, pools and feature caches |
| `METADATA_EXCLUSIONS_FILE` | Path to your `metadata_exclusions.toml` |
| `RESULTS_DIR` | Optional results folder, defaults to `src/results` |

Running `uv run --extra cu128 pytest tests/setup --run-setup` checks the environment before the first real run. It reports missing `.env` variables, unreadable paths, a faulty exclusion file, missing columns in the factory files, missing TabPFN weights, an unavailable GPU and a missing Docker image or a stopped Docker daemon. It also trains `litemv` and `fcnn` for one epoch in the Docker image. `DATA_DIR` and `RESULTS_DIR` need not exist beforehand, as long as both paths are writable or creatable.

## Filtering and pooling

During loading, the pipeline filters rows to steel welds without pre-impulse by requiring `preimpulse == False` and at least one positive `material_type_*` steel column. It then drops welds with null labels, incomplete metadata or incomplete signal arrays, and excludes `Location/Offset` and `Not Evaluable` in `Factory A`.

After filtering both factory files, pooling concatenates `Factory B` before `Factory A` and keeps only columns present in both inputs. The merged frame sets `factory` to `"A"` or `"B"`. For axis 3, each factory row receives a stable `sample_id` key `"a:<row>"` or `"b:<row>"` from its raw row position before filtering.

## Sensor channels and sequence lengths

Each weld stores three unnormalized time series channels: `displacement` in mm, `force` in kN and `resistance` in micro-ohm. Stored signal tensors have shape `(n_cases, 3, 800)` in `float32`.

Both `displacement` and `force` span `800` timesteps across three welding phases: `PRE [0, 100)`, `MAIN [100, 650)` and `POST [650, 800)`. The `resistance` channel covers `550` timesteps in `MAIN` and receives `100` leading zeros and `150` trailing zeros during padding.

## Quality classes

The target column `defect_group` holds four harmonized quality classes: `OK`, `Surface Defect`, `Burnt Spot` and `Critical Error`. Label harmonization merges `Open/Loose/Small Nugget` and `No/Adhesive Bond` into `Critical Error`.

A second label column, `defect_class`, holds the fine-grained defect label and stays excluded from model features. Harmonization merges `Burn-through` into `Burnt Spot` and `Surface Melting` into `Deep Electrode Indentation`.

## Metadata categories

Tabular metadata consists of scalar non-datetime columns covering each weld beyond its sensor curves:

- Sheet material indicators in `material_type_*` columns, which axis 3 maps to the material groups `phs`, `ahss` and `conv_steel`.
- Total stack thickness in mm, stored in `total_thickness`, which axis 3 median-bins into `t1` and `t2`.
- The weld point identifier in `point`.
- Welding and electrode process parameters together with scalar curve summaries.

## Metadata exclusion contract

`METADATA_EXCLUSIONS_FILE` points to a TOML file parsed with `tomllib`. Use [metadata_exclusions.example.toml](../metadata_exclusions.example.toml) as the template. Under `[metadata]`, `columns` lists exact column names and `keywords` lists case-insensitive substrings excluded everywhere. Under `[axis2]`, `columns` lists extra exact columns excluded in axes 2 and 3.

Besides those TOML rules, the pipeline always excludes `ALWAYS_EXCLUDED_COLUMNS`, which contains `defect_group`, `defect_class`, `sample_id` and `factory`. It also excludes the target column, the channel columns, array-valued columns and datetime columns.
