from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef

from axes.axis2_architecture_scaling.core.cell_layout import METRICS_FILE, RUN_STATUS_FILE, cell_out_dir
from axes.axis2_architecture_scaling.core.model_groups import (
    ARCHITECTURE_FAMILY,
    AXIS2_MODELS,
    EFFECTIVE_MECHANISM,
    POSTHOC_EXCLUDED_MODELS,
)
from axes.axis2_architecture_scaling.core.summary_table import (
    EFFECTIVE_BALANCED_ACCURACY_COLUMN,
    EFFECTIVE_METRIC_COLUMNS,
    EFFECTIVE_METRICS,
    LONG_TABLE_COLUMNS,
    POSTHOC_GENERALIZATION_GAP_COLUMNS,
    POSTHOC_METRIC_COLUMNS,
    SUPPRESSED_FIELDS,
    TABLE_COLUMNS,
    build_long_table,
    build_metric_table,
    build_summary,
    derived_class_metrics,
    discover_cell_records,
    effective_value,
    format_memory,
    status_counts,
)
from axes.axis2_architecture_scaling.plots import figures
from axes.axis2_architecture_scaling.plots.figures import (
    COMPARISON_PANELS,
    DUAL_HEATMAP_PANELS,
    EFFECTIVE_COMPARISON_PANELS,
    PLOTS_DIR,
    family_colors,
    figure_registry,
    figure_tasks,
    plot_class_recall_matrix,
    plot_comparison,
    plot_dual_heatmap,
    write_aggregate_plots,
)
from axes.axis2_architecture_scaling.run_summary import (
    SUMMARY_CSV_FILE,
    SUMMARY_JSON_FILE,
    SUMMARY_LONG_CSV_FILE,
    summarize,
)
from lib.visualization.paired_scaling import scaling_curve_frame
from tests.unit.axis2_fakes import write_cell, write_status

CLASS_NAMES = ["OK", "Surface Defect", "Burnt Spot", "Critical Error"]
N_CLASSES = len(CLASS_NAMES)

CELLS = [
    ("minirocket", 10_000, "ok", None),
    ("minirocket", 100_000, "timeout", "timeout"),
    ("quant", 10_000, "oom", "sigkill_137"),
    ("quant", 100_000, "ok", None),
    ("tabpfn_icl", 10_000, "ok", None),
]

METRIC_VALUES = {
    ("minirocket", 10_000): 0.70,
    ("quant", 100_000): 0.75,
    ("tabpfn_icl", 10_000): 0.60,
}


def synthetic_metrics(model: str, train_size: int) -> dict:
    f1 = METRIC_VALUES[(model, train_size)]
    metrics = {
        "test_f1_macro": f1,
        "test_balanced_accuracy": f1 + 0.01,
        "test_mcc": f1 - 0.05,
        "test_f1_weighted": f1 + 0.02,
        "generalization_gap_f1_macro": 0.03,
        "test_accuracy": f1 + 0.03,
        "roc_auc_macro": f1 + 0.1,
        "train_time_s": 12.5,
        "predict_time_s": 3.2,
        "peak_ram_mb": 2048.0,
        "peak_vram_mb": 512.0,
        "confusion_matrix": np.eye(N_CLASSES, dtype=int).tolist(),
        "class_names": CLASS_NAMES,
        "model": model,
        "train_size": train_size,
        "train_f1_macro": f1 + 0.02,
        "train_accuracy": f1 + 0.03,
        "generalization_gap_accuracy": 0.03,
        "roc_auc_weighted": f1 + 0.06,
        "roc_auc_ovo": f1 + 0.04,
        "n_train": train_size,
        "n_test": 384_172,
        "seed": 42,
    }
    if model not in POSTHOC_EXCLUDED_MODELS:
        metrics.update(
            {
                "posthoc_test_balanced_accuracy": f1 + 0.10,
                "posthoc_test_f1_macro": f1 + 0.05,
                "posthoc_test_f1_weighted": f1 + 0.06,
                "posthoc_test_mcc": f1,
                "posthoc_time_s": 0.5,
            }
        )
    return metrics


def write_ok_cell_artifacts(root, model: str, train_size: int) -> None:
    n = 6
    y_test = np.arange(n) % N_CLASSES
    y_proba = np.full((n, N_CLASSES), 1.0 / N_CLASSES)
    probas = {"y_proba_test": y_proba, "y_pred_test": y_test, "y_test": y_test}
    write_cell(root, model, train_size, synthetic_metrics(model, train_size), probas)


def build_fixture_tree(tmp_path):
    write_status(tmp_path, CELLS)
    for model, size, status, error_type in CELLS:
        if status == "ok":
            write_ok_cell_artifacts(tmp_path, model, size)
    return tmp_path


def test_discover_cell_records_sorted_by_size_then_model(tmp_path):
    build_fixture_tree(tmp_path)
    records = discover_cell_records(tmp_path)
    keys = [(r["train_size"], r["model"]) for r in records]
    assert keys == sorted(keys)
    assert len(records) == len(CELLS)


def test_metric_table_complete_one_row_per_cell(tmp_path):
    root = build_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    assert len(table) == len(CELLS)
    assert set(table["model"]) == {"minirocket", "quant", "tabpfn_icl"}


def test_metric_table_nan_for_failed_cells(tmp_path):
    root = build_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    failed = table[table["status"] != "ok"]
    assert not failed.empty
    assert failed["test_f1_macro"].isna().all()
    assert failed["train_time_s"].isna().all()


def test_metric_table_has_runtime_and_memory_columns(tmp_path):
    root = build_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    for column in ("predict_time_s", "peak_ram_mb", "peak_vram_mb"):
        assert column in table.columns
    ok_row = table[(table["model"] == "minirocket") & (table["train_size"] == 10_000)].iloc[0]
    assert ok_row["predict_time_s"] == pytest.approx(3.2)
    assert ok_row["peak_ram_mb"] == pytest.approx(2048.0)
    assert ok_row["peak_vram_mb"] == pytest.approx(512.0)
    failed = table[table["status"] != "ok"]
    assert failed["predict_time_s"].isna().all()
    assert failed["peak_ram_mb"].isna().all()
    assert failed["peak_vram_mb"].isna().all()


def test_metric_table_has_values_for_ok_cells(tmp_path):
    root = build_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    row = table[(table["model"] == "minirocket") & (table["train_size"] == 10_000)].iloc[0]
    assert row["test_f1_macro"] == pytest.approx(0.70)
    assert row["status"] == "ok"


def test_metric_table_stable_sort_by_size_then_model(tmp_path):
    root = build_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    pairs = list(zip(table["train_size"], table["model"]))
    assert pairs == sorted(pairs)


def test_metric_table_missing_metrics_json_despite_ok_status_is_nan_not_crash(tmp_path):
    write_status(tmp_path, [("ghost", 10_000, "ok")])
    table = build_metric_table(discover_cell_records(tmp_path), tmp_path)
    assert len(table) == 1
    assert table.iloc[0]["status"] == "ok"
    assert pd.isna(table.iloc[0]["test_f1_macro"])


def test_scaling_curve_frame_is_nan_for_failed_and_absent_cells(tmp_path):
    root = build_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    frame = scaling_curve_frame(table, "test_f1_macro")
    assert pd.isna(frame.loc[100_000, "minirocket"])
    assert pd.isna(frame.loc[10_000, "quant"])
    assert pd.isna(frame.loc[100_000, "tabpfn_icl"])
    assert frame.loc[10_000, "minirocket"] == pytest.approx(0.70)
    assert frame.loc[100_000, "quant"] == pytest.approx(0.75)


def test_scaling_curve_frame_names_duplicate_rows():
    table = pd.DataFrame(
        {
            "model": ["d_lo", "d_lo", "d_m"],
            "train_size": [1000, 1000, 2000],
            "test_f1_macro": [0.1, 0.2, 0.3],
        }
    )

    with pytest.raises(ValueError, match=r"d_lo.*1000"):
        scaling_curve_frame(table, "test_f1_macro")


def test_status_counts_correct(tmp_path):
    root = build_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    counts = status_counts(table)
    assert counts == {"ok": 3, "timeout": 1, "oom": 1}


def test_build_summary_has_status_counts_and_best_model_by_size(tmp_path):
    root = build_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    summary = build_summary(table)
    assert summary["status_counts"] == {"ok": 3, "timeout": 1, "oom": 1}
    assert summary["best_model_by_size"]["10000"] == "minirocket"
    assert summary["best_model_by_size"]["100000"] == "quant"
    assert summary["n_cells"] == len(CELLS)


def test_empty_tree_raises_clear_message(tmp_path):
    with pytest.raises(ValueError, match=f"{RUN_STATUS_FILE} missing or empty"):
        summarize(tmp_path)


def test_summarize_end_to_end_writes_csv_json_and_plots(tmp_path):
    root = build_fixture_tree(tmp_path)
    summary = summarize(root)

    assert (root / SUMMARY_CSV_FILE).exists()
    assert (root / SUMMARY_JSON_FILE).exists()
    on_disk_summary = json.loads((root / SUMMARY_JSON_FILE).read_text(encoding="utf-8"))
    assert on_disk_summary["status_counts"] == summary["status_counts"]
    assert "best_model_by_size_effective" in on_disk_summary

    csv_table = pd.read_csv(root / SUMMARY_CSV_FILE)
    assert len(csv_table) == len(CELLS)

    plots_dir = root / PLOTS_DIR
    assert (plots_dir / "comparison_f1_mcc_generalization_gap_n10000.png").exists()
    assert (plots_dir / "comparison_f1_mcc_generalization_gap_n100000.png").exists()
    assert (plots_dir / "comparison_f1_mcc_effective_n10000.png").exists()
    assert (plots_dir / "dual_heatmap_raw_vs_effective.png").exists()
    assert (plots_dir / "class_recall_matrix.png").exists()


POSTHOC_TREE_CELLS = [
    ("minirocket", 10_000, "ok", None),
    ("quant", 10_000, "ok", None),
    ("hybrid", 10_000, "ok", None),
    ("tabpfn_icl", 10_000, "ok", None),
    ("minirocket", 100_000, "oom", "sigkill_137"),
]
POSTHOC_TREE_RAW_BA = {
    ("minirocket", 10_000): 0.60,
    ("quant", 10_000): 0.62,
    ("hybrid", 10_000): 0.65,
    ("tabpfn_icl", 10_000): 0.58,
}
POSTHOC_TREE_MINIROCKET_EFFECTIVE = 0.75
POSTHOC_TREE_CONFUSION = [[8, 1, 1, 0], [2, 6, 1, 1], [0, 1, 9, 0], [1, 1, 0, 8]]
POSTHOC_TREE_ERROR = "RuntimeError: boom"


def raw_metrics(model: str, train_size: int, balanced_accuracy: float) -> dict:
    return {
        "test_f1_macro": balanced_accuracy - 0.05,
        "test_balanced_accuracy": balanced_accuracy,
        "test_mcc": balanced_accuracy - 0.10,
        "test_f1_weighted": balanced_accuracy,
        "generalization_gap_f1_macro": 0.03,
        "test_accuracy": balanced_accuracy,
        "roc_auc_macro": balanced_accuracy + 0.05,
        "train_time_s": 10.0,
        "predict_time_s": 2.0,
        "peak_ram_mb": 1024.0,
        "peak_vram_mb": 256.0,
        "confusion_matrix": np.eye(N_CLASSES, dtype=int).tolist(),
        "class_names": CLASS_NAMES,
        "model": model,
        "train_size": train_size,
        "train_f1_macro": balanced_accuracy + 0.02,
        "train_accuracy": balanced_accuracy + 0.03,
        "generalization_gap_accuracy": 0.03,
        "roc_auc_weighted": balanced_accuracy + 0.06,
        "roc_auc_ovo": balanced_accuracy + 0.04,
        "n_train": train_size,
        "n_test": 384_172,
        "seed": 42,
    }


def build_posthoc_fixture_tree(tmp_path: Path, raw_ba: dict[tuple[str, int], float] | None = None) -> Path:
    raw_ba = POSTHOC_TREE_RAW_BA if raw_ba is None else raw_ba
    write_status(tmp_path, POSTHOC_TREE_CELLS)

    for model, size, status, error_type in POSTHOC_TREE_CELLS:
        if status != "ok":
            continue
        metrics = raw_metrics(model, size, raw_ba[(model, size)])
        if (model, size) == ("minirocket", 10_000):
            metrics.update(
                {
                    "posthoc_test_balanced_accuracy": POSTHOC_TREE_MINIROCKET_EFFECTIVE,
                    "posthoc_test_f1_macro": 0.70,
                    "posthoc_test_f1_weighted": 0.72,
                    "posthoc_test_mcc": 0.65,
                    "posthoc_time_s": 0.4,
                    "posthoc_temperature": 1.07,
                    "posthoc_reference_prior": [0.25] * N_CLASSES,
                    "posthoc_confusion_matrix": POSTHOC_TREE_CONFUSION,
                    "train_confusion_matrix": np.eye(N_CLASSES, dtype=int).tolist(),
                    **{
                        f"posthoc_recall_{name}": POSTHOC_TREE_CONFUSION[i][i] / sum(POSTHOC_TREE_CONFUSION[i])
                        for i, name in enumerate(CLASS_NAMES)
                    },
                }
            )
        elif (model, size) == ("quant", 10_000):
            metrics["posthoc_error"] = POSTHOC_TREE_ERROR
        write_cell(tmp_path, model, size, metrics)
    return tmp_path


def row_for(table: pd.DataFrame, model: str, train_size: int) -> pd.Series:
    return table[(table["model"] == model) & (table["train_size"] == train_size)].iloc[0]


def test_posthoc_columns_present_and_effective_derivation(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    for column in (*POSTHOC_METRIC_COLUMNS, "posthoc_error", "effective_balanced_accuracy", "effective_mechanism"):
        assert column in table.columns

    mr = row_for(table, "minirocket", 10_000)
    assert mr["posthoc_test_balanced_accuracy"] == pytest.approx(POSTHOC_TREE_MINIROCKET_EFFECTIVE)
    assert mr["effective_balanced_accuracy"] == pytest.approx(POSTHOC_TREE_MINIROCKET_EFFECTIVE)
    assert mr["effective_mechanism"] == "ccv_p2p"
    assert pd.isna(mr["posthoc_error"])

    q = row_for(table, "quant", 10_000)
    assert pd.isna(q["posthoc_test_f1_macro"])
    assert q["posthoc_error"] == POSTHOC_TREE_ERROR
    assert pd.isna(q["effective_balanced_accuracy"])
    assert q["test_balanced_accuracy"] == pytest.approx(POSTHOC_TREE_RAW_BA[("quant", 10_000)])
    assert q["effective_mechanism"] == "ccv_p2p"

    hybrid = row_for(table, "hybrid", 10_000)
    assert pd.isna(hybrid["posthoc_test_balanced_accuracy"])
    assert hybrid["effective_mechanism"] == "raw_hard_vote"
    assert hybrid["effective_balanced_accuracy"] == pytest.approx(POSTHOC_TREE_RAW_BA[("hybrid", 10_000)])
    assert row_for(table, "tabpfn_icl", 10_000)["effective_mechanism"] == "native_balanced"
    assert row_for(table, "tabpfn_icl", 10_000)["effective_mechanism"] == "native_balanced"

    kill = row_for(table, "minirocket", 100_000)
    assert kill["status"] == "oom"
    for column in POSTHOC_METRIC_COLUMNS:
        assert pd.isna(kill[column])
    assert pd.isna(kill["effective_balanced_accuracy"])
    assert kill["effective_mechanism"] == "ccv_p2p"


def test_effective_columns_cover_the_comparison_panels(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)

    for column in (
        *EFFECTIVE_METRIC_COLUMNS,
        *POSTHOC_GENERALIZATION_GAP_COLUMNS,
    ):
        assert column in table.columns
    for key, _ in EFFECTIVE_COMPARISON_PANELS:
        assert key in table.columns

    calibratable = row_for(table, "minirocket", 10_000)
    for metric in EFFECTIVE_METRICS:
        assert calibratable[f"effective_{metric}"] == pytest.approx(calibratable[f"posthoc_test_{metric}"])
        assert not pd.isna(calibratable[f"generalization_gap_posthoc_{metric}"])

    excluded = row_for(table, "hybrid", 10_000)
    for metric in EFFECTIVE_METRICS:
        assert excluded[f"effective_{metric}"] == pytest.approx(excluded[f"test_{metric}"])
        assert pd.isna(excluded[f"generalization_gap_posthoc_{metric}"])

    failed = row_for(table, "quant", 10_000)
    for metric in EFFECTIVE_METRICS:
        assert pd.isna(failed[f"effective_{metric}"])


@pytest.mark.parametrize("model", POSTHOC_EXCLUDED_MODELS)
def test_excluded_model_keeps_the_raw_value_without_posthoc(model) -> None:
    assert effective_value(model, 0.4, float("nan")) == 0.4


def test_calibratable_model_without_posthoc_has_no_effective_value() -> None:
    assert np.isnan(effective_value("minirocket", 0.4, float("nan")))
    assert effective_value("minirocket", 0.4, 0.6) == 0.6


def test_posthoc_generalization_gap_is_train_minus_posthoc_test():
    metrics = {
        "confusion_matrix": [[8, 2], [1, 9]],
        "posthoc_confusion_matrix": [[9, 1], [2, 8]],
        "train_confusion_matrix": [[10, 0], [0, 10]],
        "class_names": ["A", "B"],
    }
    derived = derived_class_metrics(metrics)

    for metric in EFFECTIVE_METRICS:
        assert derived[f"generalization_gap_posthoc_{metric}"] == pytest.approx(
            derived[f"train_{metric}"] - derived[f"posthoc_test_{metric}"]
        )


def test_the_raw_comparison_chart_is_unchanged_by_the_effective_one():
    assert COMPARISON_PANELS == (
        ("effective_balanced_accuracy", "Effective Balanced Accuracy"),
        ("test_f1_macro", "Test F1-Macro"),
        ("test_mcc", "Test MCC"),
        ("generalization_gap_f1_macro", "Generalization Gap F1-Macro"),
    )


def test_build_summary_effective_ranking(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    summary = build_summary(table)
    assert summary["best_model_by_size_effective"]["10000"] == "minirocket"
    assert summary["best_model_by_size_effective"]["100000"] is None


def test_effective_ranking_ignores_line_whose_posthoc_failed(tmp_path):
    raw_ba = {**POSTHOC_TREE_RAW_BA, ("quant", 10_000): 0.90}
    root = build_posthoc_fixture_tree(tmp_path, raw_ba=raw_ba)
    table = build_metric_table(discover_cell_records(root), root)

    assert row_for(table, "quant", 10_000)["test_balanced_accuracy"] == pytest.approx(0.90)
    assert build_summary(table)["best_model_by_size_effective"]["10000"] == "minirocket"


def test_exclusion_list_and_mechanism_map_carry_the_same_membership():
    assert set(EFFECTIVE_MECHANISM) == set(POSTHOC_EXCLUDED_MODELS)
    assert EFFECTIVE_MECHANISM == {
        "hybrid": "raw_hard_vote",
        "tabpfn_icl": "native_balanced",
        "xgboost_unweighted": "none",
        "xgboost_balanced": "sample_weight_balanced",
        "baseline_majority": "none",
        "baseline_point": "none",
    }


def test_wide_table_carries_every_recorded_scalar(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)

    for column in ("train_f1_macro", "train_accuracy", "generalization_gap_accuracy", "n_train", "seed"):
        assert column in table.columns
    for name in CLASS_NAMES:
        assert f"posthoc_recall_{name}" in table.columns

    mr = row_for(table, "minirocket", 10_000)
    assert mr["train_f1_macro"] == pytest.approx(POSTHOC_TREE_RAW_BA[("minirocket", 10_000)] + 0.02)


def test_the_struck_fields_are_gone_from_the_table(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)

    for column in SUPPRESSED_FIELDS:
        assert column not in table.columns
    assert "generalization_gap_f1_macro" in table.columns
    assert "test_roc_auc_macro" in table.columns


def test_wide_table_keeps_non_scalars_out_and_order_stable(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)

    for column in ("confusion_matrix", "posthoc_confusion_matrix", "class_names"):
        assert column not in table.columns
    assert list(table.columns)[: len(TABLE_COLUMNS)] == list(TABLE_COLUMNS)
    assert list(table["train_size"]) == sorted(table["train_size"])


def test_wide_table_leaves_new_columns_empty_for_failed_cells(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)

    kill = row_for(table, "minirocket", 100_000)
    assert kill["status"] == "oom"
    for column in ("train_f1_macro", "n_train", "seed"):
        assert pd.isna(kill[column])


def test_derived_class_metrics_agree_with_the_recorded_recalls(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    metrics = json.loads((cell_out_dir(root, "minirocket", 10_000) / METRICS_FILE).read_text(encoding="utf-8"))

    derived = derived_class_metrics(metrics)

    for name in CLASS_NAMES:
        assert derived[f"posthoc_recall_{name}"] == pytest.approx(metrics[f"posthoc_recall_{name}"])
    assert f"recall_{CLASS_NAMES[0]}" in derived
    assert derived[f"recall_{CLASS_NAMES[0]}"] == pytest.approx(1.0)


def test_long_table_has_one_row_per_measurement_including_both_matrices(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)

    long_table = build_long_table(table, root)

    assert list(long_table.columns) == list(LONG_TABLE_COLUMNS)
    metrics_for_mr = set(
        long_table[(long_table["model"] == "minirocket") & (long_table["train_size"] == 10_000)]["metric"]
    )
    assert "test_balanced_accuracy" in metrics_for_mr
    assert f"confusion_true_{CLASS_NAMES[0]}_pred_{CLASS_NAMES[1]}" in metrics_for_mr
    assert f"posthoc_confusion_true_{CLASS_NAMES[1]}_pred_{CLASS_NAMES[0]}" in metrics_for_mr
    assert "effective_mechanism" not in metrics_for_mr
    assert "posthoc_error" not in metrics_for_mr

    entry = long_table[
        (long_table["model"] == "minirocket")
        & (long_table["metric"] == f"posthoc_confusion_true_{CLASS_NAMES[1]}_pred_{CLASS_NAMES[0]}")
    ]
    assert entry["value"].iloc[0] == pytest.approx(POSTHOC_TREE_CONFUSION[1][0])


def test_long_table_is_rectangular_across_cells(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)

    long_table = build_long_table(table, root)

    per_cell = {key: frozenset(group["metric"]) for key, group in long_table.groupby(["model", "train_size"])}
    assert len(set(per_cell.values())) == 1
    kill = long_table[(long_table["model"] == "minirocket") & (long_table["train_size"] == 100_000)]
    assert kill["value"].isna().all()


def test_summarize_survives_a_tree_where_every_cell_failed(tmp_path):
    write_status(tmp_path, [("minirocket", 10_000, "oom", "sigkill_137"), ("quant", 10_000, "error", "exit_1")])

    summary = summarize(tmp_path)

    assert summary["status_counts"] == {"oom": 1, "error": 1}
    assert (tmp_path / SUMMARY_LONG_CSV_FILE).exists()
    assert (tmp_path / PLOTS_DIR / "dual_heatmap_raw_vs_effective.png").exists()


def test_summarize_writes_the_long_table(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    summarize(root)
    assert (root / SUMMARY_LONG_CSV_FILE).exists()
    assert (root / PLOTS_DIR / "class_recall_matrix.png").exists()


def test_unreadable_metrics_json_does_not_abort_the_aggregation(tmp_path, caplog):
    root = build_fixture_tree(tmp_path)
    broken = cell_out_dir(root, "minirocket", 10_000) / METRICS_FILE
    broken.write_text('{"test_f1_macro": 0.7', encoding="utf-8")

    table = build_metric_table(discover_cell_records(root), root)

    row = table[(table["model"] == "minirocket") & (table["train_size"] == 10_000)].iloc[0]
    assert row["status"] == "ok"
    assert pd.isna(row["test_f1_macro"])
    other = table[(table["model"] == "quant") & (table["train_size"] == 100_000)].iloc[0]
    assert not pd.isna(other["test_f1_macro"])


def test_summarize_completes_with_one_unreadable_cell(tmp_path):
    root = build_fixture_tree(tmp_path)
    (cell_out_dir(root, "minirocket", 10_000) / METRICS_FILE).write_text("not json at all", encoding="utf-8")

    summary = summarize(root)

    assert summary["n_cells"] == len(CELLS)
    assert (root / SUMMARY_CSV_FILE).exists()
    assert list((root / PLOTS_DIR).glob("*.png"))


def test_derived_canon_agrees_with_the_independently_recorded_posthoc_figures():
    y_true = np.r_[np.zeros(300), np.ones(40), np.full(15, 2), np.full(5, 3)].astype(int)
    y_pred = np.r_[np.zeros(290), np.ones(45), np.full(20, 2), np.full(5, 3)].astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(4))
    metrics = {
        "class_names": ["OK", "Surface", "Burnt", "Critical"],
        "posthoc_confusion_matrix": matrix.tolist(),
        "posthoc_test_balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "posthoc_test_f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "posthoc_test_mcc": matthews_corrcoef(y_true, y_pred),
    }

    derived = derived_class_metrics(metrics)

    for key in ("posthoc_test_balanced_accuracy", "posthoc_test_f1_macro", "posthoc_test_mcc"):
        assert derived[key] == pytest.approx(metrics[key])


def test_collapse_marker_reaches_the_main_table(tmp_path):
    y_true = np.r_[np.zeros(94), np.ones(4), np.full(2, 2)].astype(int)
    record = {
        "class_names": ["OK", "Surface", "Burnt"],
        "confusion_matrix": confusion_matrix(y_true, np.zeros(len(y_true), dtype=int), labels=np.arange(3)).tolist(),
    }
    write_cell(tmp_path, "baseline_majority", 10, record)
    records = [{"model": "baseline_majority", "train_size": 10, "status": "ok", "error_type": None}]

    row = build_metric_table(records, tmp_path).loc[0]

    assert row["test_n_predicted_classes"] == 1.0
    assert row["test_worst_class_recall"] == 0.0
    assert row["test_accuracy"] > 0.9
    assert "test_worst_class_recall" in TABLE_COLUMNS and "test_n_predicted_classes" in TABLE_COLUMNS


def write_cell_with_probabilities(root, model, train_size, y_true, states):
    write_cell(root, model, train_size, {"test_balanced_accuracy": 0.5}, {"y_test": y_true, **states})
    return [{"model": model, "train_size": train_size, "status": "ok", "error_type": None}]


def graded_probabilities(y_true, n_classes=4, sharpness=0.7, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    proba = rng.random((len(y_true), n_classes))
    proba[np.arange(len(y_true)), y_true] += sharpness
    return proba / proba.sum(axis=1, keepdims=True)


def test_soft_canon_is_reported_for_each_probability_state(tmp_path):
    y_true = np.arange(200) % 4
    raw = graded_probabilities(y_true)
    records = write_cell_with_probabilities(
        tmp_path,
        "minirocket",
        10,
        y_true,
        {
            "y_proba_test": raw,
            "y_proba_test_ccv": raw**2 / (raw**2).sum(1, keepdims=True),
            "y_proba_test_posthoc": raw,
        },
    )

    row = build_metric_table(records, tmp_path).loc[0]

    for prefix in ("test_", "ccv_test_", "posthoc_test_"):
        for metric in ("roc_auc_macro", "pr_auc_macro", "classwise_ece", "brier"):
            assert not pd.isna(row[f"{prefix}{metric}"])
    assert row["ccv_test_classwise_ece"] != row["test_classwise_ece"]


def test_the_ensemble_gets_no_probability_metrics_at_all(tmp_path):
    y_true = np.arange(120) % 4
    votes = np.array([[0.0, 1 / 3, 2 / 3, 0.0][(i + j) % 4] for i in range(120) for j in range(4)]).reshape(120, 4)
    records = write_cell_with_probabilities(tmp_path, "hybrid", 10, y_true, {"y_proba_test": votes})

    row = build_metric_table(records, tmp_path).loc[0]

    assert all(
        pd.isna(row[column])
        for column in row.index
        if "roc_auc" in column or "classwise_ece" in column or "brier" in column
    )


def test_a_cell_without_the_posthoc_states_still_reports_the_raw_ones(tmp_path):
    y_true = np.arange(200) % 4
    raw = graded_probabilities(y_true)
    records = write_cell_with_probabilities(tmp_path, "tabpfn_icl", 10, y_true, {"y_proba_test": raw})
    records += write_cell_with_probabilities(
        tmp_path, "minirocket", 10, y_true, {"y_proba_test": raw, "y_proba_test_ccv": raw}
    )

    table = build_metric_table(records, tmp_path).set_index("model")

    assert not pd.isna(table.loc["tabpfn_icl", "test_roc_auc_macro"])
    assert pd.isna(table.loc["tabpfn_icl", "ccv_test_roc_auc_macro"])
    assert not pd.isna(table.loc["minirocket", "ccv_test_roc_auc_macro"])


@pytest.mark.parametrize(
    "value,expected",
    [(512.0, "512 MB"), (1024.0, "1.0 GB"), (34045.87, "33.2 GB"), (0.0, "0 MB"), (None, None)],
)
def test_memory_reads_in_the_right_order_of_magnitude(value, expected):
    assert format_memory(value) == expected


def test_memory_keeps_a_sortable_column_beside_the_readable_one(tmp_path):
    write_cell(tmp_path, "litemv", 10, {"peak_ram_mb": 2048.0, "peak_vram_mb": 512.0})
    records = [{"model": "litemv", "train_size": 10, "status": "ok", "error_type": None}]

    row = build_metric_table(records, tmp_path).loc[0]

    assert row["peak_ram_mb"] == 2048.0
    assert row["peak_ram_mb_text"] == "2.0 GB"
    assert row["peak_vram_mb_text"] == "512 MB"


def test_summary_states_how_many_lines_the_winner_beat(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)

    summary = build_summary(table)

    assert summary["n_candidates_by_size"]
    assert 0.0 <= summary["effective_view_coverage"] <= 1.0
    for size, best in summary["best_model_by_size_effective"].items():
        if best is not None:
            assert summary["n_candidates_by_size"][size] >= 1


def keep_only_smallest_size(root: Path) -> Path:
    entries = json.loads((root / RUN_STATUS_FILE).read_text(encoding="utf-8"))
    smallest = min(int(e["train_size"]) for e in entries.values())
    kept = {k: e for k, e in entries.items() if int(e["train_size"]) == smallest}
    (root / RUN_STATUS_FILE).write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return root


def test_summarize_survives_a_tree_with_a_single_size(tmp_path):
    root = keep_only_smallest_size(build_posthoc_fixture_tree(tmp_path))

    summary = summarize(root)

    assert summary["n_cells"] > 0
    assert len(set(build_metric_table(discover_cell_records(root), root)["train_size"])) == 1
    assert any("comparison" in p.name for p in (root / PLOTS_DIR).iterdir())


def test_the_train_side_and_all_four_generalization_gaps_are_derived():
    y_true = np.r_[np.zeros(60), np.ones(20), np.full(15, 2), np.full(5, 3)].astype(int)
    perfect = confusion_matrix(y_true, y_true, labels=np.arange(4))
    sloppy = confusion_matrix(
        y_true, np.r_[np.zeros(70), np.ones(15), np.full(10, 2), np.full(5, 3)], labels=np.arange(4)
    )
    metrics = {
        "class_names": ["OK", "Surface", "Burnt", "Critical"],
        "train_confusion_matrix": perfect.tolist(),
        "confusion_matrix": sloppy.tolist(),
    }

    derived = derived_class_metrics(metrics)

    assert derived["train_balanced_accuracy"] == pytest.approx(1.0)
    assert derived["train_accuracy"] == pytest.approx(1.0)
    assert derived["generalization_gap_balanced_accuracy"] == pytest.approx(
        derived["train_balanced_accuracy"] - derived["test_balanced_accuracy"]
    )
    assert derived["generalization_gap_mcc"] == pytest.approx(derived["train_mcc"] - derived["test_mcc"])
    assert derived["generalization_gap_balanced_accuracy"] > 0
    assert "train_test_accuracy" not in derived


def test_both_new_generalization_gaps_reach_the_main_table(tmp_path):
    y_true = np.r_[np.zeros(60), np.ones(20), np.full(15, 2), np.full(5, 3)].astype(int)
    record = {
        "class_names": ["OK", "Surface", "Burnt", "Critical"],
        "train_confusion_matrix": confusion_matrix(y_true, y_true, labels=np.arange(4)).tolist(),
        "confusion_matrix": confusion_matrix(
            y_true, np.r_[np.zeros(70), np.ones(15), np.full(10, 2), np.full(5, 3)], labels=np.arange(4)
        ).tolist(),
    }
    write_cell(tmp_path, "minirocket", 10, record)
    records = [{"model": "minirocket", "train_size": 10, "status": "ok", "error_type": None}]

    table = build_metric_table(records, tmp_path)

    for column in ("generalization_gap_balanced_accuracy", "generalization_gap_mcc"):
        assert column in TABLE_COLUMNS
        assert not pd.isna(table.loc[0, column])


def test_a_failing_figure_is_named_in_the_log_and_the_rest_are_still_drawn(tmp_path, monkeypatch, caplog):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    failing_figure = "dual_heatmap_raw_vs_effective"

    def explode(metric_table, save_path=None):
        raise ValueError("drawn badly")

    monkeypatch.setattr(figures, "plot_dual_heatmap", explode)
    with caplog.at_level(logging.INFO):
        write_aggregate_plots(table, root)

    written = {p.stem for p in (root / PLOTS_DIR).glob("*.png")}
    expected = {name for spec in figure_registry() for _, name in figure_tasks(spec, table)}
    assert failing_figure in expected
    assert written == expected - {failing_figure}
    messages = [record.message for record in caplog.records]
    assert any(failing_figure in message and "failed" in message for message in messages)
    assert any("written in" in message for message in messages)
    assert any(f"{failing_figure} drawing" in message for message in messages)


def test_bars_are_coloured_by_architecture_family():
    table = pd.DataFrame(
        [
            {
                "model": m,
                "train_size": 10,
                "test_f1_macro": 0.5,
                "test_mcc": 0.4,
                "generalization_gap_f1_macro": 0.1,
                EFFECTIVE_BALANCED_ACCURACY_COLUMN: 0.5,
                "status": "ok",
            }
            for m in ("minirocket", "quant", "baseline_majority")
        ]
    )

    fig = plot_comparison(table, 10)

    colours = [bar.get_facecolor() for bar in fig.axes[0].patches]
    assert len(set(colours)) == 3
    assert len(family_colors(["minirocket", "quant"])) == 2
    plt.close(fig)


def test_comparison_has_four_panels_led_by_the_primary_metric():
    table = pd.DataFrame(
        {"model": ["a", "b"], "train_size": [10, 10], **{key: [0.5, 0.6] for key, _ in COMPARISON_PANELS}}
    )

    fig = plot_comparison(table, 10)

    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert len(titles) == 4
    assert titles[0] == "Effective Balanced Accuracy"
    plt.close(fig)


def test_dual_heatmap_shows_both_views_in_one_figure(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)

    fig = plot_dual_heatmap(table)

    panels = [ax for ax in fig.axes if ax.get_title()]
    assert len(panels) == 2
    assert {ax.get_title() for ax in panels} == {"Raw view", "Effective view"}
    plt.close(fig)


def test_class_recall_matrix_has_one_panel_per_size(tmp_path):
    root = build_posthoc_fixture_tree(tmp_path)
    table = build_metric_table(discover_cell_records(root), root)
    sizes = sorted(table["train_size"].unique())

    fig = plot_class_recall_matrix(table)

    titled = [ax for ax in fig.axes if ax.get_title().startswith("n=")]
    assert len(titled) == len(sizes)
    plt.close(fig)


def test_the_dual_heatmap_compares_the_same_metric_on_a_shared_scale():
    assert {metric for metric, _ in DUAL_HEATMAP_PANELS} == {
        "test_balanced_accuracy",
        EFFECTIVE_BALANCED_ACCURACY_COLUMN,
    }

    table = pd.DataFrame(
        [
            {
                "model": m,
                "train_size": s,
                "status": "ok",
                "test_balanced_accuracy": v,
                EFFECTIVE_BALANCED_ACCURACY_COLUMN: v + 0.1,
                "class_names": None,
            }
            for m, s, v in (("a", 10, 0.5), ("a", 100, 0.6), ("b", 10, 0.4), ("b", 100, 0.55))
        ]
    )

    fig = plot_dual_heatmap(table)
    images = [im for ax in fig.axes for im in ax.get_images()]

    assert len(images) == 2
    assert images[0].get_clim() == images[1].get_clim()
    colorbar = next(ax for ax in fig.axes if ax.get_label() == "<colorbar>")
    assert colorbar.get_ylabel() == "balanced accuracy"
    plt.close(fig)


def test_the_registry_carries_exactly_the_expected_figure_set():
    assert {spec.name for spec in figure_registry()} == {
        "comparison_f1_mcc_generalization_gap_n{size}",
        "comparison_f1_mcc_effective_n{size}",
        "dual_heatmap_raw_vs_effective",
        "class_recall_matrix",
    }


def test_every_axis2_model_has_an_architecture_family():
    assert set(ARCHITECTURE_FAMILY) == set(AXIS2_MODELS)


def test_architecture_families_are_identifiers():
    assert ARCHITECTURE_FAMILY == {
        "minirocket": "kernel",
        "quant": "interval",
        "litemv": "deep_modern",
        "fcnn": "deep_vanilla",
        "tabpfn_icl": "in_context",
        "hybrid": "ensemble",
        "baseline_majority": "floor",
        "baseline_point": "floor",
    }


def test_family_colors_keep_their_colour_per_model():
    assert family_colors(["litemv", "fcnn", "tabpfn_icl", "not_a_model"]) == [
        "#009E73",
        "#CC79A7",
        "#E69F00",
        "#000000",
    ]


def test_class_recall_panel_without_recalls_shows_not_available():
    table = pd.DataFrame([{"model": "a", "train_size": 10, "status": "ok"}])

    fig = plot_class_recall_matrix(table)

    assert [text.get_text() for text in fig.axes[0].texts] == ["n/a"]
    plt.close(fig)


def test_heatmap_cell_text_uses_shared_wcag_contrast_thresholds():
    table = pd.DataFrame(
        [
            {
                "model": "a",
                "train_size": 10,
                "status": "ok",
                "test_balanced_accuracy": 0.0,
                "effective_balanced_accuracy": 0.5,
            },
            {
                "model": "b",
                "train_size": 10,
                "status": "ok",
                "test_balanced_accuracy": 1.0,
                "effective_balanced_accuracy": 1.0,
            },
        ]
    )

    fig = plot_dual_heatmap(table)
    texts_by_value = {t.get_text(): t.get_color() for ax in fig.axes[:2] for t in ax.texts}
    assert texts_by_value["0.000"] == "white"
    assert texts_by_value["0.500"] == "black"
    assert texts_by_value["1.000"] == "black"
    plt.close(fig)


def test_summarize_reads_each_cell_metrics_json_only_once(tmp_path, monkeypatch):
    import axes.axis2_architecture_scaling.core.summary_table as summary_table

    root = build_posthoc_fixture_tree(tmp_path)
    real_read_json = summary_table.read_json
    reads: list[Path] = []

    def counting_read_json(path, *args, **kwargs):
        reads.append(Path(path))
        return real_read_json(path, *args, **kwargs)

    monkeypatch.setattr(summary_table, "read_json", counting_read_json)
    summarize(root)

    ok_cells = sum(1 for _, _, status, _ in POSTHOC_TREE_CELLS if status == "ok")
    metrics_reads = [p for p in reads if p.name == METRICS_FILE]
    assert len(metrics_reads) == ok_cells
