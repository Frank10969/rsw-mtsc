import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from axes.axis2_architecture_scaling import export_figure_data, run_figures
from axes.axis2_architecture_scaling.core.cell_layout import PROBAS_FILE, cell_out_dir
from axes.axis2_architecture_scaling.plots import result_figures as rf
from axes.axis2_architecture_scaling.run_figures import render_figures
from lib.imbalance import prior_shift
from lib.io import METRICS_FILE
from lib.visualization.layout import CSV_SUFFIX, read_table

MODELS = (*rf.ARCHITECTURES, *rf.REFERENCES)
FAILED = {("minirocket", rf.LARGEST): rf.STATUS_OOM, ("litemv", rf.SIZES[1]): rf.STATUS_TIMEOUT}
PROBE = ("litemv", rf.LARGEST)


def cells() -> list[dict]:
    rng = np.random.default_rng(0)
    rows = []
    for model in MODELS:
        for size in rf.SIZES:
            status = FAILED.get((model, size), rf.STATUS_OK)
            rows.append(
                {
                    rf.MODEL_COLUMN: model,
                    rf.SIZE_COLUMN: size,
                    rf.STATUS_COLUMN: status,
                    rf.PROBE_COLUMN: (model, size) == PROBE,
                    "value": rng.uniform(0.1, 0.9) if status == rf.STATUS_OK else np.nan,
                }
            )
    return rows


def training_size_table() -> pd.DataFrame:
    return pd.DataFrame([{**row, **dict.fromkeys(rf.METRICS, row["value"])} for row in cells()])


def class_recall_table() -> pd.DataFrame:
    rows = [
        {
            **row,
            rf.CORRECTED_COLUMN: row[rf.MODEL_COLUMN] in ("quant", "litemv"),
            rf.CLASS_COLUMN: name,
            rf.RECALL_EFFECTIVE_COLUMN: row["value"],
            rf.RECALL_RAW_COLUMN: row["value"] / 2,
            rf.SUPPORT_COLUMN: 10 + index,
        }
        for row in cells()
        for index, name in enumerate(rf.CLASSES)
    ]
    return pd.DataFrame(rows)


def train_test_table() -> pd.DataFrame:
    rows = [
        {
            **row,
            rf.METRIC_COLUMN: metric,
            rf.TRAIN_COLUMN: row["value"],
            rf.TEST_RAW_COLUMN: row["value"] / 2,
            rf.TEST_EFFECTIVE_COLUMN: row["value"] / 3,
        }
        for row in cells()
        if row[rf.MODEL_COLUMN] in rf.ARCHITECTURES
        for metric in rf.METRICS
    ]
    return pd.DataFrame(rows)


def prior_correction_matrix_table() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for size in rf.SIZES:
        for line in rf.PRIOR_LINE_ORDER:
            rows.append(
                {
                    rf.SIZE_COLUMN: size,
                    rf.LINE_COLUMN: line,
                    **{metric: float(rng.uniform(0.25, 0.85)) for metric in rf.METRICS},
                    "worst_class_recall": float(rng.uniform(0.0, 0.7)),
                    "n_predicted_classes": 4.0,
                }
            )
    return pd.DataFrame(rows)


def tabpfn_feature_subsets_table() -> pd.DataFrame:
    scores = {
        "metadata_only": (0.66, 0.73, 0.78),
        "catch22_only": (0.33, 0.63, 0.72),
        "all": (0.65, 0.73, 0.79),
        "point_only": (0.38, 0.59, 0.61),
        "without_point": (0.66, 0.73, 0.78),
    }
    rows = []
    for size_idx, size in enumerate(rf.SIZES):
        for subset, values in scores.items():
            rows.append(
                {
                    rf.SIZE_COLUMN: size,
                    rf.SUBSET_COLUMN: subset,
                    rf.BALANCED_ACCURACY_COLUMN: values[size_idx],
                }
            )
    return pd.DataFrame(rows)


TABLES = {
    rf.STEM_TRAINING_SIZE: training_size_table,
    rf.STEM_CLASS_RECALL: class_recall_table,
    rf.STEM_TRAIN_TEST: train_test_table,
    rf.STEM_PRIOR_MATRIX: prior_correction_matrix_table,
    rf.STEM_TABPFN_SUBSETS: tabpfn_feature_subsets_table,
}


@pytest.mark.parametrize("stem", list(rf.FIGURES))
def test_figure_renders_from_csv(tmp_path: Path, stem: str) -> None:
    TABLES[stem]().to_csv(tmp_path / f"{stem}{CSV_SUFFIX}", index=False)
    fig = rf.FIGURES[stem](read_table(tmp_path, stem))
    assert fig.axes


def test_render_figures_writes_every_png(tmp_path: Path) -> None:
    for stem, table in TABLES.items():
        table().to_csv(tmp_path / f"{stem}{CSV_SUFFIX}", index=False)
    paths = render_figures(tmp_path, tmp_path / "figures")
    assert sorted(path.stem for path in paths) == sorted(rf.FIGURES)
    assert all(path.stat().st_size > 0 for path in paths)


def test_spread_labels_keeps_min_gap() -> None:
    placed = rf.spread_labels({"a": 0.5, "b": 0.49, "c": 0.2}, 0.06)
    assert placed == pytest.approx({"a": 0.5, "b": 0.44, "c": 0.2})


def test_probe_cell_is_not_connected() -> None:
    table = training_size_table()
    assert rf.ok_segments(table, "litemv") == []
    assert rf.ok_segments(table, "minirocket") == [list(rf.SIZES[:2])]


def write_run(run_dir: Path) -> None:
    rows = []
    for row in cells():
        ok = row[rf.STATUS_COLUMN] == rf.STATUS_OK
        values = {
            **{f"{split}_{metric}": 0.6 for split in ("train", "test") for metric in rf.METRICS},
            **{f"posthoc_test_{metric}": 0.7 for metric in rf.METRICS},
            **{f"recall_{name}": 0.4 for name in rf.CLASSES},
            **{f"posthoc_recall_{name}": 0.8 for name in rf.CLASSES},
            **{f"support_{name}": 5 for name in rf.CLASSES},
            "train_time_s": 120.0,
            "predict_time_s": 60.0,
        }
        rows.append(
            {
                rf.MODEL_COLUMN: row[rf.MODEL_COLUMN],
                rf.SIZE_COLUMN: row[rf.SIZE_COLUMN],
                rf.STATUS_COLUMN: row[rf.STATUS_COLUMN],
                **(values if ok else {}),
            }
        )
    run_dir.mkdir()
    pd.DataFrame(rows).to_csv(run_dir / export_figure_data.SUMMARY_FILE, index=False)
    matrix = np.ones((len(rf.CLASSES), len(rf.CLASSES)), dtype=int)
    for model in export_figure_data.CRITICAL_ERROR_ORDER:
        cell_dir = cell_out_dir(run_dir, model, rf.LARGEST)
        cell_dir.mkdir(parents=True)
        payload = {
            "class_names": list(rf.CLASSES),
            "confusion_matrix": (matrix * 3).tolist(),
            "posthoc_confusion_matrix": matrix.tolist(),
        }
        (cell_dir / METRICS_FILE).write_text(json.dumps(payload), encoding="utf-8")


def test_export_writes_figure_and_table_csvs(tmp_path: Path) -> None:
    write_run(tmp_path / "run")
    paths = export_figure_data.export(tmp_path / "run", None, None, "", "", tmp_path / "data", tmp_path / "tables")
    assert sorted(path.stem for path in paths) == sorted(
        [
            rf.STEM_TRAINING_SIZE,
            rf.STEM_CLASS_RECALL,
            rf.STEM_TRAIN_TEST,
            export_figure_data.STEM_CRITICAL_ERROR,
            export_figure_data.STEM_COMPUTE_TIME,
        ]
    )

    recall = read_table(tmp_path / "data", rf.STEM_CLASS_RECALL)
    effective = recall[recall[rf.STATUS_COLUMN] == rf.STATUS_OK].groupby(rf.MODEL_COLUMN)[rf.RECALL_EFFECTIVE_COLUMN]
    assert effective.first()["hybrid"] == pytest.approx(0.4)
    assert effective.first()["quant"] == pytest.approx(0.8)

    critical = read_table(tmp_path / "tables", export_figure_data.STEM_CRITICAL_ERROR).set_index(rf.MODEL_COLUMN)
    assert list(critical.index) == list(export_figure_data.CRITICAL_ERROR_ORDER)
    assert critical.loc["hybrid", ["tp", "fp"]].tolist() == [3, 3 * (len(rf.CLASSES) - 1)]
    assert critical.loc["quant", ["tp", "fp"]].tolist() == [1, len(rf.CLASSES) - 1]
    assert not critical[rf.PROBE_COLUMN].any()
    assert list(critical.columns) == [
        rf.PROBE_COLUMN,
        "tp",
        "fp",
        "precision",
        "recall_factory_a",
        "recall_factory_b",
    ]

    compute = read_table(tmp_path / "tables", export_figure_data.STEM_COMPUTE_TIME).set_index(
        [rf.MODEL_COLUMN, rf.SIZE_COLUMN]
    )
    assert ("quant", rf.LARGEST) not in export_figure_data.UNREPORTED_TRAIN_TIMES
    assert compute.loc[("quant", rf.LARGEST), "train_min"] == pytest.approx(2.0)


def test_export_cli_accepts_factory_flags_for_critical_error_table(tmp_path: Path) -> None:
    write_run(tmp_path / "run")
    factory_csv = tmp_path / "factory_recalls.csv"
    pd.DataFrame(
        [
            {"model": "tabpfn_icl", "factory": "A", "recall_Critical_Error": 0.9124},
            {"model": "tabpfn_icl", "factory": "B", "recall_Critical_Error": 0.7456},
        ]
    ).to_csv(factory_csv, index=False)

    export_figure_data.main(
        [
            "--run-dir",
            str(tmp_path / "run"),
            "--factory-table",
            str(factory_csv),
            "--factory-a",
            "A",
            "--factory-b",
            "B",
            "--data-dir",
            str(tmp_path / "data"),
            "--tables-dir",
            str(tmp_path / "tables"),
        ]
    )

    critical = read_table(tmp_path / "tables", export_figure_data.STEM_CRITICAL_ERROR).set_index(rf.MODEL_COLUMN)
    assert critical.loc["tabpfn_icl", "recall_factory_a"] == pytest.approx(0.912)
    assert critical.loc["tabpfn_icl", "recall_factory_b"] == pytest.approx(0.746)
    legacy_frame = pd.DataFrame([{"model": "tabpfn_icl", "source": "A", "recall_Critical_Error": 0.9}])
    with pytest.raises(KeyError):
        export_figure_data.factory_recall(legacy_frame, "tabpfn_icl", "A")


def test_prior_matrix_draws_three_panels_five_lines_and_clamps_ylim() -> None:
    table = prior_correction_matrix_table()
    table["balanced_accuracy"] = 1.0

    fig = rf.draw_prior_correction_matrix(table)

    assert isinstance(fig, Figure)
    assert len(fig.axes) == len(rf.METRICS)
    assert all(len(ax.lines) == len(rf.PRIOR_LINE_ORDER) for ax in fig.axes)
    assert all(ax.get_ylim()[1] <= 1.0 for ax in fig.axes)
    plt.close(fig)


def test_export_with_prior_cells_dir_writes_prior_matrix_csv(tmp_path: Path) -> None:
    write_run(tmp_path / "run")
    y_test = np.array([0, 0, 0, 1, 1, 1])
    raw = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.4, 0.6], [0.6, 0.4], [0.3, 0.7]])
    priors = np.array([0.8, 0.2])
    balanced = prior_shift(raw, priors)
    train_cm = [[80, 0], [0, 20]]

    prior_cells = tmp_path / "prior_cells"
    for size in rf.SIZES:
        tabpfn_dir = cell_out_dir(tmp_path / "run", "tabpfn_icl", size)
        tabpfn_dir.mkdir(parents=True, exist_ok=True)
        np.savez(tabpfn_dir / PROBAS_FILE, y_test=y_test, y_proba_test=balanced, y_pred_test=balanced.argmax(axis=1))
        metrics_path = tabpfn_dir / METRICS_FILE
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        metrics["train_confusion_matrix"] = train_cm
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

        for model, pred in (
            ("xgboost_unweighted", raw.argmax(axis=1)),
            ("xgboost_balanced", np.array([0, 0, 1, 1, 1, 1])),
        ):
            xgb_dir = cell_out_dir(prior_cells, model, size)
            xgb_dir.mkdir(parents=True, exist_ok=True)
            np.savez(xgb_dir / PROBAS_FILE, y_test=y_test, y_proba_test=raw, y_pred_test=pred)
            (xgb_dir / METRICS_FILE).write_text(json.dumps({"train_confusion_matrix": train_cm}), encoding="utf-8")

    export_figure_data.main(
        [
            "--run-dir",
            str(tmp_path / "run"),
            "--prior-cells-dir",
            str(prior_cells),
            "--data-dir",
            str(tmp_path / "data"),
            "--tables-dir",
            str(tmp_path / "tables"),
        ]
    )

    matrix = read_table(tmp_path / "data", rf.STEM_PRIOR_MATRIX)
    assert len(matrix) == len(rf.SIZES) * len(rf.PRIOR_LINE_ORDER)
    assert list(matrix[rf.LINE_COLUMN].iloc[: len(rf.PRIOR_LINE_ORDER)]) == list(rf.PRIOR_LINE_ORDER)


def test_run_figures_cli_renders_offline_without_env(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "figures"
    data_dir.mkdir()
    for stem, table in TABLES.items():
        table().to_csv(data_dir / f"{stem}{CSV_SUFFIX}", index=False)

    run_figures.main(["--data-dir", str(data_dir), "--out-dir", str(out_dir)])

    assert (out_dir / f"{rf.STEM_PRIOR_MATRIX}.png").stat().st_size > 0
    assert (out_dir / f"{rf.STEM_TABPFN_SUBSETS}.png").stat().st_size > 0


def test_tabpfn_subsets_draws_three_bars_per_size_with_chance_line() -> None:
    table = tabpfn_feature_subsets_table()
    fig = rf.draw_tabpfn_feature_subsets(table)

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert len(ax.containers) == 3
    assert [bar.get_height() for bar in ax.containers[0]] == pytest.approx([0.66, 0.73, 0.78])
    assert [bar.get_height() for bar in ax.containers[1]] == pytest.approx([0.33, 0.63, 0.72])
    assert [bar.get_height() for bar in ax.containers[2]] == pytest.approx([0.65, 0.73, 0.79])
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["$10^4$", "$10^5$", "$10^6$"]
    assert any(np.allclose(line.get_ydata(), 0.25) for line in ax.lines)
    texts = [child.get_text() for child in ax.texts]
    assert len(texts) == 9
    assert all("." in text and "," not in text for text in texts)
    plt.close(fig)


def test_export_with_tabpfn_subsets_dir_writes_subsets_csv(tmp_path: Path) -> None:
    write_run(tmp_path / "run")
    subsets_dir = tmp_path / "subsets"
    subsets_dir.mkdir()
    tabpfn_feature_subsets_table().sample(frac=1.0, random_state=3).to_csv(
        subsets_dir / f"{rf.STEM_TABPFN_SUBSETS}{CSV_SUFFIX}", index=False
    )

    export_figure_data.main(
        [
            "--run-dir",
            str(tmp_path / "run"),
            "--tabpfn-subsets-dir",
            str(subsets_dir),
            "--data-dir",
            str(tmp_path / "data"),
            "--tables-dir",
            str(tmp_path / "tables"),
        ]
    )

    exported = read_table(tmp_path / "data", rf.STEM_TABPFN_SUBSETS)
    assert len(exported) == len(rf.SIZES) * 5
    assert list(exported[rf.SUBSET_COLUMN].iloc[:5]) == [
        "metadata_only",
        "catch22_only",
        "all",
        "point_only",
        "without_point",
    ]


def test_export_writes_hybrid_base_model_table_from_probas(tmp_path: Path) -> None:
    write_run(tmp_path / "run")
    y_test = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y_proba = np.full((len(y_test), len(rf.CLASSES)), 0.25)
    hybrid_pred = np.array([0, 0, 1, 0, 2, 0, 3, 0])
    meta_pred = np.array([0, 0, 1, 1, 2, 2, 3, 0])

    for size in (rf.SIZES[0], rf.SIZES[2]):
        hybrid_dir = cell_out_dir(tmp_path / "run", "hybrid", size)
        hybrid_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            hybrid_dir / PROBAS_FILE,
            y_test=y_test,
            y_proba_test=y_proba,
            y_pred_test=hybrid_pred,
            base_learner_pred_xgboost_meta=meta_pred,
        )
    middle_dir = cell_out_dir(tmp_path / "run", "hybrid", rf.SIZES[1])
    middle_dir.mkdir(parents=True, exist_ok=True)
    np.savez(middle_dir / PROBAS_FILE, y_test=y_test, y_proba_test=y_proba, y_pred_test=hybrid_pred)

    paths = export_figure_data.export(tmp_path / "run", None, None, "", "", tmp_path / "data", tmp_path / "tables")

    assert export_figure_data.STEM_HYBRID_BASE_MODEL in [path.stem for path in paths]
    table = read_table(tmp_path / "tables", export_figure_data.STEM_HYBRID_BASE_MODEL)
    assert list(table.columns) == [
        rf.MODEL_COLUMN,
        rf.SIZE_COLUMN,
        "balanced_accuracy",
        "f1_macro",
        "mcc",
        "worst_class_recall",
        "n_predicted_classes",
    ]
    assert sorted(table[rf.SIZE_COLUMN].unique().tolist()) == [rf.SIZES[0], rf.SIZES[2]]
    indexed = table.set_index([rf.SIZE_COLUMN, rf.MODEL_COLUMN])
    assert indexed.loc[(rf.SIZES[2], "hybrid"), "balanced_accuracy"] == pytest.approx(0.625)
    assert indexed.loc[(rf.SIZES[2], "hybrid_xgboost_meta"), "balanced_accuracy"] == pytest.approx(0.875)
    assert indexed.loc[(rf.SIZES[2], "hybrid_xgboost_meta"), "worst_class_recall"] == pytest.approx(0.5)
    assert indexed.loc[(rf.SIZES[2], "hybrid_xgboost_meta"), "n_predicted_classes"] == pytest.approx(4.0)
