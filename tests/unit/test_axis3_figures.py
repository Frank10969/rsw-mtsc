import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from axes.axis3_heterogeneity import export_figure_data, run_figures
from axes.axis3_heterogeneity.core.artifact_layout import (
    ALL_MATERIALS,
    COMPARISON_METRICS,
    CONFUSION_TABLE,
    LEVEL_ORDER,
    LEVEL_SCOPE,
    LEVEL_TABLE,
    POOLED_SUBDIR,
    RUN_COMPARISON_SUBDIR,
    RUN_LEVEL_COMPARISON_TABLE,
)
from axes.axis3_heterogeneity.plots import figures
from lib.io import METRICS_FILE

CLASSES = ["Burnt Spot", "Critical Error", "OK"]
RUNGS = [50_000.0, 100_000.0, 200_000.0]


def value(level: str, offset: float = 0.0) -> float:
    return 0.7 - 0.01 * LEVEL_ORDER.index(level) + offset


def synthetic_figure_data() -> dict[str, pd.DataFrame]:
    per_metric = [(level, metric) for metric in COMPARISON_METRICS for level in LEVEL_ORDER]
    ladder = pd.DataFrame(
        [
            {
                "level": level,
                "n_train_rows": rung,
                "mean": value(level, 0.01 * step),
                "low": value(level, 0.01 * step - 0.005),
                "high": value(level, 0.01 * step + 0.005),
                "n_draws": 1 if level == "D-HI" and rung == RUNGS[-1] else 3,
                "main_run": value(level, 0.05),
            }
            for level in LEVEL_ORDER
            for step, rung in enumerate(RUNGS)
        ]
    )
    return {
        figures.METRIC_COMPARISON_STEM: pd.DataFrame(
            [{"level": lv, "metric": m, "value": value(lv), "baseline_point": 0.3} for lv, m in per_metric]
        ),
        figures.CONFUSION_STEM: pd.DataFrame(
            [
                {
                    "level": level,
                    "n_partitions": 1 + LEVEL_ORDER.index(level),
                    "balanced_accuracy": value(level),
                    "true_class": true,
                    "predicted_class": predicted,
                    "count": 10 if true == predicted else 2,
                    "row_share": 10 / 14 if true == predicted else 2 / 14,
                }
                for level in LEVEL_ORDER
                for true in CLASSES
                for predicted in CLASSES
            ]
        ),
        figures.GAP_STEM: pd.DataFrame(
            [
                {"level": lv, "metric": m, "test": value(lv), "train": value(lv, 0.1), "gap": 0.1}
                for lv, m in per_metric
            ]
        ),
        figures.MATERIAL_STEM: pd.DataFrame(
            [
                {"scope": scope, "level": level, "balanced_accuracy": value(level, 0.001 * index)}
                for index, scope in enumerate([ALL_MATERIALS, *figures.MATERIAL_ORDER])
                for level in LEVEL_ORDER
            ]
        ),
        figures.ABLATION_STEM: pd.DataFrame(
            [
                {"level": level, "feature_space": space, "n_features": n, "balanced_accuracy": value(level, offset)}
                for space, offset, n in (
                    (figures.FEATURE_SPACE_FULL, 0.0, 12),
                    (figures.FEATURE_SPACE_CATCH22, -0.05, 5),
                )
                for level in LEVEL_ORDER
            ]
        ),
        figures.LADDER_STEM: ladder,
        figures.LADDER_NO_CE_STEM: ladder,
    }


@pytest.mark.parametrize("stem", list(run_figures.FIGURES))
def test_each_figure_renders_from_synthetic_csv(tmp_path: Path, stem: str) -> None:
    csv = tmp_path / f"{stem}.csv"
    synthetic_figure_data()[stem].to_csv(csv, index=False)
    fig = run_figures.FIGURES[stem](pd.read_csv(csv))
    assert isinstance(fig, Figure)
    assert fig.axes
    assert not (tmp_path / f"{stem}.png").exists()
    plt.close(fig)


def test_render_figures_writes_every_figure(tmp_path: Path) -> None:
    for stem, frame in synthetic_figure_data().items():
        frame.to_csv(tmp_path / f"{stem}.csv", index=False)
    paths = run_figures.render_figures(tmp_path, tmp_path / "figures")
    assert sorted(path.stem for path in paths) == sorted(run_figures.FIGURES)


def test_export_writes_confusion_and_critical_error_table(tmp_path: Path) -> None:
    pooled = tmp_path / POOLED_SUBDIR
    pooled.mkdir()
    counts = {("Critical Error", "Critical Error"): 8, ("Critical Error", "OK"): 2, ("OK", "Critical Error"): 32}
    pd.DataFrame(
        [
            {
                "scope": LEVEL_SCOPE,
                "level": level,
                "material_group": ALL_MATERIALS,
                "true_class": true,
                "predicted_class": predicted,
                "count": counts.get((true, predicted), 50),
            }
            for level in LEVEL_ORDER
            for true in ("OK", "Critical Error")
            for predicted in ("OK", "Critical Error")
        ]
    ).to_csv(pooled / f"{CONFUSION_TABLE}.csv", index=False)
    pd.DataFrame(
        [
            {"level": level, "material_group": ALL_MATERIALS, "n_partitions": 1, "balanced_accuracy": value(level)}
            for level in LEVEL_ORDER
        ]
    ).to_csv(pooled / f"{LEVEL_TABLE}.csv", index=False)

    table = export_figure_data.critical_error_table(tmp_path).set_index("level")
    assert table.loc["D-HI", ["tp", "fp", "support"]].tolist() == [8, 32, 10]
    assert table.loc["D-HI", "recall"] == pytest.approx(0.8)
    assert table.loc["D-HI", "precision"] == pytest.approx(0.2)
    assert table.loc["D-HI", "f1"] == pytest.approx(0.32)

    confusion = export_figure_data.confusion_data(tmp_path)
    assert confusion["true_class"].iloc[0] == "Critical Error"
    assert confusion.groupby(["level", "true_class"])["row_share"].sum().tolist() == pytest.approx([1.0] * 6)


def test_ablation_data_takes_feature_counts_from_the_runs(tmp_path: Path) -> None:
    main, ablation = tmp_path / "main", tmp_path / "ablation"
    for run, n_features in ((main, 12), (ablation, 5)):
        for base in ("base_a", "base_b"):
            (run / base).mkdir(parents=True)
            (run / base / METRICS_FILE).write_text(json.dumps({"n_features": n_features}), encoding="utf-8")
    comparison = ablation / POOLED_SUBDIR / RUN_COMPARISON_SUBDIR
    comparison.mkdir(parents=True)
    pd.DataFrame(
        [{"level": level, "balanced_accuracy_a": 0.7, "balanced_accuracy_b": 0.6} for level in LEVEL_ORDER]
    ).to_csv(comparison / f"{RUN_LEVEL_COMPARISON_TABLE}.csv", index=False)

    table = export_figure_data.ablation_data(main, ablation)
    assert table.groupby("feature_space")["n_features"].unique().to_dict() == {
        figures.FEATURE_SPACE_CATCH22: [5],
        figures.FEATURE_SPACE_FULL: [12],
    }


def test_gap_data_reads_generalization_gap_from_level_table(tmp_path: Path) -> None:
    pooled = tmp_path / POOLED_SUBDIR
    pooled.mkdir()
    rows = []
    for level_idx, level in enumerate(LEVEL_ORDER):
        row: dict[str, object] = {"level": level, "material_group": ALL_MATERIALS}
        for metric_idx, metric in enumerate(COMPARISON_METRICS):
            test_val = 0.60 + 0.05 * level_idx - 0.02 * metric_idx
            train_val = 0.85 + 0.01 * level_idx
            row[metric] = test_val
            row[f"train_{metric}"] = train_val
            row[f"generalization_gap_{metric}"] = train_val - test_val
        rows.append(row)
    pd.DataFrame(rows).to_csv(pooled / f"{LEVEL_TABLE}.csv", index=False)

    gap = export_figure_data.gap_data(tmp_path)

    assert list(gap.columns) == ["level", "metric", "test", "train", "gap"]
    assert len(gap) == len(COMPARISON_METRICS) * len(LEVEL_ORDER)
    dhi_bacc = gap[(gap["level"] == "D-HI") & (gap["metric"] == "balanced_accuracy")].iloc[0]
    assert dhi_bacc["test"] == pytest.approx(0.60)
    assert dhi_bacc["train"] == pytest.approx(0.85)
    assert dhi_bacc["gap"] == pytest.approx(0.25)
    dlo_mcc = gap[(gap["level"] == "D-LO") & (gap["metric"] == "mcc")].iloc[0]
    assert dlo_mcc["test"] == pytest.approx(0.66)
    assert dlo_mcc["train"] == pytest.approx(0.87)
    assert dlo_mcc["gap"] == pytest.approx(0.21)
