from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from axes.axis1_preprocessing import export_figure_data, run_attribution, run_axis1, run_figures
from axes.axis1_preprocessing.core import attribution, pipelines, population_bundle, seed_runs
from axes.axis1_preprocessing.plots import result_figures
from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN
from lib.constants import PHASE_BOUNDARIES, RANDOM_STATE
from lib.preprocessing import POST_PHASE_LENGTH, PRE_PHASE_LENGTH
from lib.splits import factory_data
from lib.splits.split_bundle import POOLED_DATASET, frozen_split_dir, pooled_datasets
from lib.visualization.layout import read_table
from lib.xai import load_attributions
from tests.unit.axis1_fakes import CLASS_NAMES, N_POINTS, small_estimator

N_CASES = 120
TRAIN_SIZE = 40
CHANNEL_LENGTH = 700
WINDOW_WIDTH = 50
MAX_PER_CLASS = 2
N_PERTURBATIONS = 8
CLASS_STEP = 4
CHUNK_ROWS = 30
NPZ_BLOCK_ROWS = 7
MAIN_LENGTH = PHASE_BOUNDARIES["POST"][1] - PRE_PHASE_LENGTH - POST_PHASE_LENGTH
IMAGE_SUFFIXES = {".png", ".svg"}
ATTRIBUTION_FILES = [
    f"attribution_{pipeline}_{method}.npz"
    for pipeline in ("pad_global_z", "main_global_z")
    for method in ("lime", "occlusion")
]


def make_separable_population() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = np.arange(N_CASES) % len(CLASS_NAMES)
    population = pd.DataFrame(
        {TARGET_COLUMN: np.array(CLASS_NAMES)[y], "point": [f"P{i % N_POINTS}" for i in range(N_CASES)]}
    )
    ramp = np.linspace(0, 1, CHANNEL_LENGTH)
    for column in CHANNEL_COLUMNS:
        values = rng.standard_normal((N_CASES, CHANNEL_LENGTH)) + CLASS_STEP * y[:, None] * ramp
        population[column] = list(values.astype(np.float32))
    return population


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("axis1")
    directory = root / "run"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATA_DIR", str(root / "data"))
        patch.setattr(factory_data, "load_and_merge_datasets", make_separable_population)
        patch.setattr(run_axis1, "default_estimator", small_estimator)
        patch.setattr(attribution, "default_estimator", small_estimator)
        patch.setattr(run_axis1, "configure_root", lambda **kwargs: None)
        patch.setattr(run_attribution, "configure_root", lambda **kwargs: None)
        patch.setattr(seed_runs, "PREDICT_CHUNK_ROWS", CHUNK_ROWS)
        patch.setattr(run_axis1, "NPZ_READ_BLOCK_ROWS", NPZ_BLOCK_ROWS)
        run_axis1.main(["--run-dir", str(directory), "--train-size", str(TRAIN_SIZE)])
        run_attribution.main(
            [
                "--run-dir",
                str(directory),
                "--max-per-class",
                str(MAX_PER_CLASS),
                "--n-perturbations",
                str(N_PERTURBATIONS),
                "--window-width",
                str(WINDOW_WIDTH),
            ]
        )
        yield directory


def test_chunked_prediction_matches_prediction_in_one_piece(run_dir: Path, tmp_path: Path) -> None:
    unchunked = tmp_path / "unchunked"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATA_DIR", str(tmp_path / "data"))
        patch.setattr(factory_data, "load_and_merge_datasets", make_separable_population)
        patch.setattr(run_axis1, "default_estimator", small_estimator)
        patch.setattr(run_axis1, "configure_root", lambda **kwargs: None)
        patch.setattr(seed_runs, "PREDICT_CHUNK_ROWS", N_CASES * N_CASES)
        run_axis1.main(["--run-dir", str(unchunked), "--train-size", str(TRAIN_SIZE)])

    for pipeline_id in pipelines.PIPELINE_IDS:
        with (
            np.load(run_dir / pipeline_id / "seed_predictions.npz") as chunked,
            np.load(unchunked / pipeline_id / "seed_predictions.npz") as whole,
        ):
            assert sorted(chunked.files) == sorted(whole.files)
            for name in chunked.files:
                np.testing.assert_array_equal(chunked[name], whole[name])
    assert read(run_dir / "summary.json") == read(unchunked / "summary.json")


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_run_folder_holds_the_documented_files(run_dir: Path) -> None:
    files = sorted(path.relative_to(run_dir).as_posix() for path in run_dir.rglob("*") if path.is_file())
    data_files = [name for name in files if Path(name).suffix not in IMAGE_SUFFIXES]
    images = {name for name in files if Path(name).suffix in IMAGE_SUFFIXES}

    assert data_files == sorted(
        [
            "factorial_effects.json",
            "factorial_effects_balanced_accuracy.json",
            "factorial_effects_f1_macro.json",
            "factorial_effects_mcc.json",
            "point_majority_subsample.json",
            "run_manifest.json",
            "subsample.npz",
            "summary.json",
            *[f"{pipeline_id}/metrics.json" for pipeline_id in pipelines.PIPELINE_IDS],
            *[f"{pipeline_id}/seed_predictions.npz" for pipeline_id in pipelines.PIPELINE_IDS],
            *[f"xai/{name}" for name in ATTRIBUTION_FILES],
            "xai/burnt_spot_curves.npz",
            "xai/normalization_quartiles.csv",
            "xai/phase_shares.csv",
            "xai/separation_ratios.csv",
        ]
    )
    assert {"upset_cases.png", "upset_points.png", "comparison_f1_mcc_generalization_gap.png"} <= images
    assert {f"{pipeline_id}/confusion_matrix.png" for pipeline_id in pipelines.PIPELINE_IDS} <= images


def test_written_json_is_indented_by_two_and_no_temporary_file_is_left(run_dir: Path) -> None:
    assert not list(run_dir.rglob("*.tmp"))
    for path in sorted(run_dir.rglob("*.json")):
        text = path.read_text(encoding="utf-8")
        assert text == json.dumps(json.loads(text), indent=2, ensure_ascii=False), path.name
        assert not text.endswith("\n"), path.name


def test_seed_predictions_hold_one_row_per_seed_as_small_integers(run_dir: Path) -> None:
    with np.load(run_dir / "pad_align" / "seed_predictions.npz") as archive:
        assert sorted(archive.files) == ["pred_test", "pred_train", "seeds"]
        assert archive["pred_train"].dtype == np.int8
        assert archive["pred_test"].dtype == np.int8
        assert archive["pred_train"].shape == (len(archive["seeds"]), TRAIN_SIZE)
        assert archive["pred_test"].shape[0] == len(archive["seeds"])


def test_summary_manifest_and_reference_keep_their_key_order(run_dir: Path) -> None:
    summary = read(run_dir / "summary.json")
    manifest = read(run_dir / "run_manifest.json")
    reference = read(run_dir / "point_majority_subsample.json")

    assert list(summary) == [
        "dataset",
        "model",
        "train_size",
        "n_train",
        "n_test",
        "n_classes",
        "class_names",
        "results",
    ]
    assert summary["class_names"] == CLASS_NAMES
    assert summary["train_size"] == TRAIN_SIZE
    assert list(manifest) == ["runs", "pipelines"]
    assert list(reference) == [
        "reference",
        "n_test",
        "class_names",
        "metrics",
        "per_defect_group",
        "confusion_matrix",
        "n_train",
        "points",
    ]
    assert list(reference["points"]) == [
        "train_points",
        "test_points",
        "points_with_tie",
        "points_without_train_support",
        "test_cases_without_train_support",
    ]
    assert reference["n_test"] == summary["n_test"]
    assert reference["n_train"] == TRAIN_SIZE


def test_pipeline_metrics_start_with_the_pipeline_and_the_primary_scores(run_dir: Path) -> None:
    metrics = read(run_dir / "pad_align" / "metrics.json")

    assert list(metrics)[:13] == [
        "pipeline",
        "train_f1_macro",
        "test_f1_macro",
        "generalization_gap_f1_macro",
        "train_accuracy",
        "test_accuracy",
        "generalization_gap_accuracy",
        "test_f1_weighted",
        "test_mcc",
        "roc_auc_macro",
        "roc_auc_weighted",
        "roc_auc_ovo",
        "confusion_matrix",
    ]
    assert metrics["class_names"] == CLASS_NAMES
    assert metrics["train_size"] == TRAIN_SIZE
    assert np.asarray(metrics["confusion_matrix"]).shape == (len(CLASS_NAMES), len(CLASS_NAMES))


@pytest.mark.parametrize("name", ["factorial_effects.json", "factorial_effects_mcc.json"])
def test_factorial_effects_follow_the_pipeline_means(run_dir: Path, name: str) -> None:
    effects = read(run_dir / name)

    assert list(effects) == [
        "metric",
        "pipelines",
        "pipeline_std",
        "trim_main_effect",
        "norm_main_effects",
        "trim_x_norm_interactions",
    ]
    cells = effects["pipelines"]
    expected_trim = np.mean(
        [cells[f"main|{norm}"] - cells[f"pad|{norm}"] for norm in ("none", "global_z", "instance_z", "point_z")]
    )
    assert list(effects["trim_main_effect"]) == ["effect", "noise"]
    assert effects["trim_main_effect"]["effect"] == pytest.approx(expected_trim)
    assert list(effects["norm_main_effects"]) == ["global_z", "instance_z", "point_z"]
    assert effects["norm_main_effects"]["global_z"]["effect"] == pytest.approx(
        np.mean([cells["pad|global_z"] - cells["pad|none"], cells["main|global_z"] - cells["main|none"]])
    )
    assert effects["trim_x_norm_interactions"]["point_z"]["effect"] == pytest.approx(
        (cells["main|point_z"] - cells["main|none"]) - (cells["pad|point_z"] - cells["pad|none"])
    )
    assert list(effects["trim_x_norm_interactions"]["point_z"]) == ["effect", "noise"]


def test_attribution_run_writes_scores_phase_shares_and_normalization_tables(run_dir: Path) -> None:
    xai = run_dir / "xai"

    for name in ATTRIBUTION_FILES:
        record = load_attributions(xai / name)
        assert list(record) == ["method", "attribution", "indices", "classes", "windows"]
        expected = (PHASE_BOUNDARIES["POST"][1] if "pad" in name else MAIN_LENGTH) // WINDOW_WIDTH
        assert record["attribution"].shape[1:] == (len(CHANNEL_COLUMNS), expected)
        assert record["attribution"].shape[0] == len(record["indices"]) == len(record["classes"])
        assert len(record["classes"]) <= MAX_PER_CLASS * len(CLASS_NAMES)
    shares = pd.read_csv(xai / "phase_shares.csv")
    assert list(shares.columns) == [
        "pipeline",
        "method",
        "quality_class",
        "n",
        "PRE",
        "MAIN",
        "POST",
        "PRE|MAIN",
        "MAIN|POST",
    ]
    quartiles = pd.read_csv(xai / "normalization_quartiles.csv")
    assert list(quartiles.columns) == ["quality_class", "timestep", "q25", "median", "q75", "n", "norm", "channel"]
    ratios = pd.read_csv(xai / "separation_ratios.csv")
    assert list(ratios.columns) == ["channel", "none", "global_z", "instance_z", "point_z"]
    with np.load(xai / "burnt_spot_curves.npz") as curves:
        assert sorted(curves.files) == ["main_global_z_mean", "main_global_z_n", "pad_global_z_mean", "pad_global_z_n"]
        assert curves["pad_global_z_mean"].shape == (len(CHANNEL_COLUMNS), PHASE_BOUNDARIES["POST"][1])
        assert 1 <= int(curves["main_global_z_n"]) <= MAX_PER_CLASS


@pytest.fixture(scope="module")
def figure_data(run_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[list[Path], Path]:
    out_dir = tmp_path_factory.mktemp("figure_data")
    written = export_figure_data.export_figure_data(run_dir, out_dir, xai_dir=run_dir / "xai")
    return written, out_dir


def test_figure_data_tables_keep_their_names_and_columns(figure_data: tuple[list[Path], Path]) -> None:
    written, out_dir = figure_data

    assert [path.name for path in written] == [
        "primary_metrics.csv",
        "generalization_gap.csv",
        "confusion_matrices.csv",
        "attribution_mean_occlusion.csv",
        "normalization_force.csv",
        "attribution_curves_burnt_spot.csv",
    ]
    columns = {path.name: list(pd.read_csv(path).columns) for path in written}
    assert columns["primary_metrics.csv"] == ["metric", "trim", "norm", "mean", "min", "max", "baseline"]
    assert columns["generalization_gap.csv"] == ["metric", "trim", "norm", "mean", "min", "max"]
    assert columns["confusion_matrices.csv"] == [
        "trim",
        "norm",
        "true_class",
        "predicted_class",
        "count",
        "share",
        "share_min",
        "share_max",
    ]
    assert columns["attribution_mean_occlusion.csv"] == [
        "trim",
        "quality_class",
        "channel",
        "window_start",
        "window_end",
        "attribution",
        "n",
    ]
    assert columns["normalization_force.csv"] == ["norm", "quality_class", "timestep", "q25", "median", "q75"]
    assert columns["attribution_curves_burnt_spot.csv"] == [
        "method",
        "trim",
        "channel",
        "timestep",
        "window_start",
        "window_end",
        "mean_signal",
        "attribution",
        "n",
    ]
    assert all(path.parent == out_dir for path in written)


def test_burnt_spot_curve_table_maps_every_timestep_to_its_window(figure_data: tuple[list[Path], Path]) -> None:
    _, out_dir = figure_data

    table = pd.read_csv(out_dir / "attribution_curves_burnt_spot.csv")

    n_timesteps = PHASE_BOUNDARIES["POST"][1]
    assert len(table) == 2 * 2 * len(CHANNEL_COLUMNS) * n_timesteps
    assert list(table["method"].unique()) == ["lime", "occlusion"]
    assert list(table["trim"].unique()) == ["pad", "main"]
    pad = table[
        (table["trim"] == "pad") & (table["channel"] == table["channel"].iloc[0]) & (table["method"] == "lime")
    ]
    assert list(pad["timestep"]) == list(range(n_timesteps))
    assert not pad["window_start"].isna().any()
    assert list(pad["window_start"][: WINDOW_WIDTH + 1]) == [0.0] * WINDOW_WIDTH + [float(WINDOW_WIDTH)]
    assert list(pad["window_end"][: WINDOW_WIDTH + 1]) == [float(WINDOW_WIDTH)] * WINDOW_WIDTH + [2.0 * WINDOW_WIDTH]
    main = table[
        (table["trim"] == "main") & (table["channel"] == table["channel"].iloc[0]) & (table["method"] == "lime")
    ]
    assert main["window_start"].isna().sum() == PRE_PHASE_LENGTH + POST_PHASE_LENGTH
    assert main["attribution"].isna().sum() == PRE_PHASE_LENGTH + POST_PHASE_LENGTH
    assert main["window_start"].isna().iloc[:PRE_PHASE_LENGTH].all()
    assert main["window_start"].isna().iloc[-POST_PHASE_LENGTH:].all()
    assert list(main["window_start"].iloc[PRE_PHASE_LENGTH : PRE_PHASE_LENGTH + WINDOW_WIDTH + 1]) == [
        float(PRE_PHASE_LENGTH)
    ] * WINDOW_WIDTH + [float(PRE_PHASE_LENGTH + WINDOW_WIDTH)]
    assert table["n"].nunique() <= 2


def test_mean_occlusion_table_has_one_row_per_class_channel_and_window(figure_data: tuple[list[Path], Path]) -> None:
    _, out_dir = figure_data

    table = pd.read_csv(out_dir / "attribution_mean_occlusion.csv")

    n_pad = PHASE_BOUNDARIES["POST"][1] // WINDOW_WIDTH
    n_main = MAIN_LENGTH // WINDOW_WIDTH
    per_group = table.groupby(["trim", "quality_class", "channel"]).size()
    assert set(per_group.xs("pad", level="trim")) == {n_pad}
    assert set(per_group.xs("main", level="trim")) == {n_main}
    main = table[table["trim"] == "main"]
    assert main["window_start"].min() == PRE_PHASE_LENGTH
    assert main["window_end"].max() == PHASE_BOUNDARIES["POST"][1] - POST_PHASE_LENGTH
    assert list(table["trim"].unique()) == ["pad", "main"]


def test_figure_tables_render_to_the_six_result_figures(figure_data: tuple[list[Path], Path], tmp_path: Path) -> None:
    _, data_dir = figure_data

    rendered = run_figures.render_figures(data_dir, tmp_path / "figures")

    assert [path.name for path in rendered] == [f"{stem}.png" for stem in result_figures.FIGURES]
    assert all(path.stat().st_size > 0 for path in rendered)


def figure_of(stem: str, data_dir: Path) -> Figure:
    fig = result_figures.FIGURES[stem](read_table(data_dir, stem))
    plt.close(fig)
    return fig


def test_attribution_figure_titles_carry_the_weld_counts_of_each_class(figure_data: tuple[list[Path], Path]) -> None:
    _, data_dir = figure_data
    table = pd.read_csv(data_dir / "attribution_mean_occlusion.csv")

    fig = figure_of("attribution_mean_occlusion", data_dir)

    classes = sorted(table["quality_class"].unique())
    titles = [ax.get_title() for ax in fig.axes[: len(classes)]]
    assert len(fig.axes) == len(CHANNEL_COLUMNS) * len(classes)
    assert [title.split("\n")[0] for title in titles] == classes
    for title, name in zip(titles, classes, strict=True):
        counts = table[table["quality_class"] == name].groupby("trim")["n"].first().to_dict()
        assert (
            title
            == f"{name}\n$n_\\mathrm{{pad}} = {counts.get('pad', 0)}$\n$n_\\mathrm{{MAIN}} = {counts.get('main', 0)}$"
        )
    assert [ax.get_ylabel() for ax in fig.axes[:: len(classes)]] == [
        "Attribution $s$",
        "Attribution $F$",
        "Attribution $R$",
    ]
    assert [ax.get_xlabel() for ax in fig.axes[-len(classes) :]] == ["Timestep"] * len(classes)
    assert {ax.get_xlim() for ax in fig.axes} == {(0.0, float(PHASE_BOUNDARIES["POST"][1]))}
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["pad (all phases)", "MAIN window"]


def test_result_figures_keep_their_panel_layout(figure_data: tuple[list[Path], Path]) -> None:
    _, data_dir = figure_data

    primary = figure_of("primary_metrics", data_dir)
    gap = figure_of("generalization_gap", data_dir)
    confusion = figure_of("confusion_matrices", data_dir)
    force = figure_of("normalization_force", data_dir)
    curves = figure_of("attribution_curves_burnt_spot", data_dir)

    assert [ax.get_ylabel() for ax in primary.axes] == [
        "Balanced Accuracy\n(truncated)",
        "F1-Macro\n(truncated)",
        "MCC\n(truncated)",
    ]
    assert [text.get_text() for text in primary.legends[0].get_texts()] == [
        "pad (all phases)",
        "MAIN window",
        "Range of the 5 seeds",
        "Baseline: majority class per weld point",
    ]
    assert [ax.get_ylabel() for ax in gap.axes] == [
        "Generalization gap\nBalanced Accuracy",
        "Generalization gap\nF1-Macro",
        "Generalization gap\nMCC",
    ]
    assert len(confusion.axes) == 9
    assert [ax.get_ylabel() for ax in confusion.axes[::4]] == [
        "pad (all phases)\nTrue class",
        "MAIN window\nTrue class",
        "",
    ]
    assert [ax.get_title() for ax in force.axes] == ["none (N1)", "global z (N2)", "instance z (N3)", "point z (N4)"]
    assert [text.get_text() for text in force.legends[0].get_texts()] == [
        "OK",
        "Surface Defect",
        "Burnt Spot",
        "Critical Error",
    ]
    assert [ax.get_title().split("\n")[0] for ax in curves.axes[:4]] == [
        "LIME pad",
        "LIME MAIN",
        "Occlusion pad",
        "Occlusion MAIN",
    ]
    assert len(curves.axes) == 14


def test_manifest_records_the_run_and_each_pipeline(run_dir: Path) -> None:
    manifest = read(run_dir / "run_manifest.json")

    entry = manifest["runs"][0]
    assert list(entry) == [
        "status",
        "started_at",
        "train_size",
        "pipelines",
        "seeds",
        "git_commit",
        "git_clean",
        "python",
        "packages",
        "blas",
        "finished_at",
        "peak_rss_mb",
    ]
    assert (entry["status"], entry["train_size"], entry["pipelines"]) == (
        "completed",
        TRAIN_SIZE,
        pipelines.PIPELINE_IDS,
    )
    assert list(manifest["pipelines"]) == pipelines.PIPELINE_IDS
    assert list(manifest["pipelines"]["pad_align"]) == ["status", "started_at", "seeds", "runtime_s"]


def test_a_second_run_skips_finished_pipelines_and_keeps_every_result_file(run_dir: Path) -> None:
    results = [path for path in run_dir.rglob("*") if path.is_file() and path.name != "run_manifest.json"]
    before = {path: path.read_bytes() for path in results if path.suffix not in IMAGE_SUFFIXES}

    run_axis1.main(["--run-dir", str(run_dir), "--train-size", str(TRAIN_SIZE)])

    assert {path: path.read_bytes() for path in before} == before
    manifest = read(run_dir / "run_manifest.json")
    assert [entry["status"] for entry in manifest["runs"]] == ["completed", "completed"]


def test_a_run_over_another_train_size_is_refused(run_dir: Path) -> None:
    with pytest.raises(FileExistsError, match="belongs to a run with another train size"):
        run_axis1.main(["--run-dir", str(run_dir), "--train-size", str(TRAIN_SIZE + 1)])


@pytest.mark.parametrize("manifest_text", ["{}", "[]", "null"])
def test_results_without_a_usable_manifest_block_the_run(tmp_path: Path, manifest_text: str) -> None:
    (tmp_path / "pad_align").mkdir()
    (tmp_path / "pad_align" / "metrics.json").write_text("{}", encoding="utf-8")
    (tmp_path / "run_manifest.json").write_text(manifest_text, encoding="utf-8")

    with pytest.raises(FileExistsError, match=r"holds results for \['pad_align'\] that this run cannot continue"):
        run_axis1.main(["--run-dir", str(tmp_path), "--train-size", str(TRAIN_SIZE)])

    assert not (tmp_path / "training.log").exists()


def test_current_split_bundle_is_loaded_instead_of_rebuilt(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("population rebuilt")

    monkeypatch.setattr(population_bundle, "load_pooled_population", refuse)

    bundle = population_bundle.get_or_create_split_bundle(
        pooled_datasets()[POOLED_DATASET], frozen_split_dir(), RANDOM_STATE
    )

    assert list(bundle.classes_raw) == CLASS_NAMES
    assert len(bundle.y_train) + len(bundle.y_test) == N_CASES
    assert bundle.X_train.shape[1] == len(CHANNEL_COLUMNS)
