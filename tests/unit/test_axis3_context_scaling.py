from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from axes.axis3_heterogeneity import export_figure_data, run_context_scaling
from axes.axis3_heterogeneity.core import context_scaling as cs
from axes.axis3_heterogeneity.core import training_base
from axes.axis3_heterogeneity.core.artifact_layout import LEVEL_TABLE, POOLED_SUBDIR, PREDICTIONS_FILE
from axes.axis3_heterogeneity.core.training_base import classes_after_drop
from axes.axis3_heterogeneity.core.training_base_io import MAJORITY_ESTIMATOR, TrainingBase, training_base_id
from lib.columns import CHANNEL_COLUMNS
from lib.constants import SAMPLE_ID_COLUMN
from lib.io import METRICS_FILE
from lib.splits.axis3 import (
    CRITICAL_ERROR_LABEL,
    DEFECT_GROUP_COL,
    FOUR_CLASSES,
    GLOBAL_CUT,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    MATERIAL_GROUP_COL,
    MATERIAL_GROUPS,
    SPLITS_KIND,
    TEST_LABEL,
    THICKNESS_LABELS,
    TRAIN_LABEL,
)
from lib.splits.axis3.layout import DHI_KIND, DM_KIND, POOLS_KIND

OK = "OK"
SURFACE = "Surface Defect"
BURNT = "Burnt Spot"
CRITICAL = "Critical Error"
SYNTHETIC_SMALLEST = {LEVEL_DHI: 1_000_000, LEVEL_DM: 500_000, LEVEL_DLO: 150_000}

EXCLUSIONS = """
[metadata]
columns = []
keywords = []

[axis2]
columns = []
"""


class FakeScalingClassifier:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.n_estimators = 1
        self.inference_config_ = SimpleNamespace(MAX_NUMBER_OF_SAMPLES=1_000_000, SUBSAMPLE_SAMPLES=None)
        self.classes_: np.ndarray = np.arange(len(FOUR_CLASSES))

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> FakeScalingClassifier:
        self.classes_ = np.unique(y)
        self.executor_ = SimpleNamespace(ensemble_members=[SimpleNamespace(X_train=np.zeros((len(X), 1)))])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        rng = np.random.default_rng(self.seed + len(X))
        scores = np.full((len(X), len(self.classes_)), 0.1)
        signal = X.iloc[:, 0].to_numpy(dtype=int) % len(self.classes_)
        for row_idx, class_pos in enumerate(signal):
            flip = int(rng.integers(0, 5) == 0)
            target_pos = (class_pos + flip) % len(self.classes_)
            scores[row_idx, target_pos] = 0.7
        return scores / scores.sum(axis=1, keepdims=True)


def write_synthetic_axis3_fixtures(root: Path) -> Path:
    data_dir = root / "data"
    exclusions = root / "exclusions.toml"
    exclusions.write_text(EXCLUSIONS, encoding="utf-8")

    global_dir = data_dir / "axis3" / GLOBAL_CUT
    for kind in (POOLS_KIND, SPLITS_KIND, DM_KIND, DHI_KIND):
        (global_dir / kind).mkdir(parents=True, exist_ok=True)

    train_parts: dict[tuple[str, str], pd.DataFrame] = {}
    test_parts: dict[tuple[str, str], pd.DataFrame] = {}
    next_id = 0
    for material in MATERIAL_GROUPS:
        for tbin in THICKNESS_LABELS:
            train_counts = (
                {OK: 280, SURFACE: 20, BURNT: 12, CRITICAL: 8}
                if tbin == "t1"
                else {OK: 100, SURFACE: 10, BURNT: 5, CRITICAL: 5}
            )
            test_counts = {OK: 6, SURFACE: 2, BURNT: 2, CRITICAL: 2}
            train_labels = [label for label, count in train_counts.items() for _ in range(count)]
            test_labels = [label for label, count in test_counts.items() for _ in range(count)]
            all_labels = train_labels + test_labels
            n_pool = len(all_labels)
            ids = [f"{material}_{tbin}_{next_id + i}" for i in range(n_pool)]
            next_id += n_pool
            codes = [FOUR_CLASSES.index(label) for label in all_labels]
            pool = pd.DataFrame(
                {
                    SAMPLE_ID_COLUMN: ids,
                    DEFECT_GROUP_COL: all_labels,
                    MATERIAL_GROUP_COL: material,
                    "total_thickness": [1.0 + 0.1 * code for code in codes],
                    "point": [f"p{i % 3}" for i in range(n_pool)],
                    "factory": "A",
                    "thickness_bin_global": tbin,
                    "thickness_bin_local": tbin,
                    **{
                        channel: [np.array([float(code)], dtype=np.float32) for code in codes]
                        for channel in CHANNEL_COLUMNS
                    },
                }
            )
            pool.to_parquet(global_dir / POOLS_KIND / f"pool_{material}_{tbin}.parquet", index=False)

            n_train = len(train_labels)
            train_df = pool.iloc[:n_train].copy()
            test_df = pool.iloc[n_train:].copy()
            train_parts[(material, tbin)] = train_df
            test_parts[(material, tbin)] = test_df
            train_df[[SAMPLE_ID_COLUMN]].to_parquet(
                global_dir / SPLITS_KIND / f"manifest_{material}_{tbin}_{TRAIN_LABEL}.parquet", index=False
            )
            test_df[[SAMPLE_ID_COLUMN]].to_parquet(
                global_dir / SPLITS_KIND / f"manifest_{material}_{tbin}_{TEST_LABEL}.parquet", index=False
            )

    for material in MATERIAL_GROUPS:
        for split_label, parts in ((TRAIN_LABEL, train_parts), (TEST_LABEL, test_parts)):
            dm_df = pd.concat([parts[(material, tbin)] for tbin in THICKNESS_LABELS], ignore_index=True)
            dm_df.to_parquet(global_dir / DM_KIND / f"{material}_{split_label}.parquet", index=False)
            dm_df[[SAMPLE_ID_COLUMN]].to_parquet(
                global_dir / SPLITS_KIND / f"manifest_dm_{material}_{split_label}.parquet", index=False
            )

    for split_label, parts in ((TRAIN_LABEL, train_parts), (TEST_LABEL, test_parts)):
        dhi_df = pd.concat(list(parts.values()), ignore_index=True)
        dhi_df.to_parquet(global_dir / DHI_KIND / f"{split_label}.parquet", index=False)
        dhi_df[[SAMPLE_ID_COLUMN]].to_parquet(
            global_dir / SPLITS_KIND / f"manifest_dhi_{split_label}.parquet", index=False
        )

    return exclusions


def fake_catch22_extract(
    path: Path, cache_path: Path, keep: np.ndarray | None, n_rows: int, n_jobs: int
) -> tuple[np.ndarray, list[str]]:
    frame = pd.read_parquet(path, columns=[DEFECT_GROUP_COL])
    if keep is not None:
        frame = frame.iloc[keep]
    codes = pd.Categorical(frame[DEFECT_GROUP_COL], categories=FOUR_CLASSES).codes.astype(float)
    return np.column_stack([codes, codes + 1.0]), ["c22_0", "c22_1"]


def imbalanced_labels(counts: dict[str, int]) -> np.ndarray:
    return np.array([label for label, count in counts.items() for _ in range(count)], dtype=object)


def test_context_scaling_schedule_uses_five_doubling_sizes_three_seeds_and_floors() -> None:
    runs = cs.context_scaling_runs(SYNTHETIC_SMALLEST)

    assert [run.n_train_rows for run in runs] == [50_000, 100_000, 200_000, 400_000, 800_000]
    assert all(run.seeds == (40, 42, 44) for run in runs)
    assert [run.minimum_per_class for run in runs] == [5, 10, 10, 10, 10]
    assert cs.levels_for_size(50_000, SYNTHETIC_SMALLEST) == [LEVEL_DHI, LEVEL_DM, LEVEL_DLO]
    assert cs.levels_for_size(100_000, SYNTHETIC_SMALLEST) == [LEVEL_DHI, LEVEL_DM, LEVEL_DLO]
    assert cs.levels_for_size(200_000, SYNTHETIC_SMALLEST) == [LEVEL_DHI, LEVEL_DM]
    assert cs.levels_for_size(400_000, SYNTHETIC_SMALLEST) == [LEVEL_DHI, LEVEL_DM]
    assert cs.levels_for_size(800_000, SYNTHETIC_SMALLEST) == [LEVEL_DHI]
    assert len(runs[0].training_bases) == 10
    assert len(runs[2].training_bases) == 4
    assert runs[4].training_bases == ("dhi",)


def test_class_allocation_applies_floor_without_overdrawing_and_sums_exactly() -> None:
    counts = {OK: 9_800, SURFACE: 140, BURNT: 56, CRITICAL: 4}

    proportional = cs.class_allocation(counts, 2_500, minimum_per_class=0)
    lifted_five = cs.class_allocation(counts, 2_500, minimum_per_class=5)
    lifted_ten = cs.class_allocation(counts, 2_500, minimum_per_class=10)

    assert proportional[CRITICAL] == 1
    assert lifted_five[CRITICAL] == 4
    assert lifted_ten[CRITICAL] == 4
    assert sum(lifted_five.values()) == 2_500
    assert sum(lifted_ten.values()) == 2_500

    larger_rare = {OK: 9_800, SURFACE: 140, BURNT: 40, CRITICAL: 20}
    take_five = cs.class_allocation(larger_rare, 2_500, minimum_per_class=5)
    take_ten = cs.class_allocation(larger_rare, 2_500, minimum_per_class=10)
    assert take_five[CRITICAL] == 5
    assert take_ten[CRITICAL] == 10
    assert sum(take_five.values()) == 2_500
    assert sum(take_ten.values()) == 2_500
    assert cs.lifted_classes(larger_rare, 2_500, minimum_per_class=10) == [CRITICAL]


def test_stratified_positions_respects_floor_and_seed_determinism() -> None:
    labels = imbalanced_labels({OK: 940, SURFACE: 40, BURNT: 10, CRITICAL: 10})

    pos_a = cs.stratified_positions(labels, 200, seed=40, minimum_per_class=5)
    pos_a_repeat = cs.stratified_positions(labels, 200, seed=40, minimum_per_class=5)
    pos_b = cs.stratified_positions(labels, 200, seed=42, minimum_per_class=5)

    np.testing.assert_array_equal(pos_a, pos_a_repeat)
    assert not np.array_equal(pos_a, pos_b)
    assert len(pos_a) == 200
    drawn_counts = pd.Series(labels[pos_a]).value_counts().to_dict()
    assert drawn_counts[CRITICAL] == 5
    assert drawn_counts[BURNT] == 5


def test_class_allocation_rejects_requests_above_available_rows() -> None:
    with pytest.raises(ValueError, match="available"):
        cs.class_allocation({OK: 100, CRITICAL: 5}, 106, minimum_per_class=5)


def test_run_context_scaling_orchestrates_five_sizes_three_seeds_and_floors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    draw_calls: list[tuple[str, int, int, int]] = []
    run_calls: list[tuple[str, int, int, tuple[str, ...]]] = []

    def fake_draw_train_ids(
        base: TrainingBase, cut: str, n_rows: int, seed: int, minimum_per_class: int
    ) -> cs.ContextDraw:
        base_id = training_base_id(base)
        draw_calls.append((base_id, n_rows, seed, minimum_per_class))
        return cs.ContextDraw(
            sample_ids={f"{base_id}_{seed}_{n_rows}"},
            class_counts={OK: n_rows - 1, CRITICAL: 1},
            lifted_classes=[CRITICAL] if base.level == LEVEL_DLO else [],
        )

    def fake_run_base(
        base: TrainingBase,
        cut: str,
        seed: int,
        out_dir: Path,
        n_train_rows: int | None,
        n_jobs: int,
        fit_mode: str,
        feature_space: str,
        train_restrict_ids: set[str] | None = None,
        predict_train: bool = False,
        classes: tuple[str, ...] = tuple(FOUR_CLASSES),
        estimator: str = "tabpfn",
    ) -> tuple[dict[str, object], pd.DataFrame]:
        base_id = training_base_id(base)
        run_calls.append((base_id, int(n_train_rows or 0), seed, tuple(classes)))
        out_dir.mkdir(parents=True, exist_ok=True)
        seed_offset = {40: 0, 42: 1, 44: 2}[seed]
        n_correct = 2 + seed_offset
        y_true = np.array([0, 1, 2, 3])
        y_pred = np.array([y_true[i] if i < n_correct else (y_true[i] + 1) % 4 for i in range(4)])
        predictions = pd.DataFrame(
            {
                SAMPLE_ID_COLUMN: [f"t{i}" for i in range(4)],
                "y_true": y_true,
                "y_pred": y_pred,
                **{f"proba_{name.replace(' ', '_')}": np.full(4, 0.25) for name in FOUR_CLASSES},
            }
        )
        predictions.to_parquet(out_dir / PREDICTIONS_FILE, index=False)
        metrics = {"training_base": base_id, "n_train": n_train_rows, "classes": list(classes)}
        (out_dir / METRICS_FILE).write_text(json.dumps(metrics), encoding="utf-8")
        return metrics, predictions

    measured_cuts: list[str] = []

    def fake_measure_smallest(cut: str) -> dict[str, int]:
        measured_cuts.append(cut)
        return dict(SYNTHETIC_SMALLEST)

    monkeypatch.setattr(cs, "measure_smallest_train_rows", fake_measure_smallest)
    monkeypatch.setattr(cs, "draw_train_ids", fake_draw_train_ids)
    monkeypatch.setattr(cs, "run_base", fake_run_base)

    run_dir = tmp_path / "scaling_run"
    curve = run_context_scaling.run_context_scaling(run_dir=run_dir)

    assert measured_cuts == [GLOBAL_CUT]
    assert len(draw_calls) == (10 + 10 + 4 + 4 + 1) * 3
    assert len(run_calls) == len(draw_calls)
    assert {n for _, n, _, _ in draw_calls} == {50_000, 100_000, 200_000, 400_000, 800_000}
    assert {s for _, _, s, _ in draw_calls} == {40, 42, 44}
    floors_by_size = {n: {floor for _, rn, _, floor in draw_calls if rn == n} for n in cs.CONTEXT_SIZES}
    assert floors_by_size == {50_000: {5}, 100_000: {10}, 200_000: {10}, 400_000: {10}, 800_000: {10}}

    assert list(curve.columns) == export_figure_data.CONTEXT_SCALING_COLUMNS
    assert len(curve) == 11
    assert (curve["n_draws"] == 3).all()
    assert (curve["low"] < curve["mean"]).all()
    assert (curve["mean"] < curve["high"]).all()
    assert (run_dir / cs.CONTEXT_SCALING_CURVE_FILE).exists()


def test_run_context_scaling_end_to_end_on_synthetic_pools_and_fake_classifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exclusions = write_synthetic_axis3_fixtures(tmp_path)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("METADATA_EXCLUSIONS_FILE", str(exclusions))
    monkeypatch.setattr(
        training_base, "build_training_base_classifier", lambda seed, fit_mode: FakeScalingClassifier(seed)
    )
    monkeypatch.setattr(training_base, "get_or_extract_catch22_split", fake_catch22_extract)

    main_run_dir = tmp_path / "main_run"
    pooled = main_run_dir / POOLED_SUBDIR
    pooled.mkdir(parents=True)
    pd.DataFrame(
        [
            {"level": level, MATERIAL_GROUP_COL: "all", "balanced_accuracy": 0.72 - 0.01 * i}
            for i, level in enumerate((LEVEL_DHI, LEVEL_DM, LEVEL_DLO))
        ]
    ).to_csv(pooled / f"{LEVEL_TABLE}.csv", index=False)
    dhi_dir = main_run_dir / "dhi"
    dhi_dir.mkdir(parents=True)
    (dhi_dir / METRICS_FILE).write_text(json.dumps({"n_train": 1320}), encoding="utf-8")

    run_dir = tmp_path / "scaling_synth"
    smallest = cs.measure_smallest_train_rows(GLOBAL_CUT)
    assert smallest == {LEVEL_DHI: 1320, LEVEL_DM: 440, LEVEL_DLO: 120}

    curve = run_context_scaling.run_context_scaling(
        run_dir=run_dir,
        context_sizes=(50, 100, 200, 400, 800),
        smallest_train_rows=smallest,
        small_size=50,
        main_run_dir=main_run_dir,
        n_jobs=1,
    )

    assert list(curve.columns) == export_figure_data.CONTEXT_SCALING_COLUMNS
    dhi_rows = curve[curve["level"] == LEVEL_DHI]
    assert list(dhi_rows["n_train_rows"]) == [50, 100, 200, 400, 800, 1320]
    assert list(dhi_rows["n_draws"]) == [3, 3, 3, 3, 3, 1]
    assert list(curve[curve["level"] == LEVEL_DM]["n_train_rows"]) == [50, 100, 200, 400]
    assert list(curve[curve["level"] == LEVEL_DLO]["n_train_rows"]) == [50, 100]

    overview_50 = json.loads(
        (run_dir / "n50" / "seed40" / cs.CONTEXT_SCALING_OVERVIEW_FILE).read_text(encoding="utf-8")
    )
    assert overview_50["minimum_rows_per_class"] == 5
    assert overview_50["class_counts"]["dlo_ahss_t2"]["Critical Error"] == 5
    overview_100 = json.loads(
        (run_dir / "n100" / "seed40" / cs.CONTEXT_SCALING_OVERVIEW_FILE).read_text(encoding="utf-8")
    )
    assert overview_100["minimum_rows_per_class"] == 10
    assert overview_100["class_counts"]["dlo_ahss_t2"]["Critical Error"] == 5
    assert overview_100["class_counts"]["dlo_ahss_t1"]["Critical Error"] == 8

    exported = export_figure_data.context_scaling_data(run_dir / cs.CONTEXT_SCALING_CURVE_FILE, main_run_dir)
    assert "main_run" in exported.columns
    assert len(exported) == 12


def test_dry_run_writes_overviews_without_fitting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    measured_cuts: list[str] = []

    def fake_measure_smallest(cut: str) -> dict[str, int]:
        measured_cuts.append(cut)
        return dict(SYNTHETIC_SMALLEST)

    monkeypatch.setattr(cs, "measure_smallest_train_rows", fake_measure_smallest)
    monkeypatch.setattr(
        cs,
        "draw_train_ids",
        lambda base, cut, n_rows, seed, floor: cs.ContextDraw({f"{training_base_id(base)}_{seed}"}, {OK: n_rows}, []),
    )
    monkeypatch.setattr(
        run_context_scaling,
        "run_experiment",
        lambda **kwargs: pytest.fail("dry_run must not call run_experiment"),
    )

    run_dir = tmp_path / "dry"
    curve = run_context_scaling.run_context_scaling(run_dir=run_dir, dry_run=True)

    assert measured_cuts == [GLOBAL_CUT]
    assert curve.empty
    assert list(curve.columns) == export_figure_data.CONTEXT_SCALING_COLUMNS
    assert (run_dir / "n50000" / "seed40" / cs.CONTEXT_SCALING_OVERVIEW_FILE).exists()
    assert (run_dir / "n800000" / "seed44" / cs.CONTEXT_SCALING_OVERVIEW_FILE).exists()


def test_drop_class_no_ce_filters_consistently_and_scores_three_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exclusions = write_synthetic_axis3_fixtures(tmp_path)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("METADATA_EXCLUSIONS_FILE", str(exclusions))

    class PerfectThreeClassClassifier(FakeScalingClassifier):
        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            proba = np.zeros((len(X), len(self.classes_)), dtype=float)
            signal = X.iloc[:, 0].to_numpy(dtype=int)
            for row_idx, code in enumerate(signal):
                class_pos = int(np.flatnonzero(self.classes_ == code)[0])
                proba[row_idx, class_pos] = 1.0
            return proba

    monkeypatch.setattr(
        training_base, "build_training_base_classifier", lambda seed, fit_mode: PerfectThreeClassClassifier(seed)
    )
    monkeypatch.setattr(training_base, "get_or_extract_catch22_split", fake_catch22_extract)

    three_classes = classes_after_drop([CRITICAL_ERROR_LABEL])
    run_dir = tmp_path / "scaling_no_ce"
    curve = run_context_scaling.run_context_scaling(
        run_dir=run_dir,
        context_sizes=(50, 100),
        seeds=(40, 42, 44),
        smallest_train_rows=cs.measure_smallest_train_rows(GLOBAL_CUT),
        small_size=50,
        classes=three_classes,
        n_jobs=1,
    )

    assert curve["mean"].tolist() == pytest.approx([1.0] * len(curve))
    assert curve["n_draws"].tolist() == [3] * len(curve)
    assert set(curve["n_train_rows"]) == {50, 100}

    overview = json.loads((run_dir / "n50" / "seed40" / cs.CONTEXT_SCALING_OVERVIEW_FILE).read_text(encoding="utf-8"))
    assert overview["classes"] == list(three_classes)
    assert overview["class_counts"]["dlo_ahss_t2"][CRITICAL_ERROR_LABEL] == 5

    ce_code = FOUR_CLASSES.index(CRITICAL_ERROR_LABEL)
    dhi_metrics = json.loads((run_dir / "n50" / "seed40" / "dhi" / METRICS_FILE).read_text(encoding="utf-8"))
    dhi_preds = pd.read_parquet(run_dir / "n50" / "seed40" / "dhi" / PREDICTIONS_FILE)
    assert dhi_metrics["classes"] == list(three_classes)
    assert dhi_metrics["n_train"] == 50 - overview["class_counts"]["dhi"][CRITICAL_ERROR_LABEL]
    assert ce_code not in set(dhi_preds["y_true"])
    assert (dhi_preds["proba_Critical_Error"] == 0.0).all()


def test_cli_no_ce_uses_no_ce_default_root_and_rejects_baselines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    seen: dict[str, object] = {}

    def fake_run_context_scaling(**kwargs: object) -> pd.DataFrame:
        seen.update(kwargs)
        return pd.DataFrame(columns=cs.CONTEXT_SCALING_COLUMNS)

    monkeypatch.setattr(run_context_scaling, "run_context_scaling", fake_run_context_scaling)
    run_context_scaling.main(["--drop-class", CRITICAL_ERROR_LABEL, "--dry-run"])

    run_dir = seen["run_dir"]
    assert isinstance(run_dir, Path)
    assert run_dir.name.startswith("context_scaling_no_ce_")
    assert seen["classes"] == ("OK", "Burnt Spot", "Surface Defect")
    assert seen["dry_run"] is True

    with pytest.raises(ValueError, match="baselines need all four classes"):
        run_context_scaling.main(["--estimator", MAJORITY_ESTIMATOR, "--drop-class", CRITICAL_ERROR_LABEL])


def test_seam_guards_and_incomplete_aggregation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_base_fn = cs.make_run_base_fn({"dhi": {"a"}}, 100)
    cs.assert_seam_signature(run_base_fn)
    with pytest.raises(TypeError):
        cs.assert_seam_signature(lambda base, cut: None)
    with pytest.raises(ValueError, match="n_train_rows"):
        run_base_fn(TrainingBase(LEVEL_DHI), GLOBAL_CUT, 42, tmp_path, 50, -1, "fit_with_cache", "full")

    monkeypatch.setattr(cs, "run_base", lambda *a, **k: ({"n_train": 99}, pd.DataFrame()))
    with pytest.raises(ValueError, match="expected 100"):
        run_base_fn(TrainingBase(LEVEL_DHI), GLOBAL_CUT, 42, tmp_path, None, -1, "fit_with_cache", "full")

    broken_dir = tmp_path / "broken_root" / "n50000" / "seed40"
    broken_dir.mkdir(parents=True)
    (broken_dir / cs.CONTEXT_SCALING_OVERVIEW_FILE).write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match=cs.CONTEXT_SCALING_OVERVIEW_FILE):
        cs.aggregate_context_scaling(tmp_path / "broken_root")

    incomplete_main = tmp_path / "incomplete_main"
    pooled = incomplete_main / POOLED_SUBDIR
    pooled.mkdir(parents=True)
    pd.DataFrame([{"level": LEVEL_DHI, MATERIAL_GROUP_COL: "all", "balanced_accuracy": 0.7}]).to_csv(
        pooled / f"{LEVEL_TABLE}.csv", index=False
    )
    with pytest.raises(ValueError, match="n_train"):
        cs.main_run_dhi_record(incomplete_main, FOUR_CLASSES)
