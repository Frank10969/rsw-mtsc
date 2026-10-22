from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("resource")

from axes.axis2_architecture_scaling.core.cell import write_metrics
from axes.axis2_architecture_scaling.core.cell_layout import METRICS_FILE
from axes.axis3_heterogeneity.core.base_features import FEATURE_SPACE_CATCH22, FEATURE_SPACE_FULL, FEATURE_SPACE_NONE
from axes.axis3_heterogeneity.core.training_base_io import MAJORITY_ESTIMATOR, TABPFN_ESTIMATOR
from axes.axis3_heterogeneity.run_axis3 import (
    CSV_FIELDS,
    DEFAULT_TRAINING_BASES,
    RESULTS_CSV_FILE,
    RUN_STATUS_FILE,
    TrainingBaseRecord,
    add_shared_cli_args,
    assert_matching_provenance,
    build_runtime_overview,
    resolve_training_base_action,
    run_experiment,
)
from lib.constants import RANDOM_STATE
from lib.splits.axis3 import FOUR_CLASSES, GLOBAL_CUT, LOCAL_CUT, SPLITS_KIND

SEED = 42


def fake_metrics(feature_seconds=1.0, fit_seconds=2.0, predict_seconds=3.0) -> dict:
    return {"feature_seconds": feature_seconds, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds}


class RecordingRunBase:
    def __init__(self, outcomes: dict[str, Exception | dict]) -> None:
        self.outcomes = outcomes
        self.calls: list[str] = []
        self.predict_train_calls: list[bool] = []
        self.estimator_calls: list[tuple[str, str]] = []

    def __call__(
        self,
        base,
        cut,
        seed,
        out_dir,
        n_train_rows,
        n_jobs,
        fit_mode,
        feature_space,
        predict_train,
        estimator,
    ):
        training_base_id = base_to_training_base_id(base)
        self.calls.append(training_base_id)
        self.predict_train_calls.append(predict_train)
        self.estimator_calls.append((estimator, feature_space))
        outcome = self.outcomes[training_base_id]
        if isinstance(outcome, Exception):
            raise outcome
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / METRICS_FILE).write_text("{}", encoding="utf-8")
        return outcome, None


def base_to_training_base_id(base) -> str:
    from axes.axis3_heterogeneity.core.training_base_io import training_base_id

    return training_base_id(base)


def boom_run_base(*args, **kwargs):
    raise AssertionError("unexpected run_base_fn call")


def test_default_training_bases_are_the_ten_bases_deterministic_order():
    from axes.axis3_heterogeneity.core.training_base import all_bases
    from axes.axis3_heterogeneity.core.training_base_io import training_base_id

    assert list(DEFAULT_TRAINING_BASES) == [training_base_id(base) for base in all_bases()]
    assert len(DEFAULT_TRAINING_BASES) == 10


def test_plan_order_matches_the_given_training_bases_sequence(tmp_path):
    outcomes = {"dhi": fake_metrics(), "dm_ahss": fake_metrics()}
    run_base_fn = RecordingRunBase(outcomes)
    run_experiment(training_bases=["dm_ahss", "dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn)
    assert run_base_fn.calls == ["dm_ahss", "dhi"]


def test_predict_train_is_passed_through_to_run_base_fn(tmp_path):
    run_base_fn = RecordingRunBase({"dhi": fake_metrics(), "dm_ahss": fake_metrics()})
    run_experiment(training_bases=["dhi", "dm_ahss"], run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn)
    assert run_base_fn.predict_train_calls == [False, False]

    on_fn = RecordingRunBase({"dhi": fake_metrics()})
    run_experiment(
        training_bases=["dhi"],
        run_dir=tmp_path,
        seed=SEED,
        force=True,
        predict_train=True,
        run_base_fn=on_fn,
    )
    assert on_fn.predict_train_calls == [True]


def test_loop_continues_after_a_training_base_failure(tmp_path):
    outcomes = {"dhi": ValueError("boom"), "dm_ahss": fake_metrics()}
    run_base_fn = RecordingRunBase(outcomes)
    records = run_experiment(training_bases=["dhi", "dm_ahss"], run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn)
    assert run_base_fn.calls == ["dhi", "dm_ahss"]
    by_id = {r.training_base: r.status for r in records}
    assert by_id == {"dhi": "error", "dm_ahss": "ok"}


def test_a_programming_error_in_the_training_base_aborts_the_run(tmp_path):

    def wrong_signature_run_base(base, cut):
        raise AssertionError("wrong signature")

    with pytest.raises(TypeError):
        run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=wrong_signature_run_base)

    assert not (tmp_path / RESULTS_CSV_FILE).exists()
    assert not (tmp_path / RUN_STATUS_FILE).exists()


def test_unknown_training_base_is_recorded_as_error_and_loop_continues(tmp_path):
    outcomes = {"dm_ahss": fake_metrics()}
    run_base_fn = RecordingRunBase(outcomes)
    records = run_experiment(
        training_bases=["nosuchmodel", "dm_ahss"], run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn
    )
    by_id = {r.training_base: r for r in records}
    assert by_id["nosuchmodel"].status == "error"
    assert "ValueError" in by_id["nosuchmodel"].error_type
    assert by_id["dm_ahss"].status == "ok"
    assert run_base_fn.calls == ["dm_ahss"]


def test_unknown_training_base_with_stale_metrics_does_not_destroy_them(tmp_path):
    out_dir = tmp_path / "nosuchmodel"
    out_dir.mkdir(parents=True)
    (out_dir / METRICS_FILE).write_text('{"stale": true}', encoding="utf-8")
    status_path = tmp_path / RUN_STATUS_FILE
    status_path.write_text(
        json.dumps({"nosuchmodel": {"training_base": "nosuchmodel", "status": "error"}}), encoding="utf-8"
    )

    records = run_experiment(training_bases=["nosuchmodel"], run_dir=tmp_path, seed=SEED, run_base_fn=boom_run_base)
    assert records[0].status == "error"
    assert "ValueError" in records[0].error_type
    assert (out_dir / METRICS_FILE).read_text(encoding="utf-8") == '{"stale": true}'


def test_ok_training_base_with_metrics_is_skipped_on_resume(tmp_path):
    run_base_fn = RecordingRunBase({"dhi": fake_metrics()})
    run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn)

    records = run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=boom_run_base)
    assert records[0].status == "ok"


def test_error_status_training_base_is_rerun_on_resume(tmp_path):
    run_base_fn = RecordingRunBase({"dhi": ValueError("boom")})
    run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn)

    out_dir = tmp_path / "dhi"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / METRICS_FILE).write_text("{}", encoding="utf-8")

    rerun_fn = RecordingRunBase({"dhi": fake_metrics()})
    records = run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=rerun_fn)
    assert rerun_fn.calls == ["dhi"]
    assert records[0].status == "ok"


def test_force_flag_reruns_an_already_ok_training_base(tmp_path):
    run_base_fn = RecordingRunBase({"dhi": fake_metrics()})
    run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn)

    forced_fn = RecordingRunBase({"dhi": fake_metrics()})
    records = run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, force=True, run_base_fn=forced_fn)
    assert forced_fn.calls == ["dhi"]
    assert records[0].status == "ok"


def test_resolve_training_base_action_reruns_a_fresh_training_base_without_calling_run_status(tmp_path):
    should_rerun, skip_record = resolve_training_base_action(
        tmp_path / "dhi", tmp_path / RUN_STATUS_FILE, "dhi", force=False
    )
    assert should_rerun is True
    assert skip_record is None


def test_resolve_training_base_action_treats_metrics_without_a_status_entry_as_ok(tmp_path):
    out_dir = tmp_path / "dhi"
    out_dir.mkdir()
    (out_dir / METRICS_FILE).write_text("{}", encoding="utf-8")
    should_rerun, skip_record = resolve_training_base_action(out_dir, tmp_path / RUN_STATUS_FILE, "dhi", force=False)
    assert should_rerun is False
    assert skip_record.status == "ok"


def test_resolve_training_base_action_reruns_on_an_unreadable_status_entry(tmp_path):
    out_dir = tmp_path / "dhi"
    out_dir.mkdir()
    (out_dir / METRICS_FILE).write_text("{}", encoding="utf-8")
    status_path = tmp_path / RUN_STATUS_FILE
    status_path.write_text(json.dumps({"dhi": {"unexpected_shape": True}}), encoding="utf-8")
    should_rerun, skip_record = resolve_training_base_action(out_dir, status_path, "dhi", force=False)
    assert should_rerun is True
    assert skip_record is None


def test_rerun_clears_the_stale_metrics_before_restarting(tmp_path):
    out_dir = tmp_path / "dhi"
    out_dir.mkdir()
    (out_dir / METRICS_FILE).write_text('{"stale": true}', encoding="utf-8")
    status_path = tmp_path / RUN_STATUS_FILE
    status_path.write_text(json.dumps({"dhi": {"training_base": "dhi", "status": "error"}}), encoding="utf-8")

    def checking_run_base(
        base,
        cut,
        seed,
        out_dir_arg,
        n_train_rows,
        n_jobs,
        fit_mode,
        feature_space,
        predict_train,
        estimator,
    ):
        assert not (out_dir_arg / METRICS_FILE).exists()
        (out_dir_arg / METRICS_FILE).write_text("{}", encoding="utf-8")
        return fake_metrics(), None

    run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=checking_run_base)


def test_results_csv_and_run_status_have_full_schema(tmp_path):
    run_base_fn = RecordingRunBase({"dhi": fake_metrics(5.0, 6.0, 7.0)})
    run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn)

    with (tmp_path / RESULTS_CSV_FILE).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert set(rows[0]) == set(CSV_FIELDS)
    assert rows[0]["training_base"] == "dhi"
    assert rows[0]["status"] == "ok"
    assert rows[0]["fit_seconds"] == "6.0"

    status = json.loads((tmp_path / RUN_STATUS_FILE).read_text(encoding="utf-8"))
    assert status["dhi"]["status"] == "ok"
    assert status["dhi"]["predict_seconds"] == 7.0


def test_rerun_overwrites_row_instead_of_duplicating(tmp_path):
    run_experiment(
        training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=RecordingRunBase({"dhi": ValueError()})
    )
    run_experiment(
        training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=RecordingRunBase({"dhi": fake_metrics()})
    )

    with (tmp_path / RESULTS_CSV_FILE).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"


def test_build_runtime_overview_sums_phases_over_ok_training_bases_only():
    records = [
        TrainingBaseRecord("dhi", "ok", None, "t0", "t1", 10.0, 1.0, 2.0, 3.0),
        TrainingBaseRecord("dm_ahss", "error", "ValueError", "t0", "t1", 0.5, None, None, None),
        TrainingBaseRecord("dm_conv_steel", "ok", None, "t0", "t1", 20.0, 4.0, 5.0, 6.0),
    ]
    overview = build_runtime_overview(records, GLOBAL_CUT, FEATURE_SPACE_FULL)
    assert overview["n_models"] == 3
    assert overview["splits_version"] == SPLITS_KIND
    assert overview["status_counts"] == {"ok": 2, "error": 1}
    assert overview["phase_totals_s"] == {"feature_seconds": 5.0, "fit_seconds": 7.0, "predict_seconds": 9.0}
    assert overview["total_duration_s"] == 30.5


def test_build_runtime_overview_records_the_cut():
    records = [TrainingBaseRecord("dhi", "ok", None, "t0", "t1", 10.0, 1.0, 2.0, 3.0)]

    assert build_runtime_overview(records, LOCAL_CUT, FEATURE_SPACE_FULL)["cut"] == LOCAL_CUT


def test_runtime_overview_file_of_a_local_run_says_local(tmp_path):
    run_base_fn = RecordingRunBase({"dhi": fake_metrics()})
    run_experiment(training_bases=["dhi"], cut=LOCAL_CUT, run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn)

    overview = json.loads((tmp_path / "runtime_overview.json").read_text(encoding="utf-8"))
    assert overview["cut"] == LOCAL_CUT


def test_runtime_overview_file_is_written_after_a_run(tmp_path):
    run_base_fn = RecordingRunBase({"dhi": fake_metrics()})
    run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn)
    overview = json.loads((tmp_path / "runtime_overview.json").read_text(encoding="utf-8"))
    assert overview["status_counts"] == {"ok": 1}


def test_build_runtime_overview_records_the_feature_space():
    records = [TrainingBaseRecord("dhi", "ok", None, "t0", "t1", 10.0, 1.0, 2.0, 3.0)]
    overview = build_runtime_overview(records, GLOBAL_CUT, FEATURE_SPACE_CATCH22)
    assert overview["feature_space"] == FEATURE_SPACE_CATCH22
    assert overview["cut"] == GLOBAL_CUT


def write_training_base_metrics(root: Path, training_base_id: str, **fields) -> Path:
    out_dir = root / training_base_id
    out_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(out_dir, {"training_base": training_base_id, **fields})
    return out_dir


def test_provenance_guard_accepts_a_matching_training_base(tmp_path):
    out_dir = write_training_base_metrics(tmp_path, "dhi", cut=GLOBAL_CUT, feature_space=FEATURE_SPACE_CATCH22)
    assert_matching_provenance(out_dir, "dhi", GLOBAL_CUT, FEATURE_SPACE_CATCH22)


def test_provenance_guard_stops_a_run_into_another_run_dir(tmp_path):
    out_dir = write_training_base_metrics(tmp_path, "dhi", cut=GLOBAL_CUT, feature_space=FEATURE_SPACE_FULL)
    with pytest.raises(ValueError, match="another run"):
        assert_matching_provenance(out_dir, "dhi", GLOBAL_CUT, FEATURE_SPACE_CATCH22)


def test_provenance_guard_reads_a_run_without_the_field_as_the_full_space(tmp_path):
    out_dir = write_training_base_metrics(tmp_path, "dhi", cut=GLOBAL_CUT)
    assert_matching_provenance(out_dir, "dhi", GLOBAL_CUT, FEATURE_SPACE_FULL)
    with pytest.raises(ValueError, match="feature_space"):
        assert_matching_provenance(out_dir, "dhi", GLOBAL_CUT, FEATURE_SPACE_CATCH22)


def test_provenance_guard_stops_a_run_into_another_cut(tmp_path):
    out_dir = write_training_base_metrics(tmp_path, "dhi", cut=LOCAL_CUT, feature_space=FEATURE_SPACE_FULL)
    with pytest.raises(ValueError, match="cut"):
        assert_matching_provenance(out_dir, "dhi", GLOBAL_CUT, FEATURE_SPACE_FULL)


def test_provenance_guard_passes_a_fresh_training_base(tmp_path):
    assert_matching_provenance(tmp_path / "dhi", "dhi", GLOBAL_CUT, FEATURE_SPACE_CATCH22)


def test_the_cli_hands_the_class_list_to_every_training_base(tmp_path, monkeypatch):
    import axes.axis3_heterogeneity.run_axis3 as run_axis3_module

    seen: dict = {}
    monkeypatch.setattr(run_axis3_module, "run_experiment", lambda **kwargs: seen.update(kwargs) or [])

    run_axis3_module.main(["--training-base", "dhi", "--run-dir", str(tmp_path), "--drop-class", "Critical Error"])
    assert seen["run_base_fn"].keywords["classes"] == ("OK", "Burnt Spot", "Surface Defect")

    run_axis3_module.main(["--training-base", "dhi", "--run-dir", str(tmp_path)])
    assert seen["run_base_fn"].keywords["classes"] == tuple(FOUR_CLASSES)


def test_the_cli_refuses_a_baseline_with_a_dropped_class(tmp_path):
    import axes.axis3_heterogeneity.run_axis3 as run_axis3_module

    with pytest.raises(ValueError, match="baselines need all four classes"):
        run_axis3_module.main(
            [
                "--training-base",
                "dhi",
                "--run-dir",
                str(tmp_path),
                "--estimator",
                MAJORITY_ESTIMATOR,
                "--drop-class",
                "Critical Error",
            ]
        )


def test_run_axis3_passes_the_estimator_and_calls_a_baseline_featureless(tmp_path):
    run_base_fn = RecordingRunBase({"dhi": fake_metrics()})

    run_experiment(
        training_bases=["dhi"],
        run_dir=tmp_path,
        seed=SEED,
        estimator=MAJORITY_ESTIMATOR,
        run_base_fn=run_base_fn,
    )

    assert run_base_fn.estimator_calls == [(MAJORITY_ESTIMATOR, FEATURE_SPACE_NONE)]
    overview = json.loads((tmp_path / "runtime_overview.json").read_text(encoding="utf-8"))
    assert overview["feature_space"] == FEATURE_SPACE_NONE


def test_the_bookkeeping_of_a_baseline_run_has_no_special_case(tmp_path):
    run_experiment(
        training_bases=["dhi"],
        run_dir=tmp_path,
        seed=SEED,
        estimator=MAJORITY_ESTIMATOR,
        run_base_fn=RecordingRunBase({"dhi": fake_metrics(1.0, 2.0, 3.0)}),
    )

    with (tmp_path / RESULTS_CSV_FILE).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert set(rows[0]) == set(CSV_FIELDS)
    assert rows[0]["status"] == "ok" and rows[0]["fit_seconds"] == "2.0"
    assert json.loads((tmp_path / RUN_STATUS_FILE).read_text(encoding="utf-8"))["dhi"]["status"] == "ok"


def test_a_baseline_resume_does_not_read_as_a_foreign_experiment(tmp_path):
    out_dir = tmp_path / "dhi"
    out_dir.mkdir()
    (out_dir / METRICS_FILE).write_text(
        json.dumps({"cut": GLOBAL_CUT, "feature_space": FEATURE_SPACE_NONE}), encoding="utf-8"
    )

    records = run_experiment(
        training_bases=["dhi"],
        run_dir=tmp_path,
        seed=SEED,
        estimator=MAJORITY_ESTIMATOR,
        run_base_fn=boom_run_base,
    )

    assert [r.status for r in records] == ["ok"]


def test_the_model_default_estimator_is_tabpfn(tmp_path):
    run_base_fn = RecordingRunBase({"dhi": fake_metrics()})

    run_experiment(training_bases=["dhi"], run_dir=tmp_path, seed=SEED, run_base_fn=run_base_fn)

    assert run_base_fn.estimator_calls == [(TABPFN_ESTIMATOR, FEATURE_SPACE_FULL)]


def test_the_shared_cli_options_keep_their_documented_defaults_and_help() -> None:
    parser = argparse.ArgumentParser()
    add_shared_cli_args(parser)

    args = parser.parse_args([])
    assert (args.cut, args.seed, args.n_jobs) == (GLOBAL_CUT, RANDOM_STATE, -1)

    rendered = " ".join(parser.format_help().split())
    for text in (
        f"Thickness cut (default {GLOBAL_CUT}).",
        f"Seed (default {RANDOM_STATE}).",
        "catch22 joblib jobs (default -1).",
    ):
        assert text in rendered
