from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from axes.axis3_heterogeneity import run_axis3
from axes.axis3_heterogeneity.run_axis3 import run_experiment

CUT = "global"
SEED = 9
BASES = ("dhi", "dm_ahss", "dlo_phs_t2")
CSV_HEADER = [
    "training_base",
    "status",
    "error_type",
    "timestamp_start",
    "timestamp_end",
    "duration_s",
    "feature_seconds",
    "fit_seconds",
    "predict_seconds",
]


class FakeRunBase:
    def __init__(self, failing: dict[str, Exception] | None = None) -> None:
        self.failing = failing or {}
        self.calls: list[tuple[Any, ...]] = []
        self.keywords: list[dict[str, Any]] = []

    def __call__(self, base: Any, cut: str, seed: int, out_dir: Path, *rest: Any, **keywords: Any) -> Any:
        self.calls.append((base, cut, seed, out_dir, *rest))
        self.keywords.append(keywords)
        if out_dir.name in self.failing:
            raise self.failing[out_dir.name]
        out_dir.mkdir(parents=True, exist_ok=True)
        feature_space = rest[3]
        (out_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "cut": cut,
                    "feature_space": feature_space,
                    "feature_seconds": 1.5,
                    "fit_seconds": 2.5,
                    "predict_seconds": 0.5,
                }
            ),
            encoding="utf-8",
        )
        return {"feature_seconds": 1.5, "fit_seconds": 2.5, "predict_seconds": 0.5}, pd.DataFrame()

    @property
    def called_ids(self) -> list[str]:
        return [call[3].name for call in self.calls]


def run(root: Path, fake: FakeRunBase, **overrides: Any) -> list[Any]:
    options: dict[str, Any] = {
        "training_bases": BASES,
        "cut": CUT,
        "seed": SEED,
        "run_dir": root,
        "n_jobs": 2,
        "run_base_fn": fake,
    }
    return run_experiment(**{**options, **overrides})


def test_every_base_is_fitted_with_the_run_settings_and_recorded(tmp_path: Path) -> None:
    root = tmp_path / "run"
    fake = FakeRunBase()

    records = run(root, fake, fit_mode="fit_preprocessors", predict_train=True, estimator="tabpfn")

    assert fake.called_ids == list(BASES)
    base, cut, seed, out_dir, *rest = fake.calls[2]
    assert (base.level, base.material, base.thickness_bin) == ("D-LO", "phs", "t2")
    assert (cut, seed, out_dir) == (CUT, SEED, root / "dlo_phs_t2")
    assert rest == [None, 2, "fit_preprocessors", "full"]
    assert fake.keywords[0] == {"predict_train": True, "estimator": "tabpfn"}
    assert [(r.training_base, r.status, r.error_type) for r in records] == [(b, "ok", None) for b in BASES]
    assert [(r.feature_seconds, r.fit_seconds, r.predict_seconds) for r in records] == [(1.5, 2.5, 0.5)] * 3


def test_results_status_and_runtime_overview_are_written(tmp_path: Path) -> None:
    root = tmp_path / "run"

    run(root, FakeRunBase({"dm_ahss": ValueError("bad split")}))

    with (root / "results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == CSV_HEADER
    assert [(row["training_base"], row["status"], row["error_type"]) for row in rows] == [
        ("dhi", "ok", ""),
        ("dm_ahss", "error", "ValueError"),
        ("dlo_phs_t2", "ok", ""),
    ]
    status = json.loads((root / "run_status.json").read_text(encoding="utf-8"))
    assert list(status) == list(BASES)
    assert list(status["dm_ahss"]) == CSV_HEADER
    overview = json.loads((root / "runtime_overview.json").read_text(encoding="utf-8"))
    assert list(overview) == [
        "written_at_utc",
        "cut",
        "feature_space",
        "splits_version",
        "n_models",
        "status_counts",
        "phase_totals_s",
        "total_duration_s",
        "per_model",
    ]
    assert (overview["cut"], overview["feature_space"], overview["splits_version"]) == (CUT, "full", "splits")
    assert overview["status_counts"] == {"ok": 2, "error": 1}
    assert overview["phase_totals_s"] == {"feature_seconds": 3.0, "fit_seconds": 5.0, "predict_seconds": 1.0}
    assert [entry["training_base"] for entry in overview["per_model"]] == list(BASES)


def test_failures_are_logged_and_unknown_ids_are_errors(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeRunBase({"dhi": RuntimeError("out of memory")})

    with caplog.at_level(logging.INFO, logger="axes.axis3_heterogeneity.run_axis3"):
        records = run(tmp_path / "run", fake, training_bases=("dhi", "dm_unknown"))

    assert [(r.status, r.error_type) for r in records] == [("error", "RuntimeError"), ("error", "ValueError")]
    assert fake.called_ids == ["dhi"]
    assert "dhi: failed (RuntimeError: out of memory)" in caplog.messages
    assert any(
        message.startswith("dm_unknown: failed (ValueError: unknown training base 'dm_unknown'")
        for message in caplog.messages
    )


def test_second_run_skips_ok_bases_and_reruns_the_others(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = tmp_path / "run"
    run(root, FakeRunBase({"dm_ahss": ValueError("bad split")}))
    fake = FakeRunBase()

    with caplog.at_level(logging.INFO, logger="axes.axis3_heterogeneity.run_axis3"):
        records = run(root, fake)

    assert fake.called_ids == ["dm_ahss"]
    assert [r.status for r in records] == ["ok", "ok", "ok"]
    assert "dhi: already ok -> skip" in caplog.messages
    assert "dm_ahss: metrics.json, status error -> rerun" not in caplog.messages


def test_force_reruns_ok_bases(tmp_path: Path) -> None:
    root = tmp_path / "run"
    run(root, FakeRunBase())
    fake = FakeRunBase()

    run(root, fake, force=True)

    assert fake.called_ids == list(BASES)


def test_metrics_without_status_entry_count_as_ok(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = tmp_path / "run"
    (root / "dhi").mkdir(parents=True)
    (root / "dhi" / "metrics.json").write_text(json.dumps({"cut": CUT, "feature_space": "full"}), encoding="utf-8")
    fake = FakeRunBase()

    with caplog.at_level(logging.INFO, logger="axes.axis3_heterogeneity.run_axis3"):
        records = run(root, fake, training_bases=("dhi", "dm_ahss"))

    assert fake.called_ids == ["dm_ahss"]
    assert (records[0].status, records[0].duration_s, records[0].fit_seconds) == ("ok", 0.0, None)
    assert "dhi: metrics.json without status -> ok, skip" in caplog.messages


def test_unusable_status_entry_forces_a_rerun(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = tmp_path / "run"
    (root / "dhi").mkdir(parents=True)
    (root / "dhi" / "metrics.json").write_text(json.dumps({"cut": CUT, "feature_space": "full"}), encoding="utf-8")
    (root / "run_status.json").write_text(json.dumps({"dhi": {"status": "ok"}}), encoding="utf-8")
    fake = FakeRunBase()

    with caplog.at_level(logging.INFO, logger="axes.axis3_heterogeneity.run_axis3"):
        run(root, fake, training_bases=("dhi",))

    assert fake.called_ids == ["dhi"]
    assert "dhi: run_status entry unusable -> rerun" in caplog.messages


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [
        ({"cut": "other", "feature_space": "full"}, "cut='other' != 'global'"),
        ({"cut": CUT, "feature_space": "catch22"}, "feature_space='catch22' != 'full'"),
        ({"cut": "other"}, "cut='other' != 'global'"),
        ({"cut": "other", "feature_space": "catch22"}, "cut='other' != 'global', feature_space='catch22' != 'full'"),
    ],
)
def test_resume_refuses_metrics_of_another_cut_or_feature_space(
    tmp_path: Path, recorded: dict[str, str], expected: str
) -> None:
    root = tmp_path / "run"
    (root / "dm_ahss").mkdir(parents=True)
    (root / "dm_ahss" / "metrics.json").write_text(json.dumps(recorded), encoding="utf-8")

    with pytest.raises(ValueError, match=rf"^dm_ahss: .*metrics\.json from another run \({expected}\)$") as error:
        run(root, FakeRunBase(), training_bases=("dm_ahss",))
    assert str(root / "dm_ahss" / "metrics.json") in str(error.value)


def test_stale_metrics_are_removed_before_a_base_runs(tmp_path: Path) -> None:
    root = tmp_path / "run"
    (root / "dhi").mkdir(parents=True)
    stale = root / "dhi" / "metrics.json"
    stale.write_text(json.dumps({"cut": CUT, "feature_space": "full"}), encoding="utf-8")
    seen: list[bool] = []

    def run_base(base: Any, cut: str, seed: int, out_dir: Path, *rest: Any, **keywords: Any) -> Any:
        seen.append(stale.exists())
        raise OSError("disk full")

    records = run(root, run_base, training_bases=("dhi",), force=True)

    assert seen == [False]
    assert (records[0].status, records[0].error_type) == ("error", "OSError")


def test_baselines_run_without_a_feature_space(tmp_path: Path) -> None:
    root = tmp_path / "run"
    fake = FakeRunBase()

    run(root, fake, training_bases=("dhi",), feature_space="catch22", estimator="baseline_majority")

    assert fake.calls[0][-1] == "none"
    assert fake.keywords[0]["estimator"] == "baseline_majority"
    overview = json.loads((root / "runtime_overview.json").read_text(encoding="utf-8"))
    assert overview["feature_space"] == "none"


def test_default_run_folder_depends_on_the_estimator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    fake = FakeRunBase()

    run(tmp_path, fake, training_bases=("dhi",), run_dir=None)

    out_dir = fake.calls[0][3]
    assert out_dir.parent.parent == tmp_path / "results" / "axes" / "axis3"
    assert out_dir.parent.name.startswith("heterogeneity_")
    assert out_dir.name == "dhi"


class MainRun:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.keywords: list[dict[str, Any]] = []

    def __call__(self, base: Any, cut: str, seed: int, out_dir: Path, *rest: Any, **keywords: Any) -> Any:
        self.calls.append((base, cut, seed, out_dir, *rest))
        self.keywords.append(keywords)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps({"cut": cut, "feature_space": rest[3]}), encoding="utf-8")
        return {}, pd.DataFrame()


@pytest.fixture
def main_run(monkeypatch: pytest.MonkeyPatch) -> MainRun:
    fake = MainRun()
    monkeypatch.setattr(run_axis3, "run_base", fake)
    monkeypatch.setattr(run_axis3, "configure_root", lambda **kwargs: None)
    return fake


def test_main_runs_the_selected_bases_with_the_parsed_options(tmp_path: Path, main_run: MainRun) -> None:
    root = tmp_path / "run"

    run_axis3.main(
        [
            "--training-base",
            "dhi",
            "dm_phs",
            "--cut",
            "global",
            "--seed",
            "3",
            "--n-jobs",
            "1",
            "--feature-space",
            "catch22",
            "--fit-mode",
            "fit_preprocessors",
            "--run-dir",
            str(root),
            "--predict-train",
            "--drop-class",
            "OK",
        ]
    )

    assert [call[3].name for call in main_run.calls] == ["dhi", "dm_phs"]
    assert main_run.calls[0][1:3] == ("global", 3)
    assert main_run.calls[0][4:] == (None, 1, "fit_preprocessors", "catch22")
    assert main_run.keywords[0]["predict_train"] is True
    assert main_run.keywords[0]["estimator"] == "tabpfn"
    assert main_run.keywords[0]["classes"] == ("Burnt Spot", "Critical Error", "Surface Defect")
    assert sorted(path.name for path in root.iterdir()) == [
        "dhi",
        "dm_phs",
        "results.csv",
        "run_status.json",
        "runtime_overview.json",
    ]


def test_main_defaults_to_all_ten_training_bases(tmp_path: Path, main_run: MainRun) -> None:
    run_axis3.main(["--run-dir", str(tmp_path / "run"), "--n-jobs", "1"])

    names = [call[3].name for call in main_run.calls]
    assert len(names) == 10
    assert names[0] == "dhi"
    assert main_run.calls[0][4:] == (None, 1, "fit_with_cache", "full")


def test_fit_mode_accepts_exactly_the_two_modes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        run_axis3.main(["--help"])
    help_text = capsys.readouterr().out
    assert "--fit-mode {fit_with_cache,fit_preprocessors}" in help_text
    assert "TabPFN fit mode (default fit_with_cache)" in help_text

    with pytest.raises(SystemExit) as error:
        run_axis3.main(["--fit-mode", "other"])
    assert error.value.code == 2
    assert "--fit-mode: invalid choice: 'other'" in capsys.readouterr().err


def test_baselines_with_dropped_classes_are_rejected(tmp_path: Path, main_run: MainRun) -> None:
    with pytest.raises(ValueError, match="baseline"):
        run_axis3.main(["--estimator", "baseline_majority", "--drop-class", "OK", "--run-dir", str(tmp_path / "run")])
    assert main_run.calls == []
