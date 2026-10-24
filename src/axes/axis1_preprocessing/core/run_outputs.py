"""Run summary and factorial-effects files of an axis 1 run."""

from __future__ import annotations

from pathlib import Path

from axes.axis1_preprocessing.core.pipelines import compute_factorial_effects
from lib.io import save_metrics_json


def write_run_files(
    results: list[dict], train_size: int, dataset: str, size_dir: Path, model: str, class_names: list[str]
) -> None:
    """Write the run summary and the factorial effects as JSON.

    Parameters
    ----------
    results : list of dict
        One metric record per pipeline; the first supplies ``"n_train"`` and ``"n_test"``.
    train_size : int
        Requested train subsample size.
    dataset : str
        Dataset name.
    size_dir : Path
        Output directory.
    model : str
        Model name.
    class_names : list of str
        Class names in label-code order.
    """
    summary = {
        "dataset": dataset,
        "model": model,
        "train_size": train_size,
        "n_train": results[0]["n_train"],
        "n_test": results[0]["n_test"],
        "n_classes": len(class_names),
        "class_names": class_names,
        "results": results,
    }
    save_metrics_json(summary, size_dir, "summary.json")

    factorial = compute_factorial_effects(results)
    save_metrics_json(factorial, size_dir, "factorial_effects.json")
