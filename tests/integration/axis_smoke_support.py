import json


def observed_metrics(metrics_file, nondeterministic):
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    return {
        key: value
        for key, value in metrics.items()
        if key not in nondeterministic
        and (value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)))
    }
