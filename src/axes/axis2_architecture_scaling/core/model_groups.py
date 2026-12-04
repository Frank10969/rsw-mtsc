"""Model name groups and labels for axis 2 cells and summaries."""

from lib.constants import BASELINE_MODELS as BASELINE_MODELS

AXIS2_MODELS = ("minirocket", "quant", "litemv", "fcnn", "hybrid", "tabpfn_icl", *BASELINE_MODELS)
XGBOOST_MODELS = ("xgboost_unweighted", "xgboost_balanced")
# Scored without validation calibration and prior shift.
POSTHOC_EXCLUDED_MODELS = ("hybrid", "tabpfn_icl", *BASELINE_MODELS, *XGBOOST_MODELS)
PROBABILITY_FREE_MODELS = ("hybrid",)
DOCKER_MODELS = ("litemv", "fcnn")

# Imbalance handling behind each model's effective metrics.
EFFECTIVE_MECHANISM = {
    "tabpfn_icl": "native_balanced",
    "hybrid": "raw_hard_vote",
    "xgboost_unweighted": "none",
    "xgboost_balanced": "sample_weight_balanced",
    **dict.fromkeys(BASELINE_MODELS, "none"),
}
DEFAULT_MECHANISM = "ccv_p2p"

ARCHITECTURE_FAMILY = {
    "minirocket": "kernel",
    "quant": "interval",
    "litemv": "deep_modern",
    "fcnn": "deep_vanilla",
    "tabpfn_icl": "in_context",
    "hybrid": "ensemble",
    "baseline_majority": "floor",
    "baseline_point": "floor",
}
