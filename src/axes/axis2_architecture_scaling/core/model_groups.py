BASELINE_MODELS = ("baseline_majority", "baseline_point")
AXIS2_MODELS = ("minirocket", "quant", "litemv", "fcnn", "hybrid", "tabpfn_icl", *BASELINE_MODELS)
POSTHOC_EXCLUDED_MODELS = ("hybrid", "tabpfn_icl", *BASELINE_MODELS)
PROBABILITY_FREE_MODELS = ("hybrid",)
DOCKER_MODELS = ("litemv", "fcnn")

EFFECTIVE_MECHANISM = {
    "tabpfn_icl": "native_balanced",
    "hybrid": "raw_hard_vote",
    **dict.fromkeys(BASELINE_MODELS, "none"),
}
DEFAULT_MECHANISM = "ccv_p2p"

ARCHITECTURE_FAMILY = {
    "minirocket": "kernel",
    "quant": "interval",
    "litemv": "deep (modern)",
    "fcnn": "deep (vanilla)",
    "tabpfn_icl": "in-context",
    "hybrid": "ensemble",
    "baseline_majority": "floor",
    "baseline_point": "floor",
}
