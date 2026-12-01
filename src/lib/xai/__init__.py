"""Window Occlusion and full multivariate LIME explanations."""

from __future__ import annotations

from lib.xai.lime import (
    LIME_KERNEL_SCALE,
    LIME_RIDGE_ALPHA,
    PredictFn,
    compute_lime_weights,
    explain_sample_lime,
    make_lime_masks,
    perturb_multivariate_windows,
)
from lib.xai.window_attribution import (
    MAX_INSTANCES_PER_CLASS,
    METHODS,
    N_LIME_PERTURBATIONS,
    PHASE_TRANSITIONS,
    REGION_BOUNDARIES,
    UNIFORM_METHOD,
    WINDOW_WIDTH,
    lime_attribution,
    load_attributions,
    occlusion_attribution,
    phase_shares,
    save_attributions,
    select_instances,
    summarize_phase_shares,
    window_attribution,
    window_mask,
)

__all__ = [
    "LIME_KERNEL_SCALE",
    "LIME_RIDGE_ALPHA",
    "MAX_INSTANCES_PER_CLASS",
    "METHODS",
    "N_LIME_PERTURBATIONS",
    "PHASE_TRANSITIONS",
    "REGION_BOUNDARIES",
    "UNIFORM_METHOD",
    "WINDOW_WIDTH",
    "PredictFn",
    "compute_lime_weights",
    "explain_sample_lime",
    "lime_attribution",
    "load_attributions",
    "make_lime_masks",
    "occlusion_attribution",
    "perturb_multivariate_windows",
    "phase_shares",
    "save_attributions",
    "select_instances",
    "summarize_phase_shares",
    "window_attribution",
    "window_mask",
]
