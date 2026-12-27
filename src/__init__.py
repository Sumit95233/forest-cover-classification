"""Reusable modeling, feature-engineering, and evaluation utilities for Forest Cover Type."""

from .forest_cover import (
    COVER_TYPE_NAMES,
    QUANT_COLS,
    TARGET_COVER_TYPE,
    WILDERNESS_AREA_NAMES,
    add_terrain_features,
    binary_metrics,
    build_preprocessor,
    compute_ece,
    cost_optimal_threshold,
    fit_elevation_band_baseline,
    make_stratified_split,
    pick_best_threshold,
    predict_elevation_band,
    resolve_data_path,
    threshold_sweep,
    visit_budget_curve,
)

__all__ = [
    "COVER_TYPE_NAMES",
    "QUANT_COLS",
    "TARGET_COVER_TYPE",
    "WILDERNESS_AREA_NAMES",
    "add_terrain_features",
    "binary_metrics",
    "build_preprocessor",
    "compute_ece",
    "cost_optimal_threshold",
    "fit_elevation_band_baseline",
    "make_stratified_split",
    "pick_best_threshold",
    "predict_elevation_band",
    "resolve_data_path",
    "threshold_sweep",
    "visit_budget_curve",
]
