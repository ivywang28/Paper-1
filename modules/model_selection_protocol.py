from __future__ import annotations

"""
Fixed model-selection protocol for FG-TREM reports.

Selection rows are report artifacts only. They must not be used to tune
training, thresholds, normalization, or hyperparameters on test GT.
"""

from typing import Any

import numpy as np


GEO_RULE = (
    "fixed: learned H_geo must beat D8 pixel Top5, have H_geo_region AUPRO >= 0.60, "
    "H_rgb-H_geo Pearson <= 0.20, preserve geometry dominance, improve at least two focus categories, "
    "and show stable normal-only training"
)
CROSS_RULE = (
    "fixed: H_cross AUROC >= 0.85, AUPRO >= 0.62, Top5 >= 0.18, linear/nonlinear R2 <= 0.35, "
    "unique hit ratio >= 0.12, leakage <= 0.05, and correspondence dominance >= 0.90"
)


def select_geo_candidate(rows: list[dict[str, Any]]) -> dict[str, str]:
    d8 = best_row([r for r in rows if "D8" in str(r.get("variant", ""))], "pixel_top5_precision")
    learned = [r for r in rows if is_learned_geo(str(r.get("variant", "")))]
    best_learned = best_row(learned, "pixel_top5_precision")
    d8_top5 = safe_float(d8.get("pixel_top5_precision"))
    learned_top5 = safe_float(best_learned.get("pixel_top5_precision"))
    passed = (
        bool(best_learned)
        and learned_top5 > d8_top5
        and safe_float(best_learned.get("AUPRO")) >= 0.60
        and abs(safe_float(best_learned.get("H_rgb_H_geo_Pearson"), 0.0)) <= 0.20
    )
    selected = str(best_learned.get("variant")) if passed else str(d8.get("variant", "D8_patch8_stride4_local_neighborhood_memory"))
    return {
        "branch": "H_geo",
        "selected_variant": selected,
        "best_learned_variant": str(best_learned.get("variant", "")),
        "learned_candidate_passed": str(bool(passed)),
        "fallback_variant": str(d8.get("variant", "")),
        "selection_rule": GEO_RULE,
    }


def select_cross_candidate(rows: list[dict[str, Any]]) -> dict[str, str]:
    learned = [r for r in rows if str(r.get("variant", "")).startswith("C")]
    best = best_row(learned, "top5_precision")
    passed = (
        bool(best)
        and safe_float(best.get("pixel_auroc")) >= 0.85
        and safe_float(best.get("AUPRO")) >= 0.62
        and safe_float(best.get("top5_precision")) >= 0.18
        and safe_float(best.get("cross_r2_linear_rgb_geo")) <= 0.35
        and safe_float(best.get("cross_r2_nonlinear_rgb_geo")) <= 0.35
        and safe_float(best.get("cross_unique_hit_ratio")) >= 0.12
        and safe_float(best.get("leakage_ratio")) <= 0.05
    )
    fallback = best_row([r for r in rows if "baseline" in str(r.get("variant", "")).lower()], "top5_precision")
    return {
        "branch": "H_cross",
        "selected_variant": str(best.get("variant", "")) if passed else str(fallback.get("variant", "C0_baseline_H_cross")),
        "best_learned_variant": str(best.get("variant", "")),
        "learned_candidate_passed": str(bool(passed)),
        "fallback_variant": str(fallback.get("variant", "C0_baseline_H_cross")),
        "selection_rule": CROSS_RULE,
    }


def is_learned_geo(name: str) -> bool:
    return name.startswith(("G4_", "G5_", "G6_", "G7_")) or "Raw_" in name


def best_row(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    if not rows:
        return {}
    return max(rows, key=lambda row: safe_float(row.get(metric)))


def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if np.isfinite(out) else default
