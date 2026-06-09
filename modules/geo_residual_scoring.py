from __future__ import annotations

"""
Residual-level H_geo scoring variants for Workflow 4.1 Top5 refinement.

These helpers operate only on z_geo tokens and normal-support memory. They do
not use test GT, image-level fusion, routing, or a final anomaly score.
"""

from typing import Literal

import numpy as np

from modules.raw_geo_memory import RawGeoMemory, patch_neighbors


EPS = 1e-6
DistanceVariant = Literal["nearest", "nearest_mean3"]


def score_memory_distance_variant(
    memory: RawGeoMemory,
    query_tokens: np.ndarray,
    query_valid: np.ndarray | None = None,
    mode: DistanceVariant = "nearest",
    alpha: float = 0.7,
) -> np.ndarray:
    profile = memory.distance_profile(query_tokens, query_valid, top_k=3)
    nearest = profile["nearest"]
    if mode == "nearest":
        return sanitize_score(nearest)
    if mode == "nearest_mean3":
        score = float(alpha) * nearest + (1.0 - float(alpha)) * profile["mean_topk"]
        return sanitize_score(score)
    raise ValueError(f"Unsupported distance scoring mode: {mode}")


def support_density_calibrated_score(
    memory: RawGeoMemory,
    query_tokens: np.ndarray,
    query_valid: np.ndarray | None = None,
    method: str = "mad_zscore",
) -> np.ndarray:
    nearest = memory.distance_profile(query_tokens, query_valid, top_k=1)["nearest"]
    if method == "ratio":
        score = nearest / np.maximum(memory.support_density_scale(), EPS)
    elif method == "mad_zscore":
        score = np.maximum((nearest - memory.position_center) / np.maximum(memory.support_density_scale(), EPS), 0.0)
    else:
        raise ValueError(f"Unsupported support-density calibration: {method}")
    return sanitize_score(score)


def residual_peak_contrast_score(
    memory: RawGeoMemory,
    query_tokens: np.ndarray,
    query_valid: np.ndarray | None = None,
    beta: float = 0.3,
) -> np.ndarray:
    base = score_memory_distance_variant(memory, query_tokens, query_valid, mode="nearest")
    valid = np.ones(base.shape, dtype=bool) if query_valid is None else np.asarray(query_valid, dtype=bool)
    contrast = np.zeros_like(base, dtype=np.float32)
    for pos in range(base.size):
        if not valid[pos]:
            continue
        neighbors = [p for p in patch_neighbors(pos, memory.grid, radius=1) if p != pos and valid[p]]
        if not neighbors:
            continue
        local_median = float(np.median(base[neighbors]))
        contrast[pos] = max(float(base[pos]) - local_median, 0.0)
    return sanitize_score(base + float(beta) * contrast)


def sanitize_score(score: np.ndarray) -> np.ndarray:
    out = np.asarray(score, dtype=np.float32).copy()
    out[~np.isfinite(out)] = 0.0
    return out
