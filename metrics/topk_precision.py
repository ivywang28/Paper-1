from __future__ import annotations

"""
Top-k precision metrics for Workflow 4.1 H_geo maps.

GT is used only for evaluation. Score maps are never changed by these helpers.
"""

import numpy as np

from modules.heatmap_upsampling import upsample_heatmap
from modules.patch_to_pixel_mapper import PatchMappingRecord


def topk_hit_mask(scores: np.ndarray, valid_mask: np.ndarray | None = None, ratio: float = 0.05) -> np.ndarray:
    score_arr = np.asarray(scores, dtype=np.float32)
    valid = np.ones(score_arr.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != score_arr.shape:
        raise ValueError(f"valid_mask shape {valid.shape} must match scores shape {score_arr.shape}")
    mask = valid & np.isfinite(score_arr)
    out = np.zeros(score_arr.shape, dtype=bool)
    flat_idx = np.flatnonzero(mask.reshape(-1))
    if flat_idx.size == 0:
        return out
    k = max(1, int(np.ceil(flat_idx.size * float(ratio))))
    vals = score_arr.reshape(-1)[flat_idx]
    order = np.argsort(vals, kind="mergesort")[-k:]
    out.reshape(-1)[flat_idx[order]] = True
    return out


def patch_topk_precision(
    patch_scores: np.ndarray,
    patch_gt: np.ndarray,
    patch_valid: np.ndarray | None = None,
    ratio: float = 0.05,
) -> float:
    scores = np.asarray(patch_scores, dtype=np.float32)
    gt = np.asarray(patch_gt, dtype=np.uint8)
    if gt.shape != scores.shape:
        raise ValueError(f"patch_gt shape {gt.shape} must match patch_scores shape {scores.shape}")
    valid = np.ones(scores.shape, dtype=bool) if patch_valid is None else np.asarray(patch_valid, dtype=bool)
    hit = topk_hit_mask(scores, valid, ratio)
    if not np.any(hit):
        return float("nan")
    return float((gt[hit] > 0).mean())


def pixel_topk_precision(
    patch_scores: np.ndarray,
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray | None = None,
    ratio: float = 0.05,
    mode: str = "nearest",
) -> float:
    up = upsample_patch_scores(patch_scores, np.asarray(pixel_gt).shape, mode=mode)
    gt = np.asarray(pixel_gt, dtype=np.uint8)
    valid = np.ones(gt.shape, dtype=bool) if pixel_valid is None else np.asarray(pixel_valid, dtype=bool)
    hit = topk_hit_mask(up, valid, ratio)
    if not np.any(hit):
        return float("nan")
    return float((gt[hit] > 0).mean())


def upsample_patch_scores(patch_scores: np.ndarray, target_shape: tuple[int, int], mode: str = "nearest") -> np.ndarray:
    if mode != "nearest":
        raise ValueError(f"Only nearest upsampling is supported for alignment diagnostics, got {mode}")
    scores = np.asarray(patch_scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError(f"patch_scores must be 2D, got {scores.shape}")
    target_h, target_w = int(target_shape[0]), int(target_shape[1])
    grid_h, grid_w = scores.shape
    y_idx = np.minimum((np.arange(target_h) * grid_h // max(target_h, 1)).astype(int), grid_h - 1)
    x_idx = np.minimum((np.arange(target_w) * grid_w // max(target_w, 1)).astype(int), grid_w - 1)
    return scores[y_idx[:, None], x_idx[None, :]].astype(np.float32)


def pixel_top5_by_strategy(
    patch_scores: np.ndarray,
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    mapping: list[PatchMappingRecord],
    ratio: float = 0.05,
    geo_observable_mask: np.ndarray | None = None,
) -> dict[str, float]:
    gt = np.asarray(pixel_gt, dtype=np.uint8)
    valid = np.asarray(pixel_valid, dtype=bool)
    if gt.shape != valid.shape:
        raise ValueError(f"pixel_gt shape {gt.shape} must match valid shape {valid.shape}")
    strategies = {
        "pixel_top5_nearest": ("nearest", np.ones(gt.shape, dtype=bool)),
        "pixel_top5_bilinear": ("bilinear", np.ones(gt.shape, dtype=bool)),
        "pixel_top5_region_fill_mean": ("region_fill_mean", np.ones(gt.shape, dtype=bool)),
        "pixel_top5_region_fill_max": ("region_fill_max", np.ones(gt.shape, dtype=bool)),
        "pixel_top5_valid_masked_nearest": ("nearest", valid),
        "pixel_top5_valid_masked_region_fill_max": ("region_fill_max", valid),
    }
    if geo_observable_mask is not None:
        geo = np.asarray(geo_observable_mask, dtype=bool)
        if geo.shape != gt.shape:
            raise ValueError(f"geo_observable_mask shape {geo.shape} must match GT shape {gt.shape}")
        strategies.update(
            {
                "pixel_top5_geo_observable_nearest": ("nearest", geo),
                "pixel_top5_geo_observable_region_fill_mean": ("region_fill_mean", geo),
                "pixel_top5_geo_observable_region_fill_max": ("region_fill_max", geo),
            }
        )
    rows: dict[str, float] = {}
    for name, (method, mask) in strategies.items():
        heatmap = upsample_heatmap(patch_scores, gt.shape, method=method, mapping=mapping)
        rows[name] = pixel_precision_from_heatmap(heatmap, gt, mask, ratio)
    return rows


def pixel_precision_from_heatmap(scores: np.ndarray, gt: np.ndarray, valid: np.ndarray, ratio: float = 0.05) -> float:
    if not np.any(gt > 0):
        return float("nan")
    hit = topk_hit_mask(scores, valid, ratio)
    if not np.any(hit):
        return float("nan")
    return float((np.asarray(gt)[hit] > 0).mean())
