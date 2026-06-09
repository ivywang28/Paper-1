from __future__ import annotations

"""
Rasterize dense overlapping patch H_geo scores to pixel maps.
"""

from typing import Literal

import numpy as np


DenseReducer = Literal["max", "mean"]


def dense_region_fill(
    patch_scores: np.ndarray,
    boxes: np.ndarray,
    image_shape: tuple[int, int],
    reducer: DenseReducer = "max",
    geo_observable_mask: np.ndarray | None = None,
) -> np.ndarray:
    scores = np.asarray(patch_scores, dtype=np.float32)
    box_arr = np.asarray(boxes, dtype=np.int32)
    if scores.shape != box_arr.shape[:2]:
        raise ValueError(f"patch_scores shape {scores.shape} must match boxes grid {box_arr.shape[:2]}")
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    if reducer == "mean":
        acc = np.zeros((image_h, image_w), dtype=np.float32)
        count = np.zeros((image_h, image_w), dtype=np.float32)
        for gy in range(scores.shape[0]):
            for gx in range(scores.shape[1]):
                x1, y1, x2, y2 = clip_box(box_arr[gy, gx], image_w, image_h)
                acc[y1:y2, x1:x2] += float(scores[gy, gx])
                count[y1:y2, x1:x2] += 1.0
        out = np.divide(acc, np.maximum(count, 1.0)).astype(np.float32)
        out[count <= 0] = 0.0
    elif reducer == "max":
        out = np.full((image_h, image_w), -np.inf, dtype=np.float32)
        touched = np.zeros((image_h, image_w), dtype=bool)
        for gy in range(scores.shape[0]):
            for gx in range(scores.shape[1]):
                x1, y1, x2, y2 = clip_box(box_arr[gy, gx], image_w, image_h)
                out[y1:y2, x1:x2] = np.maximum(out[y1:y2, x1:x2], float(scores[gy, gx]))
                touched[y1:y2, x1:x2] = True
        out[~touched] = 0.0
    else:
        raise ValueError(f"Unsupported dense reducer: {reducer}")
    return apply_geo_mask(out, geo_observable_mask)


def center_weighted_splatting(
    patch_scores: np.ndarray,
    boxes: np.ndarray,
    image_shape: tuple[int, int],
    sigma_scale: float = 0.35,
    geo_observable_mask: np.ndarray | None = None,
) -> np.ndarray:
    scores = np.asarray(patch_scores, dtype=np.float32)
    box_arr = np.asarray(boxes, dtype=np.int32)
    if scores.shape != box_arr.shape[:2]:
        raise ValueError(f"patch_scores shape {scores.shape} must match boxes grid {box_arr.shape[:2]}")
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    acc = np.zeros((image_h, image_w), dtype=np.float32)
    weight = np.zeros((image_h, image_w), dtype=np.float32)
    for gy in range(scores.shape[0]):
        for gx in range(scores.shape[1]):
            x1, y1, x2, y2 = clip_box(box_arr[gy, gx], image_w, image_h)
            if x2 <= x1 or y2 <= y1:
                continue
            yy, xx = np.mgrid[y1:y2, x1:x2]
            cx = (x1 + x2 - 1) * 0.5
            cy = (y1 + y2 - 1) * 0.5
            sigma = max(min(x2 - x1, y2 - y1) * float(sigma_scale), 1.0)
            dist2 = (xx.astype(np.float32) - cx) ** 2 + (yy.astype(np.float32) - cy) ** 2
            w = np.exp(-dist2 / max(2.0 * sigma * sigma, 1e-6)).astype(np.float32)
            acc[y1:y2, x1:x2] += float(scores[gy, gx]) * w
            weight[y1:y2, x1:x2] += w
    out = np.divide(acc, np.maximum(weight, 1e-6)).astype(np.float32)
    out[weight <= 0] = 0.0
    return apply_geo_mask(out, geo_observable_mask)


def dense_top_patch_overlay(
    patch_scores: np.ndarray,
    boxes: np.ndarray,
    image_shape: tuple[int, int],
    ratio: float = 0.05,
) -> np.ndarray:
    scores = np.asarray(patch_scores, dtype=np.float32)
    flat = scores.reshape(-1)
    finite = np.flatnonzero(np.isfinite(flat))
    out = np.zeros(image_shape, dtype=np.float32)
    if finite.size == 0:
        return out
    k = max(1, int(np.ceil(finite.size * float(ratio))))
    chosen = finite[np.argsort(flat[finite], kind="mergesort")[-k:]]
    box_arr = np.asarray(boxes, dtype=np.int32).reshape(-1, 4)
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    for idx in chosen:
        x1, y1, x2, y2 = clip_box(box_arr[int(idx)], image_w, image_h)
        out[y1:y2, x1:x2] = 1.0
    return out


def clip_box(box: np.ndarray, image_w: int, image_h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(image_w, x1))
    x2 = max(0, min(image_w, x2))
    y1 = max(0, min(image_h, y1))
    y2 = max(0, min(image_h, y2))
    if x2 <= x1:
        x2 = min(image_w, x1 + 1)
    if y2 <= y1:
        y2 = min(image_h, y1 + 1)
    return x1, y1, x2, y2


def apply_geo_mask(score: np.ndarray, geo_observable_mask: np.ndarray | None) -> np.ndarray:
    out = np.nan_to_num(np.asarray(score, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if geo_observable_mask is not None:
        geo = np.asarray(geo_observable_mask, dtype=bool)
        if geo.shape != out.shape:
            raise ValueError(f"geo_observable_mask shape {geo.shape} must match dense map {out.shape}")
        out = np.where(geo, out, 0.0)
    return out.astype(np.float32)
