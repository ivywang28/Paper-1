from __future__ import annotations

"""
Patch H_geo to pixel heatmap rasterization strategies for alignment audit.
"""

from typing import Literal

import numpy as np
from PIL import Image

from modules.patch_to_pixel_mapper import PatchMappingRecord, build_patch_mapping


UpsamplingMethod = Literal["nearest", "bilinear", "region_fill_mean", "region_fill_max"]


def upsample_heatmap(
    patch_scores: np.ndarray,
    image_shape: tuple[int, int],
    method: UpsamplingMethod = "nearest",
    mapping: list[PatchMappingRecord] | None = None,
) -> np.ndarray:
    scores = np.asarray(patch_scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError(f"patch_scores must be 2D, got {scores.shape}")
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    if method in {"nearest", "bilinear"}:
        resample = Image.Resampling.NEAREST if method == "nearest" else Image.Resampling.BILINEAR
        image = Image.fromarray(scores.astype(np.float32), mode="F")
        return np.asarray(image.resize((image_w, image_h), resample=resample), dtype=np.float32)
    if mapping is None:
        mapping = build_patch_mapping(scores.shape, image_shape)
    if method == "region_fill_mean":
        return region_fill(scores, mapping, image_shape, reducer="mean")
    if method == "region_fill_max":
        return region_fill(scores, mapping, image_shape, reducer="max")
    raise ValueError(f"Unsupported upsampling method: {method}")


def region_fill(
    patch_scores: np.ndarray,
    mapping: list[PatchMappingRecord],
    image_shape: tuple[int, int],
    reducer: Literal["mean", "max"],
) -> np.ndarray:
    scores = np.asarray(patch_scores, dtype=np.float32)
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    if reducer == "mean":
        acc = np.zeros((image_h, image_w), dtype=np.float32)
        count = np.zeros((image_h, image_w), dtype=np.float32)
        for row in mapping:
            value = float(scores[row.patch_i, row.patch_j])
            acc[row.y1 : row.y2, row.x1 : row.x2] += value
            count[row.y1 : row.y2, row.x1 : row.x2] += 1.0
        return np.divide(acc, np.maximum(count, 1.0)).astype(np.float32)
    out = np.full((image_h, image_w), -np.inf, dtype=np.float32)
    touched = np.zeros((image_h, image_w), dtype=bool)
    for row in mapping:
        value = float(scores[row.patch_i, row.patch_j])
        region = out[row.y1 : row.y2, row.x1 : row.x2]
        out[row.y1 : row.y2, row.x1 : row.x2] = np.maximum(region, value)
        touched[row.y1 : row.y2, row.x1 : row.x2] = True
    out[~touched] = 0.0
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32)
