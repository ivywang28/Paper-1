from __future__ import annotations

"""
Peak-aware H_geo redistribution for Workflow 4.6 P-LSRE.

The weights are derived from geometry-only local point residuals. They do not
use RGB, H_rgb, H_cross, GT, or anomaly labels.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np


PeakMode = Literal["combined", "reconstruction", "plane_normal", "depth", "uniform"]
EPS = 1e-6


@dataclass(frozen=True)
class PeakRedistributionResult:
    region_map: np.ndarray
    peak_map: np.ndarray
    peak_weights: np.ndarray
    contribution_count: np.ndarray


def peak_aware_redistribution(
    patch_score: np.ndarray,
    local_points: np.ndarray,
    local_valid: np.ndarray,
    pixel_coords: np.ndarray,
    image_shape: tuple[int, int],
    channel_names: tuple[str, ...] | None = None,
    mode: PeakMode = "combined",
    splat_radius: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    result = peak_aware_redistribution_detailed(
        patch_score,
        local_points,
        local_valid,
        pixel_coords,
        image_shape,
        channel_names=channel_names,
        mode=mode,
        splat_radius=splat_radius,
    )
    return result.region_map, result.peak_map, result.peak_weights


def peak_aware_redistribution_detailed(
    patch_score: np.ndarray,
    local_points: np.ndarray,
    local_valid: np.ndarray,
    pixel_coords: np.ndarray,
    image_shape: tuple[int, int],
    channel_names: tuple[str, ...] | None = None,
    mode: PeakMode = "combined",
    splat_radius: int = 1,
) -> PeakRedistributionResult:
    scores, points, valid, coords = normalize_inputs(patch_score, local_points, local_valid, pixel_coords)
    weights = geometry_peak_weights(points, valid, channel_names=channel_names, mode=mode)
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    region_acc = np.zeros((image_h, image_w), dtype=np.float32)
    region_count = np.zeros((image_h, image_w), dtype=np.float32)
    peak_map = np.zeros((image_h, image_w), dtype=np.float32)
    peak_count = np.zeros((image_h, image_w), dtype=np.float32)

    gh, gw = scores.shape
    for gy in range(gh):
        for gx in range(gw):
            mask = valid[gy, gx]
            if not np.any(mask):
                continue
            score = float(scores[gy, gx])
            xy = coords[gy, gx, mask]
            xs = np.clip(np.rint(xy[:, 0]).astype(int), 0, image_w - 1)
            ys = np.clip(np.rint(xy[:, 1]).astype(int), 0, image_h - 1)
            fill_region(region_acc, region_count, xs, ys, score)
            for x, y, w in zip(xs, ys, weights[gy, gx, mask]):
                splat_peak(peak_map, peak_count, int(x), int(y), score * float(w), int(splat_radius))

    region = np.divide(region_acc, np.maximum(region_count, 1.0)).astype(np.float32)
    peak = np.where(peak_count > 0, peak_map, region).astype(np.float32)
    return PeakRedistributionResult(
        region_map=np.nan_to_num(region, nan=0.0, posinf=0.0, neginf=0.0),
        peak_map=np.nan_to_num(peak, nan=0.0, posinf=0.0, neginf=0.0),
        peak_weights=np.nan_to_num(weights.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0),
        contribution_count=peak_count.astype(np.float32),
    )


def normalize_inputs(
    patch_score: np.ndarray,
    local_points: np.ndarray,
    local_valid: np.ndarray,
    pixel_coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scores = np.asarray(patch_score, dtype=np.float32)
    points = np.asarray(local_points, dtype=np.float32)
    valid = np.asarray(local_valid, dtype=bool)
    coords = np.asarray(pixel_coords, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError(f"patch_score must be [H,W], got {scores.shape}")
    if points.ndim != 4 or valid.shape != points.shape[:3] or coords.shape != points.shape[:3] + (2,):
        raise ValueError("local_points, local_valid, and pixel_coords shapes are inconsistent.")
    if points.shape[:2] != scores.shape:
        raise ValueError(f"local point grid {points.shape[:2]} must match patch_score {scores.shape}")
    return scores, points, valid, coords


def geometry_peak_weights(
    local_points: np.ndarray,
    local_valid: np.ndarray,
    channel_names: tuple[str, ...] | None = None,
    mode: PeakMode = "combined",
) -> np.ndarray:
    points = np.asarray(local_points, dtype=np.float32)
    valid = np.asarray(local_valid, dtype=bool)
    geom = geometry_residual_components(points, valid, channel_names=channel_names)
    if mode == "uniform":
        raw = np.ones(valid.shape, dtype=np.float32)
    elif mode == "reconstruction":
        raw = geom["reconstruction"]
    elif mode == "plane_normal":
        raw = geom["plane"] + geom["normal"]
    elif mode == "depth":
        raw = geom["depth"]
    else:
        raw = geom["reconstruction"] + geom["plane"] + geom["normal"] + geom["depth"]
    weights = rank_normalize_per_patch(raw, valid)
    return np.where(valid, weights, 0.0).astype(np.float32)


def geometry_residual_components(
    local_points: np.ndarray,
    local_valid: np.ndarray,
    channel_names: tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    points = np.asarray(local_points, dtype=np.float32)
    valid = np.asarray(local_valid, dtype=bool)
    xyz_idx = channel_indices(channel_names, ("rel_x", "rel_y", "rel_z"), points.shape[-1], fallback=(0, 1, 2))
    xyz = points[..., list(xyz_idx)]
    center = masked_median(xyz, valid)
    reconstruction = np.sqrt(np.maximum(np.sum((xyz - center[..., None, :]) ** 2, axis=-1), 0.0))

    plane_idx = channel_index(channel_names, "plane_residual", points.shape[-1], fallback=None)
    if plane_idx is None:
        plane = np.abs(xyz[..., 2] - masked_median(xyz[..., 2:3], valid)[..., 0, None])
    else:
        plane = np.abs(points[..., plane_idx])

    norm_idx = channel_indices(channel_names, ("normal_x", "normal_y", "normal_z"), points.shape[-1], fallback=None)
    if norm_idx is None:
        normal = np.zeros(valid.shape, dtype=np.float32)
    else:
        normals = points[..., list(norm_idx)]
        med_n = masked_median(normals, valid)
        normal = np.sqrt(np.maximum(np.sum((normals - med_n[..., None, :]) ** 2, axis=-1), 0.0))

    depth_idx = channel_index(channel_names, "norm_depth", points.shape[-1], fallback=3 if points.shape[-1] > 3 else None)
    if depth_idx is None:
        depth = np.zeros(valid.shape, dtype=np.float32)
    else:
        d = points[..., depth_idx]
        depth = np.abs(d - masked_median(d[..., None], valid)[..., 0, None])

    return {
        "reconstruction": sanitize(reconstruction, valid),
        "plane": sanitize(plane, valid),
        "normal": sanitize(normal, valid),
        "depth": sanitize(depth, valid),
    }


def masked_median(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    out = np.zeros(vals.shape[:2] + (vals.shape[-1],), dtype=np.float32)
    for gy in range(vals.shape[0]):
        for gx in range(vals.shape[1]):
            if np.any(mask[gy, gx]):
                out[gy, gx] = np.median(vals[gy, gx, mask[gy, gx]], axis=0)
    return out


def sanitize(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    out[~valid] = 0.0
    return out


def rank_normalize_per_patch(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    out = np.zeros(vals.shape, dtype=np.float32)
    for gy in range(vals.shape[0]):
        for gx in range(vals.shape[1]):
            m = mask[gy, gx]
            if not np.any(m):
                continue
            v = vals[gy, gx, m]
            if np.nanmax(v) <= np.nanmin(v):
                out[gy, gx, m] = 1.0
                continue
            order = np.argsort(v, kind="mergesort")
            ranks = np.empty_like(order, dtype=np.float32)
            ranks[order] = np.linspace(0.2, 1.0, len(order), dtype=np.float32)
            out[gy, gx, m] = ranks
    return out


def fill_region(acc: np.ndarray, count: np.ndarray, xs: np.ndarray, ys: np.ndarray, value: float) -> None:
    y1, y2 = int(np.min(ys)), int(np.max(ys)) + 1
    x1, x2 = int(np.min(xs)), int(np.max(xs)) + 1
    acc[y1:y2, x1:x2] += float(value)
    count[y1:y2, x1:x2] += 1.0


def splat_peak(out: np.ndarray, count: np.ndarray, x: int, y: int, value: float, radius: int) -> None:
    h, w = out.shape
    r = max(0, int(radius))
    y1, y2 = max(0, y - r), min(h, y + r + 1)
    x1, x2 = max(0, x - r), min(w, x + r + 1)
    out[y1:y2, x1:x2] = np.maximum(out[y1:y2, x1:x2], float(value))
    count[y1:y2, x1:x2] += 1.0


def channel_index(channel_names: tuple[str, ...] | None, name: str, dim: int, fallback: int | None) -> int | None:
    if channel_names is not None and name in channel_names:
        return int(channel_names.index(name))
    if fallback is not None and 0 <= fallback < dim:
        return int(fallback)
    return None


def channel_indices(
    channel_names: tuple[str, ...] | None,
    names: tuple[str, ...],
    dim: int,
    fallback: tuple[int, ...] | None,
) -> tuple[int, ...] | None:
    if channel_names is not None and all(name in channel_names for name in names):
        return tuple(int(channel_names.index(name)) for name in names)
    if fallback is not None and all(0 <= idx < dim for idx in fallback):
        return tuple(int(idx) for idx in fallback)
    return None
