from __future__ import annotations

"""
Patch/point to pixel projection helpers for Workflow 6.2.

The helpers are deterministic and label-passive. They only move already
computed patch or point evidence onto the image grid; they do not use GT to tune
or select maps.
"""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


EPS = 1e-8


@dataclass(frozen=True)
class PatchProjectionRecord:
    sample_index: int
    patch_i: int
    patch_j: int
    patch_index: int
    grid_h: int
    grid_w: int
    image_h: int
    image_w: int
    y1: int
    y2: int
    x1: int
    x2: int
    patch_h: int
    patch_w: int
    score: float
    method: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PointProjectionRecord:
    sample_index: int
    patch_i: int
    patch_j: int
    valid_points: int
    invalid_points: int
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    coordinates_in_bounds: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def upsample_patch_scores(
    patch_scores: np.ndarray,
    image_shape: tuple[int, int],
    method: str = "region_fill",
) -> np.ndarray:
    scores = np.asarray(patch_scores, dtype=np.float32)
    squeeze = False
    if scores.ndim == 2:
        scores = scores[None, ...]
        squeeze = True
    if scores.ndim != 3:
        raise ValueError(f"patch_scores must be [H,W] or [N,H,W], got {scores.shape}")
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    rows = []
    for idx in range(scores.shape[0]):
        if method == "bilinear":
            rows.append(resize_float_map(scores[idx], (image_h, image_w)))
        else:
            rows.append(region_fill_patch_scores(scores[idx], (image_h, image_w)))
    out = np.asarray(rows, dtype=np.float32)
    return out[0] if squeeze else out


def region_fill_patch_scores(patch_score: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    score = np.asarray(patch_score, dtype=np.float32)
    if score.ndim != 2:
        raise ValueError(f"patch_score must be [H,W], got {score.shape}")
    gh, gw = score.shape
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    out = np.zeros((image_h, image_w), dtype=np.float32)
    y_edges = np.linspace(0, image_h, gh + 1)
    x_edges = np.linspace(0, image_w, gw + 1)
    for gy in range(gh):
        for gx in range(gw):
            y1, y2 = int(round(y_edges[gy])), int(round(y_edges[gy + 1]))
            x1, x2 = int(round(x_edges[gx])), int(round(x_edges[gx + 1]))
            y2 = max(y1 + 1, min(image_h, y2))
            x2 = max(x1 + 1, min(image_w, x2))
            out[y1:y2, x1:x2] = float(score[gy, gx])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def patch_projection_records(
    patch_scores: np.ndarray,
    image_shape: tuple[int, int],
    method: str = "region_fill",
) -> list[dict[str, Any]]:
    scores = np.asarray(patch_scores, dtype=np.float32)
    if scores.ndim == 2:
        scores = scores[None, ...]
    if scores.ndim != 3:
        raise ValueError(f"patch_scores must be [H,W] or [N,H,W], got {scores.shape}")
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    gh, gw = scores.shape[1:3]
    y_edges = np.linspace(0, image_h, gh + 1)
    x_edges = np.linspace(0, image_w, gw + 1)
    rows: list[dict[str, Any]] = []
    for sample_idx in range(scores.shape[0]):
        for gy in range(gh):
            for gx in range(gw):
                y1, y2 = int(round(y_edges[gy])), int(round(y_edges[gy + 1]))
                x1, x2 = int(round(x_edges[gx])), int(round(x_edges[gx + 1]))
                y2 = max(y1 + 1, min(image_h, y2))
                x2 = max(x1 + 1, min(image_w, x2))
                rows.append(
                    PatchProjectionRecord(
                        sample_index=sample_idx,
                        patch_i=gy,
                        patch_j=gx,
                        patch_index=gy * gw + gx,
                        grid_h=gh,
                        grid_w=gw,
                        image_h=image_h,
                        image_w=image_w,
                        y1=y1,
                        y2=y2,
                        x1=x1,
                        x2=x2,
                        patch_h=y2 - y1,
                        patch_w=x2 - x1,
                        score=float(scores[sample_idx, gy, gx]),
                        method=method,
                    ).to_dict()
                )
    return rows


def point_projection_records(
    pixel_coords: np.ndarray,
    local_valid: np.ndarray,
    image_shape: tuple[int, int],
) -> list[dict[str, Any]]:
    coords = np.asarray(pixel_coords, dtype=np.float32)
    valid = np.asarray(local_valid, dtype=bool)
    if coords.ndim == 4:
        coords = coords[None, ...]
        valid = valid[None, ...]
    if coords.ndim != 5 or coords.shape[:-1] != valid.shape or coords.shape[-1] != 2:
        raise ValueError("pixel_coords must be [N,H,W,K,2] and local_valid must be [N,H,W,K].")
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    rows: list[dict[str, Any]] = []
    for sample_idx in range(coords.shape[0]):
        for gy in range(coords.shape[1]):
            for gx in range(coords.shape[2]):
                m = valid[sample_idx, gy, gx]
                xy = coords[sample_idx, gy, gx, m]
                if xy.size:
                    min_x = float(np.nanmin(xy[:, 0]))
                    max_x = float(np.nanmax(xy[:, 0]))
                    min_y = float(np.nanmin(xy[:, 1]))
                    max_y = float(np.nanmax(xy[:, 1]))
                    in_bounds = bool(min_x >= 0 and min_y >= 0 and max_x < image_w and max_y < image_h)
                else:
                    min_x = max_x = min_y = max_y = float("nan")
                    in_bounds = True
                rows.append(
                    PointProjectionRecord(
                        sample_index=sample_idx,
                        patch_i=gy,
                        patch_j=gx,
                        valid_points=int(m.sum()),
                        invalid_points=int((~m).sum()),
                        min_x=min_x,
                        max_x=max_x,
                        min_y=min_y,
                        max_y=max_y,
                        coordinates_in_bounds=in_bounds,
                    ).to_dict()
                )
    return rows


def resize_float_map(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    src = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if src.shape == shape:
        return src.astype(np.float32)
    return np.asarray(
        Image.fromarray(src, mode="F").resize((int(shape[1]), int(shape[0])), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
