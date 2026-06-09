from __future__ import annotations

"""
Project token-level geometric residuals to dense pixel H_geo maps.
"""

from typing import Literal

import numpy as np


SplatMethod = Literal["nearest", "max", "weighted_mean", "gaussian"]


def splat_token_residuals(
    token_residual: np.ndarray,
    token_pixel_coords: np.ndarray,
    token_valid: np.ndarray,
    image_shape: tuple[int, int],
    method: SplatMethod = "max",
    radius: int = 2,
    geo_observable_mask: np.ndarray | None = None,
) -> np.ndarray:
    residual = np.asarray(token_residual, dtype=np.float32)
    coords = np.asarray(token_pixel_coords, dtype=np.float32)
    valid = np.asarray(token_valid, dtype=bool)
    if residual.ndim == 4:
        residual = residual.reshape(-1)
        coords = coords.reshape(-1, 2)
        valid = valid.reshape(-1)
    elif residual.ndim == 3:
        residual = residual.reshape(-1)
        coords = coords.reshape(-1, 2)
        valid = valid.reshape(-1)
    elif residual.ndim == 2:
        residual = residual.reshape(-1)
        coords = coords.reshape(-1, 2)
        valid = valid.reshape(-1)
    else:
        raise ValueError(f"token_residual must be [Gh,Gw,K] or [N,Gh,Gw,K], got {token_residual.shape}")
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    if method in {"nearest", "max"}:
        dense = np.zeros((image_h, image_w), dtype=np.float32)
        for value, xy, keep in zip(residual, coords, valid):
            if not keep or not np.isfinite(value):
                continue
            x, y = clip_xy(xy, image_w, image_h)
            if method == "nearest":
                dense[y, x] = float(value)
            else:
                dense[y, x] = max(float(dense[y, x]), float(value))
    elif method in {"weighted_mean", "gaussian"}:
        acc = np.zeros((image_h, image_w), dtype=np.float32)
        weight = np.zeros((image_h, image_w), dtype=np.float32)
        sigma = max(float(radius), 1.0) / 2.0
        for value, xy, keep in zip(residual, coords, valid):
            if not keep or not np.isfinite(value):
                continue
            x, y = clip_xy(xy, image_w, image_h)
            for yy in range(max(0, y - radius), min(image_h, y + radius + 1)):
                for xx in range(max(0, x - radius), min(image_w, x + radius + 1)):
                    if method == "gaussian":
                        dist2 = float((yy - y) ** 2 + (xx - x) ** 2)
                        w = float(np.exp(-dist2 / max(2.0 * sigma * sigma, 1e-6)))
                    else:
                        w = 1.0
                    acc[yy, xx] += float(value) * w
                    weight[yy, xx] += w
        dense = np.divide(acc, np.maximum(weight, 1e-6)).astype(np.float32)
        dense[weight <= 0] = 0.0
    else:
        raise ValueError(f"Unsupported splatting method: {method}")
    if geo_observable_mask is not None:
        geo = np.asarray(geo_observable_mask, dtype=bool)
        if geo.shape != dense.shape:
            raise ValueError(f"geo_observable_mask shape {geo.shape} must match dense map {dense.shape}")
        dense = np.where(geo, dense, 0.0)
    dense[~np.isfinite(dense)] = 0.0
    return dense.astype(np.float32)


def clip_xy(xy: np.ndarray, image_w: int, image_h: int) -> tuple[int, int]:
    x = int(round(float(xy[0])))
    y = int(round(float(xy[1])))
    return max(0, min(image_w - 1, x)), max(0, min(image_h - 1, y))
