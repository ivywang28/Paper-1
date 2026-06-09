from __future__ import annotations

"""
Raw local 3D point patch extraction for Workflow 4.1.

The extractor consumes aligned XYZ/depth/normal/valid maps and returns a fixed
K-point local surface packet for every patch on the RGB-3D patch grid. It does
not consume anomaly labels, test GT, RGB residuals, or fused heatmaps.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np


EPS = 1e-6


SamplingMode = Literal["grid", "knn", "radius"]


@dataclass(frozen=True)
class RawLocalPointExtractorConfig:
    patch_grid: tuple[int, int] | int = (16, 16)
    num_points: int = 64
    sampling: SamplingMode = "grid"
    patch_size: tuple[int, int] | None = None
    patch_stride: tuple[int, int] | None = None
    radius: float | None = None
    normalize_local_coords: bool = True
    local_scale_percentile: float = 75.0
    include_normals: bool = False
    estimate_normals_if_missing: bool = True
    include_plane_residual: bool = False
    include_global_height_features: bool = False
    include_raw_relative_xyz: bool = False
    seed: int = 0


@dataclass(frozen=True)
class RawLocalPointBatch:
    local_points: np.ndarray
    local_valid: np.ndarray
    token_pixel_coords: np.ndarray
    patch_center_xyz: np.ndarray
    valid_ratio: np.ndarray
    local_scale: np.ndarray
    channel_names: tuple[str, ...]


class RawLocalPointExtractor:
    def __init__(self, config: RawLocalPointExtractorConfig) -> None:
        self.config = config

    def extract(
        self,
        xyz: np.ndarray,
        depth: np.ndarray | None = None,
        normal: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        category_ids: np.ndarray | None = None,
        object_ids: np.ndarray | None = None,
    ) -> RawLocalPointBatch:
        del category_ids, object_ids
        xyz_arr = ensure_map(xyz, 3, "xyz")
        n, height, width, _ = xyz_arr.shape
        depth_arr = ensure_map(depth, 1, "depth") if depth is not None else xyz_arr[..., 2:3].copy()
        if depth_arr.shape[:3] != xyz_arr.shape[:3]:
            raise ValueError("depth must share [N, H, W] with xyz.")
        valid = ensure_valid(valid_mask, xyz_arr)
        normal_arr = self._resolve_normals(xyz_arr, valid, normal)

        grid_h, grid_w = normalize_grid(self.config.patch_grid)
        k_points = int(self.config.num_points)
        channel_names = channel_names_for(
            self.config.include_normals,
            self.config.include_plane_residual,
            self.config.include_global_height_features,
            self.config.include_raw_relative_xyz,
        )
        local_points = np.zeros((n, grid_h, grid_w, k_points, len(channel_names)), dtype=np.float32)
        local_valid = np.zeros((n, grid_h, grid_w, k_points), dtype=bool)
        token_pixel_coords = np.zeros((n, grid_h, grid_w, k_points, 2), dtype=np.float32)
        patch_center_xyz = np.zeros((n, grid_h, grid_w, 3), dtype=np.float32)
        valid_ratio = np.zeros((n, grid_h, grid_w), dtype=np.float32)
        local_scale = np.ones((n, grid_h, grid_w), dtype=np.float32)

        for sample_idx in range(n):
            sample_valid = valid[sample_idx]
            global_yx = np.argwhere(sample_valid)
            global_xyz = xyz_arr[sample_idx, sample_valid]
            global_z_center, global_z_scale = global_height_stats(global_xyz)
            for gy in range(grid_h):
                for gx in range(grid_w):
                    y0, y1, x0, x1 = patch_bounds(gy, gx, grid_h, grid_w, height, width, self.config)
                    center = patch_center(xyz_arr[sample_idx], sample_valid, y0, y1, x0, x1, global_xyz)
                    patch_center_xyz[sample_idx, gy, gx] = center
                    selected_yx = self._sample_points(
                        xyz_arr[sample_idx],
                        sample_valid,
                        center,
                        global_yx,
                        global_xyz,
                        y0,
                        y1,
                        x0,
                        x1,
                    )
                    valid_count = min(len(selected_yx), k_points)
                    valid_ratio[sample_idx, gy, gx] = valid_count / max(k_points, 1)
                    if valid_count == 0:
                        continue
                    chosen = selected_yx[:valid_count]
                    raw_xyz = xyz_arr[sample_idx, chosen[:, 0], chosen[:, 1]]
                    raw_depth = depth_arr[sample_idx, chosen[:, 0], chosen[:, 1], 0]
                    raw_normal = normal_arr[sample_idx, chosen[:, 0], chosen[:, 1]]
                    scale = local_coordinate_scale(raw_xyz, center, self.config)
                    local_scale[sample_idx, gy, gx] = scale
                    rows = encode_local_points(
                        raw_xyz,
                        raw_depth,
                        raw_normal,
                        center,
                        scale,
                        self.config.include_normals,
                        self.config.include_plane_residual,
                        self.config.include_global_height_features,
                        global_z_center,
                        global_z_scale,
                        self.config.include_raw_relative_xyz,
                    )
                    local_points[sample_idx, gy, gx, :valid_count] = rows
                    local_valid[sample_idx, gy, gx, :valid_count] = True
                    token_pixel_coords[sample_idx, gy, gx, :valid_count, 0] = chosen[:, 1].astype(np.float32)
                    token_pixel_coords[sample_idx, gy, gx, :valid_count, 1] = chosen[:, 0].astype(np.float32)

        return RawLocalPointBatch(
            local_points=local_points,
            local_valid=local_valid,
            token_pixel_coords=token_pixel_coords,
            patch_center_xyz=patch_center_xyz,
            valid_ratio=valid_ratio,
            local_scale=local_scale[..., None],
            channel_names=channel_names,
        )

    def _resolve_normals(self, xyz: np.ndarray, valid: np.ndarray, normal: np.ndarray | None) -> np.ndarray:
        if normal is not None:
            normal_arr = ensure_map(normal, 3, "normal")
            if normal_arr.shape[:3] != xyz.shape[:3]:
                raise ValueError("normal must share [N, H, W] with xyz.")
            return orient_normals(np.nan_to_num(normal_arr.astype(np.float32), nan=0.0), valid)
        if self.config.estimate_normals_if_missing:
            return estimate_normals_from_xyz(xyz, valid)
        return np.zeros_like(xyz, dtype=np.float32)

    def _sample_points(
        self,
        xyz: np.ndarray,
        valid: np.ndarray,
        center_xyz: np.ndarray,
        global_yx: np.ndarray,
        global_xyz: np.ndarray,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
    ) -> np.ndarray:
        if self.config.sampling == "grid":
            local_valid = valid[y0:y1, x0:x1]
            yx = np.argwhere(local_valid)
            if yx.size == 0:
                return np.zeros((0, 2), dtype=np.int64)
            yx[:, 0] += y0
            yx[:, 1] += x0
            pixel_center = np.asarray([(y0 + y1 - 1) * 0.5, (x0 + x1 - 1) * 0.5], dtype=np.float32)
            order = np.argsort(np.sum((yx.astype(np.float32) - pixel_center[None, :]) ** 2, axis=1), kind="mergesort")
            return yx[order]

        if global_yx.size == 0:
            return np.zeros((0, 2), dtype=np.int64)
        dist = np.sqrt(np.maximum(np.sum((global_xyz - center_xyz[None, :]) ** 2, axis=1), 0.0))
        if self.config.sampling == "radius" or self.config.radius is not None:
            radius = float(self.config.radius if self.config.radius is not None else np.percentile(dist, 10.0))
            keep = dist <= max(radius, EPS)
            if np.any(keep):
                idx = np.flatnonzero(keep)
                idx = idx[np.argsort(dist[idx], kind="mergesort")]
                return global_yx[idx]
        order = np.argsort(dist, kind="mergesort")
        return global_yx[order]


def normalize_grid(grid: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(grid, int):
        return int(grid), int(grid)
    return int(grid[0]), int(grid[1])


def ensure_map(arr: np.ndarray | None, channels: int, name: str) -> np.ndarray:
    if arr is None:
        raise ValueError(f"{name} map is required.")
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim == 3 and channels == 1:
        out = out[..., None]
    if out.ndim != 4 or out.shape[-1] != channels:
        raise ValueError(f"{name} must be [N, H, W, {channels}], got {out.shape}")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def ensure_valid(valid_mask: np.ndarray | None, xyz: np.ndarray) -> np.ndarray:
    if valid_mask is None:
        return np.isfinite(xyz).all(axis=-1)
    valid = np.asarray(valid_mask)
    if valid.ndim == 4:
        valid = valid[..., 0]
    if valid.ndim != 3 or valid.shape != xyz.shape[:3]:
        raise ValueError(f"valid_mask must be [N, H, W] or [N, H, W, 1], got {valid_mask.shape}")
    return valid.astype(bool) & np.isfinite(xyz).all(axis=-1)


def channel_names_for(
    include_normals: bool,
    include_plane_residual: bool,
    include_global_height_features: bool = False,
    include_raw_relative_xyz: bool = False,
) -> tuple[str, ...]:
    names = []
    if include_raw_relative_xyz:
        names += ["raw_rel_x", "raw_rel_y", "raw_rel_z"]
    names += ["rel_x", "rel_y", "rel_z", "norm_depth", "local_z"]
    if include_global_height_features:
        names += ["patch_global_z", "point_global_z", "global_height_residual"]
    if include_normals:
        names += ["normal_x", "normal_y", "normal_z"]
    names += ["valid_indicator"]
    if include_plane_residual:
        names += ["plane_residual"]
    return tuple(names)


def patch_bounds(
    gy: int,
    gx: int,
    grid_h: int,
    grid_w: int,
    height: int,
    width: int,
    cfg: RawLocalPointExtractorConfig,
) -> tuple[int, int, int, int]:
    if cfg.patch_size is not None and cfg.patch_stride is not None:
        ph, pw = int(cfg.patch_size[0]), int(cfg.patch_size[1])
        sy, sx = int(cfg.patch_stride[0]), int(cfg.patch_stride[1])
        y0 = gy * sy
        x0 = gx * sx
        y1 = y0 + ph
        x1 = x0 + pw
    else:
        y_edges = np.linspace(0, height, grid_h + 1)
        x_edges = np.linspace(0, width, grid_w + 1)
        y0, y1 = int(round(y_edges[gy])), int(round(y_edges[gy + 1]))
        x0, x1 = int(round(x_edges[gx])), int(round(x_edges[gx + 1]))
    y0 = max(0, min(height - 1, y0))
    x0 = max(0, min(width - 1, x0))
    y1 = max(y0 + 1, min(height, y1))
    x1 = max(x0 + 1, min(width, x1))
    return y0, y1, x0, x1


def patch_center(
    xyz: np.ndarray,
    valid: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    global_xyz: np.ndarray,
) -> np.ndarray:
    patch_valid = valid[y0:y1, x0:x1]
    if np.any(patch_valid):
        return np.median(xyz[y0:y1, x0:x1][patch_valid], axis=0).astype(np.float32)
    cy = min(max(int(round((y0 + y1 - 1) * 0.5)), 0), xyz.shape[0] - 1)
    cx = min(max(int(round((x0 + x1 - 1) * 0.5)), 0), xyz.shape[1] - 1)
    if valid[cy, cx]:
        return xyz[cy, cx].astype(np.float32)
    if global_xyz.size:
        return np.median(global_xyz, axis=0).astype(np.float32)
    return np.zeros(3, dtype=np.float32)


def local_coordinate_scale(raw_xyz: np.ndarray, center_xyz: np.ndarray, cfg: RawLocalPointExtractorConfig) -> float:
    if raw_xyz.size == 0 or not cfg.normalize_local_coords:
        return 1.0
    dist = np.sqrt(np.maximum(np.sum((raw_xyz - center_xyz[None, :]) ** 2, axis=1), 0.0))
    positive = dist[np.isfinite(dist) & (dist > EPS)]
    if positive.size == 0:
        return 1.0
    return float(max(np.percentile(positive, cfg.local_scale_percentile), EPS))


def encode_local_points(
    raw_xyz: np.ndarray,
    raw_depth: np.ndarray,
    raw_normal: np.ndarray,
    center_xyz: np.ndarray,
    scale: float,
    include_normals: bool,
    include_plane_residual: bool,
    include_global_height_features: bool,
    global_z_center: float,
    global_z_scale: float,
    include_raw_relative_xyz: bool = False,
) -> np.ndarray:
    raw_rel = raw_xyz - center_xyz[None, :]
    rel = raw_rel / max(scale, EPS)
    center_depth = float(center_xyz[2])
    norm_depth = ((raw_depth - center_depth) / max(scale, EPS))[:, None]
    local_z = rel[:, 2:3]
    parts = []
    if include_raw_relative_xyz:
        parts.append(raw_rel.astype(np.float32))
    parts.extend([rel, norm_depth, local_z])
    if include_global_height_features:
        patch_global = np.full((raw_xyz.shape[0], 1), (center_xyz[2] - global_z_center) / max(global_z_scale, EPS), dtype=np.float32)
        point_global = ((raw_xyz[:, 2] - global_z_center) / max(global_z_scale, EPS))[:, None]
        height_residual = ((raw_xyz[:, 2] - center_xyz[2]) / max(global_z_scale, EPS))[:, None]
        parts.extend([patch_global, point_global, height_residual])
    if include_normals:
        parts.append(normalize_normals(raw_normal))
    parts.append(np.ones((raw_xyz.shape[0], 1), dtype=np.float32))
    if include_plane_residual:
        parts.append(point_to_plane_residual(raw_xyz, center_xyz, scale)[:, None])
    return np.nan_to_num(np.concatenate(parts, axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def normalize_normals(normal: np.ndarray) -> np.ndarray:
    arr = np.asarray(normal, dtype=np.float32)
    denom = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), EPS)
    return arr / denom


def orient_normals(normal: np.ndarray, valid: np.ndarray) -> np.ndarray:
    arr = np.asarray(normal, dtype=np.float32).copy()
    flip = arr[..., 2] < 0
    arr[flip] *= -1.0
    arr[~valid] = 0.0
    return normalize_normals(arr.reshape(-1, 3)).reshape(arr.shape).astype(np.float32)


def global_height_stats(global_xyz: np.ndarray) -> tuple[float, float]:
    if global_xyz.size == 0:
        return 0.0, 1.0
    z = np.asarray(global_xyz[:, 2], dtype=np.float32)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return 0.0, 1.0
    center = float(np.median(z))
    scale = float(np.percentile(z, 90) - np.percentile(z, 10))
    return center, max(scale, EPS)


def point_to_plane_residual(raw_xyz: np.ndarray, center_xyz: np.ndarray, scale: float) -> np.ndarray:
    if raw_xyz.shape[0] < 3:
        return np.zeros((raw_xyz.shape[0],), dtype=np.float32)
    centered = raw_xyz - raw_xyz.mean(axis=0, keepdims=True)
    try:
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
        plane_normal = vt[-1]
    except np.linalg.LinAlgError:
        return np.zeros((raw_xyz.shape[0],), dtype=np.float32)
    residual = np.abs((raw_xyz - center_xyz[None, :]) @ plane_normal) / max(scale, EPS)
    return np.nan_to_num(residual, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def estimate_normals_from_xyz(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    arr = np.asarray(xyz, dtype=np.float32)
    dzdy = np.gradient(arr, axis=1)
    dzdx = np.gradient(arr, axis=2)
    normals = np.cross(dzdx, dzdy)
    denom = np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), EPS)
    normals = normals / denom
    normals = orient_normals(normals, valid)
    return np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
