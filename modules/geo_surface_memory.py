from __future__ import annotations

"""
Position-aware normal memory for learned local 3D surface tokens.

Purpose:
Build H_geo from z_geo tokens and normal support only. This module does not
consume RGB maps, Cross maps, test GT, or image-level fusion outputs.

Example:
memory = GeoSurfaceMemory.fit(support_tokens, support_valid, grid=16)
H_geo = memory.score(query_tokens, query_valid).reshape(16, 16)
"""

from dataclasses import dataclass

import numpy as np


EPS = 1e-6


@dataclass
class GeoSurfaceMemory:
    grid: int
    mode: str
    support_tokens: np.ndarray
    support_valid: np.ndarray
    self_residuals: np.ndarray
    global_center: float
    global_scale: float
    position_center: np.ndarray
    position_scale: np.ndarray
    k_neighbors: int = 1
    neighbor_radius: int = 0

    @classmethod
    def fit(
        cls,
        support_tokens: np.ndarray,
        support_valid: np.ndarray | None,
        grid: int,
        mode: str = "position",
        k_neighbors: int = 1,
        neighbor_radius: int = 0,
    ) -> "GeoSurfaceMemory":
        tokens = np.asarray(support_tokens, dtype=np.float32)
        if tokens.ndim != 3 or tokens.shape[1] != grid * grid:
            raise ValueError(f"support_tokens must be [N, {grid * grid}, D], got {tokens.shape}")
        valid = support_valid if support_valid is not None else np.isfinite(tokens).all(axis=-1)
        valid = np.asarray(valid, dtype=bool)
        self_residuals = leave_one_out_residuals(tokens, valid, grid, mode, k_neighbors, neighbor_radius)
        center, scale = robust_location_scale(self_residuals[valid])
        pos_center = np.zeros((grid * grid,), dtype=np.float32)
        pos_scale = np.ones((grid * grid,), dtype=np.float32)
        for pos in range(grid * grid):
            mask = valid[:, pos]
            c, s = robust_location_scale(self_residuals[:, pos][mask])
            pos_center[pos] = c if np.isfinite(c) else center
            pos_scale[pos] = s if np.isfinite(s) and s > EPS else scale
        return cls(
            grid=grid,
            mode=mode,
            support_tokens=tokens,
            support_valid=valid,
            self_residuals=self_residuals.astype(np.float32),
            global_center=float(center),
            global_scale=float(scale),
            position_center=pos_center,
            position_scale=pos_scale,
            k_neighbors=int(k_neighbors),
            neighbor_radius=int(neighbor_radius),
        )

    def raw_distance(self, query_tokens: np.ndarray, query_valid: np.ndarray | None = None) -> np.ndarray:
        query = np.asarray(query_tokens, dtype=np.float32)
        if query.ndim != 2 or query.shape[0] != self.grid * self.grid:
            raise ValueError(f"query_tokens must be [P, D], got {query_tokens.shape}")
        valid = query_valid if query_valid is not None else np.isfinite(query).all(axis=-1)
        valid = np.asarray(valid, dtype=bool)
        out = np.zeros((self.grid * self.grid,), dtype=np.float32)
        for pos in range(self.grid * self.grid):
            if not valid[pos]:
                continue
            refs = reference_tokens_for_position(
                self.support_tokens, self.support_valid, self.grid, pos, self.mode, self.neighbor_radius
            )
            out[pos] = robust_knn_distance(query[pos], refs, self.k_neighbors)
        return out

    def score(self, query_tokens: np.ndarray, query_valid: np.ndarray | None = None, calibration: str = "position_mad") -> np.ndarray:
        raw = self.raw_distance(query_tokens, query_valid)
        if calibration == "none":
            out = raw
        elif calibration == "global_mad":
            out = np.maximum((raw - self.global_center) / max(self.global_scale, EPS), 0.0)
        else:
            out = np.maximum((raw - self.position_center) / np.maximum(self.position_scale, EPS), 0.0)
        out[~np.isfinite(out)] = 0.0
        return out.astype(np.float32)


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    vals = np.asarray(values, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    std = float(vals.std(ddof=0))
    return med, max(1.4826 * mad, std, EPS)


def patch_neighbors(pos: int, grid: int, radius: int) -> list[int]:
    if radius <= 0:
        return [pos]
    y, x = divmod(pos, grid)
    out = []
    for yy in range(max(0, y - radius), min(grid, y + radius + 1)):
        for xx in range(max(0, x - radius), min(grid, x + radius + 1)):
            out.append(yy * grid + xx)
    return out


def reference_tokens_for_position(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    grid: int,
    pos: int,
    mode: str,
    neighbor_radius: int,
) -> np.ndarray:
    if mode == "global":
        refs = support_tokens[support_valid]
    else:
        positions = patch_neighbors(pos, grid, neighbor_radius)
        blocks = []
        for p in positions:
            mask = support_valid[:, p]
            if np.any(mask):
                blocks.append(support_tokens[:, p][mask])
        refs = np.concatenate(blocks, axis=0) if blocks else support_tokens[support_valid]
    if refs.size == 0:
        refs = support_tokens.reshape(-1, support_tokens.shape[-1])
    return refs.astype(np.float32)


def robust_knn_distance(query: np.ndarray, refs: np.ndarray, k: int = 1) -> float:
    if refs.size == 0:
        return 0.0
    diff = refs.astype(np.float32) - query.astype(np.float32)[None, :]
    dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0))
    kk = max(1, min(int(k), dist.size))
    vals = np.partition(dist, kk - 1)[:kk]
    return float(vals.mean())


def leave_one_out_residuals(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    grid: int,
    mode: str,
    k_neighbors: int,
    neighbor_radius: int,
) -> np.ndarray:
    tokens = np.asarray(support_tokens, dtype=np.float32)
    valid = np.asarray(support_valid, dtype=bool)
    out = np.zeros(tokens.shape[:2], dtype=np.float32)
    for sample_idx in range(tokens.shape[0]):
        for pos in range(grid * grid):
            if not valid[sample_idx, pos]:
                continue
            refs = reference_tokens_for_position(tokens, valid, grid, pos, mode, neighbor_radius)
            own = tokens[sample_idx, pos]
            if refs.shape[0] > 1:
                keep = np.sqrt(np.maximum(np.sum((refs - own[None, :]) ** 2, axis=1), 0.0)) > EPS
                if np.any(keep):
                    refs = refs[keep]
            out[sample_idx, pos] = robust_knn_distance(own, refs, k_neighbors)
    return out

