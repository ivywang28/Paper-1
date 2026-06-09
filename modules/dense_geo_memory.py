from __future__ import annotations

"""
Dense-grid H_geo memory for overlapping local surface patches.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from modules.raw_geo_memory import RawGeoMemory, distance_to_refs, distances_to_refs, robust_location_scale


DenseMemoryMode = Literal["exact_position", "local_neighborhood", "coordinate_aware"]
DenseDistanceMode = Literal["knn", "prototype", "mahalanobis"]
EPS = 1e-6


@dataclass
class DenseGeoMemory:
    grid: tuple[int, int]
    mode: DenseMemoryMode
    distance: DenseDistanceMode
    raw_memory: RawGeoMemory | None
    support_tokens: np.ndarray
    support_valid: np.ndarray
    support_centers: np.ndarray | None
    position_center: np.ndarray
    position_scale: np.ndarray
    global_center: float
    global_scale: float
    k_neighbors: int = 1
    neighbor_radius: int = 0
    coordinate_k: int = 9
    covariance_ridge: float = 1e-3
    covariance_shrinkage: float = 0.10

    @classmethod
    def fit(
        cls,
        support_tokens: np.ndarray,
        support_valid: np.ndarray | None,
        grid: tuple[int, int] | int,
        mode: DenseMemoryMode = "exact_position",
        distance: DenseDistanceMode = "knn",
        k_neighbors: int = 1,
        neighbor_radius: int = 0,
        support_valid_ratio: np.ndarray | None = None,
        support_centers: np.ndarray | None = None,
        coordinate_k: int = 9,
        covariance_ridge: float = 1e-3,
        covariance_shrinkage: float = 0.10,
    ) -> "DenseGeoMemory":
        tokens = np.asarray(support_tokens, dtype=np.float32)
        gh, gw = normalize_grid(grid)
        if tokens.ndim != 3 or tokens.shape[1] != gh * gw:
            raise ValueError(f"support_tokens must be [N, {gh * gw}, D], got {tokens.shape}")
        valid = np.asarray(support_valid if support_valid is not None else np.isfinite(tokens).all(axis=-1), dtype=bool)
        if valid.shape != tokens.shape[:2]:
            raise ValueError(f"support_valid must be [N, P], got {valid.shape}")
        if mode in {"exact_position", "local_neighborhood"}:
            radius = 0 if mode == "exact_position" else int(neighbor_radius)
            raw = RawGeoMemory.fit(
                tokens,
                valid,
                grid=(gh, gw),
                mode="position",
                distance=distance,  # type: ignore[arg-type]
                k_neighbors=k_neighbors,
                neighbor_radius=radius,
                support_valid_ratio=support_valid_ratio,
                covariance_ridge=covariance_ridge,
                covariance_shrinkage=covariance_shrinkage,
            )
            return cls(
                grid=(gh, gw),
                mode=mode,
                distance=distance,
                raw_memory=raw,
                support_tokens=raw.support_tokens,
                support_valid=raw.support_valid,
                support_centers=reshape_centers(support_centers, tokens.shape[0], gh * gw),
                position_center=raw.position_center,
                position_scale=raw.position_scale,
                global_center=raw.global_center,
                global_scale=raw.global_scale,
                k_neighbors=int(k_neighbors),
                neighbor_radius=radius,
                coordinate_k=int(coordinate_k),
                covariance_ridge=float(covariance_ridge),
                covariance_shrinkage=float(covariance_shrinkage),
            )
        centers = reshape_centers(support_centers, tokens.shape[0], gh * gw)
        if centers is None:
            centers = default_centers((gh, gw), tokens.shape[0])
        self_res = coordinate_self_residuals(tokens, valid, centers, distance, k_neighbors, coordinate_k, covariance_ridge, covariance_shrinkage)
        global_center, global_scale = robust_location_scale(self_res[valid])
        pos_center = np.zeros((gh * gw,), dtype=np.float32)
        pos_scale = np.ones((gh * gw,), dtype=np.float32)
        for pos in range(gh * gw):
            c, s = robust_location_scale(self_res[:, pos][valid[:, pos]])
            pos_center[pos] = c if np.isfinite(c) else global_center
            pos_scale[pos] = s if np.isfinite(s) and s > EPS else global_scale
        return cls(
            grid=(gh, gw),
            mode=mode,
            distance=distance,
            raw_memory=None,
            support_tokens=tokens,
            support_valid=valid,
            support_centers=centers,
            position_center=pos_center,
            position_scale=pos_scale,
            global_center=float(global_center),
            global_scale=float(global_scale),
            k_neighbors=int(k_neighbors),
            neighbor_radius=int(neighbor_radius),
            coordinate_k=int(coordinate_k),
            covariance_ridge=float(covariance_ridge),
            covariance_shrinkage=float(covariance_shrinkage),
        )

    def score(
        self,
        query_tokens: np.ndarray,
        query_valid: np.ndarray | None = None,
        query_valid_ratio: np.ndarray | None = None,
        query_centers: np.ndarray | None = None,
        calibration: str = "position_mad",
    ) -> np.ndarray:
        query = np.asarray(query_tokens, dtype=np.float32)
        valid = np.asarray(query_valid if query_valid is not None else np.isfinite(query).all(axis=-1), dtype=bool)
        if query.ndim != 2 or query.shape[0] != self.grid[0] * self.grid[1]:
            raise ValueError(f"query_tokens must be [P,D], got {query.shape}")
        if self.raw_memory is not None:
            return self.raw_memory.score(query, valid, calibration=calibration, query_valid_ratio=query_valid_ratio)
        centers = np.asarray(query_centers, dtype=np.float32) if query_centers is not None else default_centers(self.grid, 1)[0]
        raw = np.zeros((query.shape[0],), dtype=np.float32)
        for pos in range(query.shape[0]):
            if not valid[pos]:
                continue
            refs = coordinate_refs(
                self.support_tokens,
                self.support_valid,
                self.support_centers,
                centers[pos],
                self.coordinate_k,
            )
            raw[pos] = distance_to_refs(
                query[pos],
                refs,
                self.distance,  # type: ignore[arg-type]
                self.k_neighbors,
                self.covariance_ridge,
                self.covariance_shrinkage,
            )
        if calibration == "none":
            out = raw
        elif calibration == "global_mad":
            out = np.maximum((raw - self.global_center) / max(self.global_scale, EPS), 0.0)
        else:
            out = np.maximum((raw - self.position_center) / np.maximum(self.position_scale, EPS), 0.0)
        out[~np.isfinite(out)] = 0.0
        return out.astype(np.float32)


def normalize_grid(grid: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(grid, int):
        return int(grid), int(grid)
    return int(grid[0]), int(grid[1])


def reshape_centers(centers: np.ndarray | None, n: int, p: int) -> np.ndarray | None:
    if centers is None:
        return None
    arr = np.asarray(centers, dtype=np.float32)
    if arr.ndim == 5:
        arr = arr.reshape(arr.shape[0], arr.shape[1] * arr.shape[2], arr.shape[-1])
    if arr.ndim == 4:
        arr = arr.reshape(arr.shape[0], arr.shape[1] * arr.shape[2], arr.shape[-1])
    if arr.ndim == 3 and arr.shape[:2] == (n, p):
        return arr
    raise ValueError(f"support_centers must reshape to [N,P,2], got {arr.shape}, expected {(n, p)}")


def default_centers(grid: tuple[int, int], n: int) -> np.ndarray:
    gh, gw = grid
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, gh), np.linspace(0.0, 1.0, gw), indexing="ij")
    centers = np.stack([xx, yy], axis=-1).reshape(1, gh * gw, 2).astype(np.float32)
    return np.repeat(centers, int(n), axis=0)


def coordinate_refs(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    support_centers: np.ndarray | None,
    query_center: np.ndarray,
    coordinate_k: int,
    exclude_sample: int | None = None,
    exclude_pos: int | None = None,
) -> np.ndarray:
    tokens = np.asarray(support_tokens, dtype=np.float32)
    valid = np.asarray(support_valid, dtype=bool).copy()
    centers = support_centers if support_centers is not None else default_centers((1, tokens.shape[1]), tokens.shape[0])
    if exclude_sample is not None and exclude_pos is not None:
        valid[int(exclude_sample), int(exclude_pos)] = False
    idx = np.argwhere(valid)
    if idx.size == 0:
        return np.zeros((0, tokens.shape[-1]), dtype=np.float32)
    ref_centers = centers[idx[:, 0], idx[:, 1]]
    dist = np.sqrt(np.maximum(np.sum((ref_centers - query_center[None, :]) ** 2, axis=1), 0.0))
    take = min(max(1, int(coordinate_k)), dist.size)
    chosen = np.argsort(dist, kind="mergesort")[:take]
    return tokens[idx[chosen, 0], idx[chosen, 1]].astype(np.float32)


def coordinate_self_residuals(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    support_centers: np.ndarray,
    distance: DenseDistanceMode,
    k_neighbors: int,
    coordinate_k: int,
    covariance_ridge: float,
    covariance_shrinkage: float,
) -> np.ndarray:
    out = np.zeros(support_tokens.shape[:2], dtype=np.float32)
    for sample_idx in range(support_tokens.shape[0]):
        for pos in range(support_tokens.shape[1]):
            if not support_valid[sample_idx, pos]:
                continue
            refs = coordinate_refs(support_tokens, support_valid, support_centers, support_centers[sample_idx, pos], coordinate_k, sample_idx, pos)
            out[sample_idx, pos] = distance_to_refs(
                support_tokens[sample_idx, pos],
                refs,
                distance,  # type: ignore[arg-type]
                k_neighbors,
                covariance_ridge,
                covariance_shrinkage,
            )
    return out
