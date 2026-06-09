from __future__ import annotations

"""
Support-only position-aware memory shared by FG-TREM residual heads.

This module computes residual evidence maps from feature tokens only. It does
not fuse branches and does not consume test GT or anomaly labels.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from modules.raw_geo_memory import RawGeoMemory


MemoryMode = Literal["position", "global"]
DistanceMode = Literal["knn", "prototype", "mahalanobis"]


@dataclass
class TriResidualMemory:
    memory: RawGeoMemory
    grid: tuple[int, int]

    @classmethod
    def fit(
        cls,
        support_tokens: np.ndarray,
        support_valid: np.ndarray | None = None,
        mode: MemoryMode = "position",
        distance: DistanceMode = "knn",
        k_neighbors: int = 1,
        neighbor_radius: int = 0,
        support_valid_ratio: np.ndarray | None = None,
        valid_ratio_filter_quantile: float | None = None,
        covariance_ridge: float = 1e-3,
        covariance_shrinkage: float = 0.10,
    ) -> "TriResidualMemory":
        tokens, valid, grid, ratios = normalize_support_tokens(support_tokens, support_valid, support_valid_ratio)
        mem = RawGeoMemory.fit(
            tokens,
            valid,
            grid=grid,
            mode=mode,
            distance=distance,
            k_neighbors=k_neighbors,
            neighbor_radius=neighbor_radius if mode == "position" else 0,
            support_valid_ratio=ratios,
            valid_ratio_filter_quantile=valid_ratio_filter_quantile,
            covariance_ridge=covariance_ridge,
            covariance_shrinkage=covariance_shrinkage,
        )
        return cls(mem, grid)

    def score(
        self,
        query_tokens: np.ndarray,
        query_valid: np.ndarray | None = None,
        calibration: str = "position_mad",
        query_valid_ratio: np.ndarray | None = None,
        valid_aware: bool = True,
    ) -> np.ndarray:
        tokens, valid, ratios = normalize_query_tokens(query_tokens, query_valid, query_valid_ratio, self.grid)
        rows = []
        for idx in range(tokens.shape[0]):
            score = self.memory.score(tokens[idx], valid[idx], calibration=calibration, query_valid_ratio=None if ratios is None else ratios[idx], valid_aware=valid_aware)
            rows.append(score.reshape(self.grid))
        return np.asarray(rows, dtype=np.float32)


def normalize_support_tokens(
    tokens: np.ndarray,
    valid: np.ndarray | None,
    valid_ratio: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], np.ndarray | None]:
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim == 4:
        n, gh, gw, dim = arr.shape
        flat = arr.reshape(n, gh * gw, dim)
        grid = (gh, gw)
    elif arr.ndim == 3:
        flat = arr
        side = int(round(np.sqrt(arr.shape[1])))
        grid = (side, side) if side * side == arr.shape[1] else (arr.shape[1], 1)
    else:
        raise ValueError(f"support_tokens must be [N,H,W,D] or [N,P,D], got {arr.shape}")
    if valid is None:
        valid_flat = np.isfinite(flat).all(axis=-1)
    else:
        valid_flat = np.asarray(valid, dtype=bool).reshape(flat.shape[:2])
    ratios = None if valid_ratio is None else np.asarray(valid_ratio, dtype=np.float32).reshape(flat.shape[:2])
    return flat.astype(np.float32), valid_flat.astype(bool), grid, ratios


def normalize_query_tokens(
    tokens: np.ndarray,
    valid: np.ndarray | None,
    valid_ratio: np.ndarray | None,
    grid: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    arr = np.asarray(tokens, dtype=np.float32)
    gh, gw = grid
    if arr.ndim == 4:
        flat = arr.reshape(arr.shape[0], gh * gw, arr.shape[-1])
    elif arr.ndim == 3 and arr.shape[:2] == grid:
        flat = arr.reshape(1, gh * gw, arr.shape[-1])
    elif arr.ndim == 3:
        flat = arr
    elif arr.ndim == 2:
        flat = arr[None, ...]
    else:
        raise ValueError(f"query_tokens must be [N,H,W,D], [H,W,D], [N,P,D], or [P,D], got {arr.shape}")
    if flat.shape[1] != gh * gw:
        raise ValueError(f"query token count must be {gh * gw}, got {flat.shape[1]}")
    if valid is None:
        valid_flat = np.isfinite(flat).all(axis=-1)
    else:
        valid_flat = np.asarray(valid, dtype=bool).reshape(flat.shape[:2])
    ratios = None if valid_ratio is None else np.asarray(valid_ratio, dtype=np.float32).reshape(flat.shape[:2])
    return flat.astype(np.float32), valid_flat.astype(bool), ratios
