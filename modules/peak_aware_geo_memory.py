from __future__ import annotations

"""
Position-aware geometry memory for Workflow 4.6 P-LSRE.

The memory is built from normal support z_geo tokens only. It returns H_geo
patch residuals; peak redistribution is handled separately inside H_geo.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from modules.raw_geo_memory import RawGeoMemory


MemoryMode = Literal["position", "global"]
DistanceMode = Literal["knn", "prototype", "mahalanobis"]


@dataclass
class PeakAwareGeoMemory:
    raw_memory: RawGeoMemory
    grid: tuple[int, int]

    @classmethod
    def fit(
        cls,
        support_tokens: np.ndarray,
        support_valid: np.ndarray | None = None,
        memory_mode: MemoryMode = "position",
        distance: DistanceMode = "knn",
        k_neighbors: int = 1,
        neighbor_radius: int = 0,
        support_valid_ratio: np.ndarray | None = None,
        valid_ratio_filter_quantile: float | None = 10.0,
        covariance_ridge: float = 1e-3,
        covariance_shrinkage: float = 0.10,
    ) -> "PeakAwareGeoMemory":
        tokens, valid, grid, ratios = normalize_support(support_tokens, support_valid, support_valid_ratio)
        raw = RawGeoMemory.fit(
            tokens,
            valid,
            grid=grid,
            mode=memory_mode,
            distance=distance,
            k_neighbors=k_neighbors,
            neighbor_radius=neighbor_radius if memory_mode == "position" else 0,
            support_valid_ratio=ratios,
            valid_ratio_filter_quantile=valid_ratio_filter_quantile,
            covariance_ridge=covariance_ridge,
            covariance_shrinkage=covariance_shrinkage,
        )
        return cls(raw, grid)

    def score(
        self,
        query_tokens: np.ndarray,
        query_valid: np.ndarray | None = None,
        calibration: str = "position_mad",
        query_valid_ratio: np.ndarray | None = None,
        valid_aware: bool = True,
    ) -> np.ndarray:
        tokens, valid, grid, ratios = normalize_query(query_tokens, query_valid, query_valid_ratio, self.grid)
        score = self.raw_memory.score(
            tokens,
            valid,
            calibration=calibration,
            query_valid_ratio=ratios,
            valid_aware=valid_aware,
        )
        return score.reshape(grid).astype(np.float32)

    def distance_profile(self, query_tokens: np.ndarray, query_valid: np.ndarray | None = None, top_k: int = 3) -> dict[str, np.ndarray]:
        tokens, valid, grid, _ratios = normalize_query(query_tokens, query_valid, None, self.grid)
        prof = self.raw_memory.distance_profile(tokens, valid, top_k=top_k)
        return {key: value.reshape(grid) if value.shape == (grid[0] * grid[1],) else value for key, value in prof.items()}


def normalize_support(
    support_tokens: np.ndarray,
    support_valid: np.ndarray | None,
    support_valid_ratio: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], np.ndarray | None]:
    arr = np.asarray(support_tokens, dtype=np.float32)
    if arr.ndim == 4:
        n, gh, gw, d = arr.shape
        tokens = arr.reshape(n, gh * gw, d)
        grid = (gh, gw)
    elif arr.ndim == 3:
        n, patches, d = arr.shape
        side = int(round(np.sqrt(patches)))
        grid = (side, side) if side * side == patches else (patches, 1)
        tokens = arr
    else:
        raise ValueError(f"support_tokens must be [N,H,W,D] or [N,P,D], got {arr.shape}")
    if support_valid is None:
        valid = np.isfinite(tokens).all(axis=-1)
    else:
        valid_arr = np.asarray(support_valid, dtype=bool)
        valid = valid_arr.reshape(tokens.shape[:2]) if valid_arr.ndim >= 3 else valid_arr
    if valid.shape != tokens.shape[:2]:
        raise ValueError(f"support_valid must match support token grid, got {valid.shape} and {tokens.shape[:2]}")
    ratios = None
    if support_valid_ratio is not None:
        ratios = np.asarray(support_valid_ratio, dtype=np.float32).reshape(tokens.shape[:2])
    return tokens.astype(np.float32), valid.astype(bool), grid, ratios


def normalize_query(
    query_tokens: np.ndarray,
    query_valid: np.ndarray | None,
    query_valid_ratio: np.ndarray | None,
    expected_grid: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], np.ndarray | None]:
    arr = np.asarray(query_tokens, dtype=np.float32)
    gh, gw = expected_grid
    if arr.ndim == 3:
        if arr.shape[:2] != expected_grid:
            raise ValueError(f"query token grid must be {expected_grid}, got {arr.shape[:2]}")
        tokens = arr.reshape(gh * gw, arr.shape[-1])
    elif arr.ndim == 2:
        if arr.shape[0] != gh * gw:
            raise ValueError(f"query_tokens must have {gh * gw} positions, got {arr.shape[0]}")
        tokens = arr
    else:
        raise ValueError(f"query_tokens must be [H,W,D] or [P,D], got {arr.shape}")
    if query_valid is None:
        valid = np.isfinite(tokens).all(axis=-1)
    else:
        valid = np.asarray(query_valid, dtype=bool).reshape(gh * gw)
    ratios = None
    if query_valid_ratio is not None:
        ratios = np.asarray(query_valid_ratio, dtype=np.float32).reshape(gh * gw)
    return tokens.astype(np.float32), valid.astype(bool), expected_grid, ratios
