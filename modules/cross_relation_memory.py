from __future__ import annotations

"""
Position-aware normal correspondence memory for z_cross tokens.

Purpose:
Compute H_cross from learned relation tokens and normal support correspondence
tokens. This is feature-level correspondence residual, not heatmap fusion.
"""

from dataclasses import dataclass

import numpy as np

from modules.geo_surface_memory import EPS, leave_one_out_residuals, robust_location_scale, robust_knn_distance, reference_tokens_for_position


@dataclass
class CrossRelationMemory:
    grid: int
    support_tokens: np.ndarray
    support_valid: np.ndarray
    mode: str = "position"
    k_neighbors: int = 1
    neighbor_radius: int = 0
    self_residuals: np.ndarray | None = None
    center: float = 0.0
    scale: float = 1.0
    position_center: np.ndarray | None = None
    position_scale: np.ndarray | None = None

    @classmethod
    def fit(
        cls,
        support_tokens: np.ndarray,
        support_valid: np.ndarray,
        grid: int,
        mode: str = "position",
        k_neighbors: int = 1,
        neighbor_radius: int = 0,
    ) -> "CrossRelationMemory":
        tokens = np.asarray(support_tokens, dtype=np.float32)
        valid = np.asarray(support_valid, dtype=bool)
        self_res = leave_one_out_residuals(tokens, valid, grid, mode, k_neighbors, neighbor_radius)
        center, scale = robust_location_scale(self_res[valid])
        pos_c = np.zeros((grid * grid,), dtype=np.float32)
        pos_s = np.ones((grid * grid,), dtype=np.float32)
        for pos in range(grid * grid):
            mask = valid[:, pos]
            c, s = robust_location_scale(self_res[:, pos][mask])
            pos_c[pos] = c
            pos_s[pos] = max(s, EPS)
        return cls(grid, tokens, valid, mode, k_neighbors, neighbor_radius, self_res, center, scale, pos_c, pos_s)

    def raw_distance(self, query_tokens: np.ndarray, query_valid: np.ndarray | None = None) -> np.ndarray:
        query = np.asarray(query_tokens, dtype=np.float32)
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
        if calibration == "global_mad":
            out = np.maximum((raw - self.center) / max(self.scale, EPS), 0.0)
        elif calibration == "none":
            out = raw
        else:
            out = np.maximum((raw - self.position_center) / np.maximum(self.position_scale, EPS), 0.0)
        out[~np.isfinite(out)] = 0.0
        return out.astype(np.float32)

