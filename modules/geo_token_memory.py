from __future__ import annotations

"""
Normal-support token memory for fine-grained H_geo residuals.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np


EPS = 1e-6
TokenMemoryMode = Literal["position", "local_bin"]
TokenDistance = Literal["nearest", "mean_top3", "hybrid", "mad"]


@dataclass
class GeoTokenMemory:
    grid: tuple[int, int]
    mode: TokenMemoryMode
    bins: tuple[int, int]
    distance: TokenDistance
    refs_by_key: dict[tuple[int, int], np.ndarray]
    center_by_key: dict[tuple[int, int], float]
    scale_by_key: dict[tuple[int, int], float]
    alpha: float = 0.7

    @classmethod
    def fit(
        cls,
        support_token_features: np.ndarray,
        support_token_valid: np.ndarray,
        support_local_xy: np.ndarray,
        grid: tuple[int, int] | int,
        mode: TokenMemoryMode = "position",
        bins: tuple[int, int] = (4, 4),
        distance: TokenDistance = "hybrid",
        alpha: float = 0.7,
    ) -> "GeoTokenMemory":
        features = reshape_features(support_token_features)
        valid = reshape_valid(support_token_valid)
        xy = reshape_xy(support_local_xy)
        gh, gw = normalize_grid(grid)
        refs: dict[tuple[int, int], list[np.ndarray]] = {}
        for n in range(features.shape[0]):
            for pos in range(features.shape[1]):
                idx = np.flatnonzero(valid[n, pos])
                for token_idx in idx:
                    key = memory_key(pos, xy[n, pos, token_idx], mode, bins)
                    refs.setdefault(key, []).append(features[n, pos, token_idx])
        refs_by_key = {key: np.stack(vals).astype(np.float32) for key, vals in refs.items() if vals}
        all_refs = np.concatenate(list(refs_by_key.values()), axis=0) if refs_by_key else features[valid]
        if all_refs.size == 0:
            all_refs = np.zeros((1, features.shape[-1]), dtype=np.float32)
        centers: dict[tuple[int, int], float] = {}
        scales: dict[tuple[int, int], float] = {}
        for key, arr in refs_by_key.items():
            self_d = leave_one_out_distance(arr)
            center, scale = robust_location_scale(self_d)
            centers[key] = center
            scales[key] = scale
        fallback_key = (-1, -1)
        if fallback_key not in refs_by_key:
            refs_by_key[fallback_key] = all_refs.astype(np.float32)
            center, scale = robust_location_scale(leave_one_out_distance(all_refs))
            centers[fallback_key] = center
            scales[fallback_key] = scale
        return cls(
            grid=(gh, gw),
            mode=mode,
            bins=(int(bins[0]), int(bins[1])),
            distance=distance,
            refs_by_key=refs_by_key,
            center_by_key=centers,
            scale_by_key=scales,
            alpha=float(alpha),
        )

    def score(self, query_token_features: np.ndarray, query_token_valid: np.ndarray, query_local_xy: np.ndarray) -> np.ndarray:
        features = np.asarray(query_token_features, dtype=np.float32)
        valid = np.asarray(query_token_valid, dtype=bool)
        xy = np.asarray(query_local_xy, dtype=np.float32)
        if features.ndim != 3:
            raise ValueError(f"query_token_features must be [P,K,D], got {features.shape}")
        out = np.zeros(features.shape[:2], dtype=np.float32)
        for pos in range(features.shape[0]):
            idx = np.flatnonzero(valid[pos])
            for token_idx in idx:
                key = memory_key(pos, xy[pos, token_idx], self.mode, self.bins)
                refs = self.refs_by_key.get(key, self.refs_by_key[(-1, -1)])
                raw = token_distance(features[pos, token_idx], refs, self.distance, self.alpha)
                if self.distance == "mad":
                    center = self.center_by_key.get(key, self.center_by_key[(-1, -1)])
                    scale = self.scale_by_key.get(key, self.scale_by_key[(-1, -1)])
                    raw = max((raw - center) / max(scale, EPS), 0.0)
                out[pos, token_idx] = raw
        out[~np.isfinite(out)] = 0.0
        return out


def normalize_grid(grid: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(grid, int):
        return int(grid), int(grid)
    return int(grid[0]), int(grid[1])


def reshape_features(features: np.ndarray) -> np.ndarray:
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim == 5:
        n, gh, gw, k, d = arr.shape
        return arr.reshape(n, gh * gw, k, d)
    if arr.ndim == 4:
        return arr
    raise ValueError(f"token_features must be [N,Gh,Gw,K,D] or [N,P,K,D], got {arr.shape}")


def reshape_valid(valid: np.ndarray) -> np.ndarray:
    arr = np.asarray(valid, dtype=bool)
    if arr.ndim == 4:
        n, gh, gw, k = arr.shape
        return arr.reshape(n, gh * gw, k)
    if arr.ndim == 3:
        return arr
    raise ValueError(f"token_valid must be [N,Gh,Gw,K] or [N,P,K], got {arr.shape}")


def reshape_xy(xy: np.ndarray) -> np.ndarray:
    arr = np.asarray(xy, dtype=np.float32)
    if arr.ndim == 5:
        n, gh, gw, k, c = arr.shape
        return arr.reshape(n, gh * gw, k, c)
    if arr.ndim == 4:
        return arr
    raise ValueError(f"local_xy must be [N,Gh,Gw,K,2] or [N,P,K,2], got {arr.shape}")


def memory_key(pos: int, local_xy: np.ndarray, mode: TokenMemoryMode, bins: tuple[int, int]) -> tuple[int, int]:
    if mode == "position":
        return int(pos), 0
    bx, by = local_bin(local_xy, bins)
    return int(pos), int(by * bins[0] + bx)


def local_bin(local_xy: np.ndarray, bins: tuple[int, int]) -> tuple[int, int]:
    x = float(np.clip((float(local_xy[0]) + 1.0) * 0.5, 0.0, 0.999999))
    y = float(np.clip((float(local_xy[1]) + 1.0) * 0.5, 0.0, 0.999999))
    bx = int(x * int(bins[0]))
    by = int(y * int(bins[1]))
    return bx, by


def token_distance(query: np.ndarray, refs: np.ndarray, distance: TokenDistance, alpha: float) -> float:
    dists = euclidean_distances(query, refs)
    if dists.size == 0:
        return 0.0
    take = min(3, dists.size)
    vals = np.partition(dists, take - 1)[:take]
    nearest = float(vals.min())
    mean3 = float(vals.mean())
    if distance == "nearest":
        return nearest
    if distance == "mean_top3":
        return mean3
    if distance in {"hybrid", "mad"}:
        return float(alpha) * nearest + (1.0 - float(alpha)) * mean3
    raise ValueError(f"Unsupported token distance: {distance}")


def euclidean_distances(query: np.ndarray, refs: np.ndarray) -> np.ndarray:
    if refs.size == 0:
        return np.zeros((0,), dtype=np.float32)
    diff = refs.astype(np.float32) - query.astype(np.float32)[None, :]
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0)).astype(np.float32)


def leave_one_out_distance(refs: np.ndarray) -> np.ndarray:
    arr = np.asarray(refs, dtype=np.float32)
    if arr.shape[0] < 2:
        return np.zeros((arr.shape[0],), dtype=np.float32)
    out = np.zeros((arr.shape[0],), dtype=np.float32)
    for i in range(arr.shape[0]):
        keep = np.ones((arr.shape[0],), dtype=bool)
        keep[i] = False
        out[i] = token_distance(arr[i], arr[keep], "nearest", 0.7)
    return out


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    vals = np.asarray(values, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    std = float(vals.std())
    return med, max(1.4826 * mad, std, EPS)
