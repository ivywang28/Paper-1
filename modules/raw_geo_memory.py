from __future__ import annotations

"""
Position-aware H_geo memory for raw local surface tokens.

The memory is built from normal support z_geo tokens only. It can score query
tokens with robust kNN, prototype, or local Mahalanobis distances and calibrate
scores using support-derived robust statistics.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np


EPS = 1e-6
DistanceMode = Literal["knn", "prototype", "mahalanobis"]
MemoryMode = Literal["position", "global"]


@dataclass
class RawGeoMemory:
    grid: tuple[int, int]
    mode: MemoryMode
    distance: DistanceMode
    support_tokens: np.ndarray
    support_valid: np.ndarray
    self_residuals: np.ndarray
    global_center: float
    global_scale: float
    position_center: np.ndarray
    position_scale: np.ndarray
    support_valid_ratio_center: np.ndarray
    support_valid_ratio_floor: np.ndarray
    k_neighbors: int = 1
    neighbor_radius: int = 0
    covariance_ridge: float = 1e-3
    covariance_shrinkage: float = 0.10

    @classmethod
    def fit(
        cls,
        support_tokens: np.ndarray,
        support_valid: np.ndarray | None,
        grid: tuple[int, int] | int,
        mode: MemoryMode = "position",
        distance: DistanceMode = "knn",
        k_neighbors: int = 1,
        neighbor_radius: int = 0,
        support_valid_ratio: np.ndarray | None = None,
        valid_ratio_filter_quantile: float | None = 10.0,
        covariance_ridge: float = 1e-3,
        covariance_shrinkage: float = 0.10,
    ) -> "RawGeoMemory":
        tokens = np.asarray(support_tokens, dtype=np.float32)
        gh, gw = normalize_grid(grid)
        if tokens.ndim != 3 or tokens.shape[1] != gh * gw:
            raise ValueError(f"support_tokens must be [N, {gh * gw}, D], got {tokens.shape}")
        valid = support_valid if support_valid is not None else np.isfinite(tokens).all(axis=-1)
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != tokens.shape[:2]:
            raise ValueError(f"support_valid must be [N, P], got {valid.shape}")
        if support_valid_ratio is None:
            ratio_center = valid.mean(axis=0).astype(np.float32)
            ratio_floor = np.zeros((gh * gw,), dtype=np.float32)
        else:
            ratios = np.asarray(support_valid_ratio, dtype=np.float32)
            if ratios.shape != valid.shape:
                raise ValueError(f"support_valid_ratio must be [N, P], got {ratios.shape}")
            ratio_center = np.zeros((gh * gw,), dtype=np.float32)
            ratio_floor = np.zeros((gh * gw,), dtype=np.float32)
            for pos in range(gh * gw):
                mask = valid[:, pos]
                vals = ratios[:, pos][mask]
                ratio_center[pos] = float(np.median(vals)) if vals.size else 1.0
                ratio_floor[pos] = float(np.percentile(vals, valid_ratio_filter_quantile)) if vals.size and valid_ratio_filter_quantile is not None else 0.0
            valid = valid & (ratios >= ratio_floor[None, :])
        self_res = leave_one_out_residuals(
            tokens,
            valid,
            (gh, gw),
            mode,
            distance,
            k_neighbors,
            neighbor_radius,
            covariance_ridge,
            covariance_shrinkage,
        )
        center, scale = robust_location_scale(self_res[valid])
        pos_center = np.zeros((gh * gw,), dtype=np.float32)
        pos_scale = np.ones((gh * gw,), dtype=np.float32)
        for pos in range(gh * gw):
            mask = valid[:, pos]
            c, s = robust_location_scale(self_res[:, pos][mask])
            pos_center[pos] = c if np.isfinite(c) else center
            pos_scale[pos] = s if np.isfinite(s) and s > EPS else scale
        return cls(
            grid=(gh, gw),
            mode=mode,
            distance=distance,
            support_tokens=tokens,
            support_valid=valid,
            self_residuals=self_res.astype(np.float32),
            global_center=float(center),
            global_scale=float(scale),
            position_center=pos_center,
            position_scale=pos_scale,
            support_valid_ratio_center=np.maximum(ratio_center, EPS).astype(np.float32),
            support_valid_ratio_floor=ratio_floor.astype(np.float32),
            k_neighbors=int(k_neighbors),
            neighbor_radius=int(neighbor_radius),
            covariance_ridge=float(covariance_ridge),
            covariance_shrinkage=float(covariance_shrinkage),
        )

    def raw_distance(self, query_tokens: np.ndarray, query_valid: np.ndarray | None = None) -> np.ndarray:
        query = np.asarray(query_tokens, dtype=np.float32)
        if query.ndim != 2 or query.shape[0] != self.grid[0] * self.grid[1]:
            raise ValueError(f"query_tokens must be [P, D], got {query_tokens.shape}")
        valid = query_valid if query_valid is not None else np.isfinite(query).all(axis=-1)
        valid = np.asarray(valid, dtype=bool)
        out = np.zeros((query.shape[0],), dtype=np.float32)
        for pos in range(query.shape[0]):
            if not valid[pos]:
                continue
            refs = reference_tokens_for_position(
                self.support_tokens,
                self.support_valid,
                self.grid,
                pos,
                self.mode,
                self.neighbor_radius,
            )
            out[pos] = distance_to_refs(query[pos], refs, self.distance, self.k_neighbors, self.covariance_ridge, self.covariance_shrinkage)
        return out

    def distance_profile(self, query_tokens: np.ndarray, query_valid: np.ndarray | None = None, top_k: int = 3) -> dict[str, np.ndarray]:
        query = np.asarray(query_tokens, dtype=np.float32)
        if query.ndim != 2 or query.shape[0] != self.grid[0] * self.grid[1]:
            raise ValueError(f"query_tokens must be [P, D], got {query_tokens.shape}")
        valid = query_valid if query_valid is not None else np.isfinite(query).all(axis=-1)
        valid = np.asarray(valid, dtype=bool)
        nearest = np.zeros((query.shape[0],), dtype=np.float32)
        mean_topk = np.zeros((query.shape[0],), dtype=np.float32)
        ref_count = np.zeros((query.shape[0],), dtype=np.int32)
        kk = max(1, int(top_k))
        for pos in range(query.shape[0]):
            if not valid[pos]:
                continue
            refs = reference_tokens_for_position(
                self.support_tokens,
                self.support_valid,
                self.grid,
                pos,
                self.mode,
                self.neighbor_radius,
            )
            dists = distances_to_refs(query[pos], refs)
            if dists.size == 0:
                continue
            take = min(kk, dists.size)
            vals = np.partition(dists, take - 1)[:take]
            nearest[pos] = float(vals.min())
            mean_topk[pos] = float(vals.mean())
            ref_count[pos] = int(dists.size)
        return {"nearest": nearest, "mean_topk": mean_topk, "ref_count": ref_count}

    def support_density_scale(self) -> np.ndarray:
        return np.maximum(self.position_scale.astype(np.float32), EPS)

    def score(
        self,
        query_tokens: np.ndarray,
        query_valid: np.ndarray | None = None,
        calibration: str = "position_mad",
        query_valid_ratio: np.ndarray | None = None,
        valid_aware: bool = True,
    ) -> np.ndarray:
        raw = self.raw_distance(query_tokens, query_valid)
        if calibration == "none":
            out = raw
        elif calibration == "global_mad":
            out = np.maximum((raw - self.global_center) / max(self.global_scale, EPS), 0.0)
        else:
            out = np.maximum((raw - self.position_center) / np.maximum(self.position_scale, EPS), 0.0)
        if valid_aware and query_valid_ratio is not None:
            ratio = np.asarray(query_valid_ratio, dtype=np.float32).reshape(-1)
            coverage = np.clip(ratio / np.maximum(self.support_valid_ratio_center, EPS), 0.0, 1.0)
            out = out * np.sqrt(coverage)
        out[~np.isfinite(out)] = 0.0
        return out.astype(np.float32)


def normalize_grid(grid: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(grid, int):
        return int(grid), int(grid)
    return int(grid[0]), int(grid[1])


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    vals = np.asarray(values, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    std = float(vals.std(ddof=0))
    return med, max(1.4826 * mad, std, EPS)


def patch_neighbors(pos: int, grid: tuple[int, int], radius: int) -> list[int]:
    gh, gw = grid
    if radius <= 0:
        return [pos]
    y, x = divmod(pos, gw)
    out = []
    for yy in range(max(0, y - radius), min(gh, y + radius + 1)):
        for xx in range(max(0, x - radius), min(gw, x + radius + 1)):
            out.append(yy * gw + xx)
    return out


def reference_tokens_for_position(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    grid: tuple[int, int],
    pos: int,
    mode: MemoryMode,
    neighbor_radius: int,
    exclude_sample: int | None = None,
) -> np.ndarray:
    if mode == "global":
        refs = support_tokens[support_valid]
        if exclude_sample is not None and support_valid[exclude_sample, pos]:
            own = support_tokens[exclude_sample, pos]
            refs = refs[np.sqrt(np.maximum(np.sum((refs - own[None, :]) ** 2, axis=1), 0.0)) > EPS]
    else:
        blocks = []
        for p in patch_neighbors(pos, grid, neighbor_radius):
            mask = support_valid[:, p].copy()
            if exclude_sample is not None and p == pos:
                mask[exclude_sample] = False
            if np.any(mask):
                blocks.append(support_tokens[:, p][mask])
        refs = np.concatenate(blocks, axis=0) if blocks else support_tokens[support_valid]
    if refs.size == 0:
        refs = support_tokens[support_valid]
    return np.asarray(refs, dtype=np.float32)


def distance_to_refs(
    query: np.ndarray,
    refs: np.ndarray,
    distance: DistanceMode,
    k_neighbors: int,
    covariance_ridge: float,
    covariance_shrinkage: float = 0.10,
) -> float:
    if refs.size == 0:
        return 0.0
    if distance == "prototype":
        proto = refs.mean(axis=0)
        return float(np.linalg.norm(query - proto))
    if distance == "mahalanobis":
        return mahalanobis_distance(query, refs, covariance_ridge, covariance_shrinkage)
    return robust_knn_distance(query, refs, k_neighbors)


def robust_knn_distance(query: np.ndarray, refs: np.ndarray, k: int = 1) -> float:
    dist = distances_to_refs(query, refs)
    kk = max(1, min(int(k), dist.size))
    vals = np.partition(dist, kk - 1)[:kk]
    return float(vals.mean())


def distances_to_refs(query: np.ndarray, refs: np.ndarray) -> np.ndarray:
    if refs.size == 0:
        return np.zeros((0,), dtype=np.float32)
    diff = refs.astype(np.float32) - query.astype(np.float32)[None, :]
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0)).astype(np.float32)


def mahalanobis_distance(query: np.ndarray, refs: np.ndarray, ridge: float, shrinkage: float = 0.10) -> float:
    if refs.shape[0] < 2:
        return float(np.linalg.norm(query - refs.mean(axis=0)))
    center = refs.mean(axis=0)
    cov = np.cov(refs, rowvar=False).astype(np.float32)
    if cov.ndim == 0:
        cov = np.asarray([[float(cov)]], dtype=np.float32)
    diag_mean = float(np.mean(np.diag(cov))) if cov.ndim == 2 else float(cov.reshape(-1)[0])
    shrink = np.eye(cov.shape[0], dtype=np.float32) * max(diag_mean, EPS)
    alpha = float(np.clip(shrinkage, 0.0, 1.0))
    cov = (1.0 - alpha) * cov + alpha * shrink
    cov = cov + np.eye(cov.shape[0], dtype=np.float32) * float(ridge)
    diff = query - center
    try:
        inv = np.linalg.pinv(cov)
        val = float(np.sqrt(max(diff @ inv @ diff, 0.0)))
    except np.linalg.LinAlgError:
        val = float(np.linalg.norm(diff))
    return val


def leave_one_out_residuals(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    grid: tuple[int, int],
    mode: MemoryMode,
    distance: DistanceMode,
    k_neighbors: int,
    neighbor_radius: int,
    covariance_ridge: float,
    covariance_shrinkage: float = 0.10,
) -> np.ndarray:
    tokens = np.asarray(support_tokens, dtype=np.float32)
    valid = np.asarray(support_valid, dtype=bool)
    out = np.zeros(tokens.shape[:2], dtype=np.float32)
    for sample_idx in range(tokens.shape[0]):
        for pos in range(tokens.shape[1]):
            if not valid[sample_idx, pos]:
                continue
            refs = reference_tokens_for_position(tokens, valid, grid, pos, mode, neighbor_radius, exclude_sample=sample_idx)
            out[sample_idx, pos] = distance_to_refs(
                tokens[sample_idx, pos],
                refs,
                distance,
                k_neighbors,
                covariance_ridge,
                covariance_shrinkage,
            )
    return out
