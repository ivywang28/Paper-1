from __future__ import annotations

"""
Token-level local surface encoder for fine-grained H_geo.

The encoder learns from normal support local point packets only. It preserves
pre-pooling token features so residuals can be splatted back to pixel space.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np


EPS = 1e-6
TokenArchitecture = Literal["pointnet_token", "edgeconv_token"]


@dataclass(frozen=True)
class GeoTokenSurfaceEncoderConfig:
    architecture: TokenArchitecture = "pointnet_token"
    token_dim: int = 12
    patch_dim: int = 16
    seed: int = 0
    edge_k: int = 4


@dataclass
class GeoTokenEncodedBatch:
    token_features: np.ndarray
    patch_features: np.ndarray
    token_valid: np.ndarray


@dataclass
class GeoTokenSurfaceEncoder:
    config: GeoTokenSurfaceEncoderConfig
    input_dim: int
    token_mean: np.ndarray
    token_std: np.ndarray
    token_basis: np.ndarray
    patch_mean: np.ndarray
    patch_std: np.ndarray
    patch_basis: np.ndarray

    @classmethod
    def fit(
        cls,
        local_points: np.ndarray,
        local_valid: np.ndarray,
        config: GeoTokenSurfaceEncoderConfig | None = None,
    ) -> "GeoTokenSurfaceEncoder":
        cfg = config or GeoTokenSurfaceEncoderConfig()
        points, valid, _grid_shape = reshape_points(local_points, local_valid)
        raw_token = build_token_inputs(points, valid, cfg)
        token_flat = raw_token[valid]
        if token_flat.shape[0] < 2:
            token_flat = raw_token.reshape(-1, raw_token.shape[-1])
        token_mean, token_std = robust_standardize_fit(token_flat)
        z_token = (raw_token - token_mean) / token_std
        token_basis = pca_basis(z_token[valid] if np.any(valid) else z_token.reshape(-1, z_token.shape[-1]), min(cfg.token_dim, z_token.shape[-1]))
        token_features = z_token @ token_basis
        patch_raw = build_patch_features(token_features, valid)
        patch_flat = patch_raw[valid.any(axis=-1)]
        if patch_flat.shape[0] < 2:
            patch_flat = patch_raw.reshape(-1, patch_raw.shape[-1])
        patch_mean, patch_std = robust_standardize_fit(patch_flat)
        z_patch = (patch_raw - patch_mean) / patch_std
        patch_basis = pca_basis(z_patch[valid.any(axis=-1)] if np.any(valid.any(axis=-1)) else z_patch.reshape(-1, z_patch.shape[-1]), min(cfg.patch_dim, z_patch.shape[-1]))
        return cls(
            config=cfg,
            input_dim=int(points.shape[-1]),
            token_mean=token_mean.astype(np.float32),
            token_std=token_std.astype(np.float32),
            token_basis=token_basis.astype(np.float32),
            patch_mean=patch_mean.astype(np.float32),
            patch_std=patch_std.astype(np.float32),
            patch_basis=patch_basis.astype(np.float32),
        )

    def transform(self, local_points: np.ndarray, local_valid: np.ndarray) -> GeoTokenEncodedBatch:
        points, valid, grid_shape = reshape_points(local_points, local_valid)
        if points.shape[-1] != self.input_dim:
            raise ValueError(f"local_points channel dim must be {self.input_dim}, got {points.shape[-1]}")
        raw_token = build_token_inputs(points, valid, self.config)
        z_token = (raw_token - self.token_mean) / self.token_std
        token_features = np.nan_to_num((z_token @ self.token_basis).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        patch_raw = build_patch_features(token_features, valid)
        z_patch = (patch_raw - self.patch_mean) / self.patch_std
        patch_features = np.nan_to_num((z_patch @ self.patch_basis).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        n, gh, gw, k = grid_shape
        return GeoTokenEncodedBatch(
            token_features=token_features.reshape(n, gh, gw, k, -1),
            patch_features=patch_features.reshape(n, gh, gw, -1),
            token_valid=valid.reshape(n, gh, gw, k),
        )


def reshape_points(local_points: np.ndarray, local_valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    points = np.asarray(local_points, dtype=np.float32)
    valid = np.asarray(local_valid, dtype=bool)
    if points.ndim != 5 or valid.ndim != 4:
        raise ValueError(f"local_points/local_valid must be [N,Gh,Gw,K,C]/[N,Gh,Gw,K], got {points.shape}/{valid.shape}")
    n, gh, gw, k, c = points.shape
    return points.reshape(n, gh * gw, k, c), valid.reshape(n, gh * gw, k), (n, gh, gw, k)


def build_token_inputs(points: np.ndarray, valid: np.ndarray, cfg: GeoTokenSurfaceEncoderConfig) -> np.ndarray:
    x = np.nan_to_num(points.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if cfg.architecture == "pointnet_token":
        return x
    edge = edgeconv_token_stats(x, valid, cfg.edge_k)
    return np.concatenate([x, edge], axis=-1).astype(np.float32)


def edgeconv_token_stats(points: np.ndarray, valid: np.ndarray, k_neighbors: int) -> np.ndarray:
    n, p, k, c = points.shape
    out = np.zeros((n, p, k, c + 2), dtype=np.float32)
    for ni in range(n):
        for pi in range(p):
            idx = np.flatnonzero(valid[ni, pi])
            if idx.size == 0:
                continue
            coords = points[ni, pi, idx, : min(3, c)]
            for local_pos, token_idx in enumerate(idx):
                diff = coords - coords[local_pos][None, :]
                dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0))
                order = np.argsort(dist)
                take = order[1 : min(order.size, max(2, int(k_neighbors) + 1))]
                if take.size == 0:
                    continue
                neigh = points[ni, pi, idx[take]]
                delta = neigh - points[ni, pi, token_idx][None, :]
                out[ni, pi, token_idx, :c] = delta.mean(axis=0)
                out[ni, pi, token_idx, c] = float(dist[take].mean())
                out[ni, pi, token_idx, c + 1] = float(idx.size / max(k, 1))
    return out


def build_patch_features(token_features: np.ndarray, valid: np.ndarray) -> np.ndarray:
    mask = valid[..., None].astype(np.float32)
    count = np.maximum(mask.sum(axis=2), 1.0)
    mean = (token_features * mask).sum(axis=2) / count
    centered = (token_features - mean[:, :, None, :]) * mask
    std = np.sqrt(np.maximum((centered * centered).sum(axis=2) / count, 0.0))
    maxv = np.where(valid[..., None], token_features, -np.inf).max(axis=2)
    maxv[~np.isfinite(maxv)] = 0.0
    valid_ratio = valid.mean(axis=2, keepdims=True).astype(np.float32)
    return np.concatenate([mean, std, maxv, valid_ratio], axis=-1).astype(np.float32)


def robust_standardize_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(values, dtype=np.float32)
    mean = np.nanmedian(vals, axis=0)
    mad = np.nanmedian(np.abs(vals - mean[None, :]), axis=0)
    std = np.nanstd(vals, axis=0)
    scale = np.maximum(np.maximum(1.4826 * mad, std), EPS)
    return mean.astype(np.float32), scale.astype(np.float32)


def pca_basis(values: np.ndarray, dim: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2:
        x = x.reshape(-1, x.shape[-1])
    x = x - np.nanmean(x, axis=0, keepdims=True)
    try:
        _u, _s, vt = np.linalg.svd(np.nan_to_num(x, nan=0.0), full_matrices=False)
        basis = vt[:dim].T
    except np.linalg.LinAlgError:
        basis = np.eye(x.shape[-1], min(dim, x.shape[-1]), dtype=np.float32)
    if basis.shape[1] < dim:
        pad = np.zeros((basis.shape[0], dim - basis.shape[1]), dtype=np.float32)
        basis = np.concatenate([basis, pad], axis=1)
    return basis.astype(np.float32)
