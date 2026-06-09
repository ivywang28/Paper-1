from __future__ import annotations

"""
Support-trained local 3D surface projector.

Purpose:
Learn a compact local surface token z_geo from normal support 3D patch
descriptors. The module is intentionally independent from image-level fusion
or final anomaly decisions.

Example:
from modules.local_surface_projector import LocalSurfaceProjector
model = LocalSurfaceProjector.fit(support_geo, support_valid, grid=16)
z_geo = model.transform(query_geo)
"""

from dataclasses import dataclass

import numpy as np


EPS = 1e-6


@dataclass(frozen=True)
class LocalSurfaceProjectorConfig:
    token_dim: int = 24
    seed: int = 0
    masked_reconstruction: bool = True
    augmentation_consistency: bool = True
    manifold_compactness: bool = True
    depth_only: bool = False
    xyz_normal_only: bool = False
    jitter_std: float = 0.015
    dropout_prob: float = 0.10
    ridge: float = 1e-3


@dataclass
class LocalSurfaceProjector:
    config: LocalSurfaceProjectorConfig
    grid: int
    input_dim: int
    selected_indices: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    basis: np.ndarray
    token_mean: np.ndarray
    token_std: np.ndarray
    position_proto: np.ndarray
    diagnostics: dict[str, float]

    @staticmethod
    def valid_from_geo_features(geo: np.ndarray, max_sparsity: float = 0.98) -> np.ndarray:
        arr = np.asarray(geo, dtype=np.float32)
        finite = np.isfinite(arr).all(axis=-1)
        if arr.shape[-1] > 8:
            sparse_ok = arr[..., 8] < max_sparsity
            return finite & sparse_ok
        return finite

    @classmethod
    def fit(
        cls,
        support_geo: np.ndarray,
        support_valid: np.ndarray | None,
        grid: int,
        config: LocalSurfaceProjectorConfig | None = None,
    ) -> "LocalSurfaceProjector":
        cfg = config or LocalSurfaceProjectorConfig()
        geo = np.asarray(support_geo, dtype=np.float32)
        if geo.ndim != 3:
            raise ValueError(f"support_geo must be [N, P, D], got {geo.shape}")
        if geo.shape[1] != grid * grid:
            raise ValueError(f"support_geo patch count {geo.shape[1]} does not match grid={grid}")
        valid = support_valid if support_valid is not None else cls.valid_from_geo_features(geo)
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != geo.shape[:2]:
            raise ValueError(f"support_valid must be [N, P], got {valid.shape}")

        selected = select_surface_channels(geo.shape[-1], cfg)
        x = geo[..., selected]
        flat = x[valid]
        if flat.shape[0] < 2:
            flat = x.reshape(-1, x.shape[-1])
        mean, std = robust_standardize_fit(flat)
        xz = (x - mean) / std
        expanded = expand_surface_features(xz)
        train = expanded[valid]
        if train.shape[0] < 2:
            train = expanded.reshape(-1, expanded.shape[-1])

        rng = np.random.default_rng(cfg.seed)
        train_parts = [train]
        if cfg.masked_reconstruction:
            mask = rng.random(train.shape) > 0.30
            train_parts.append(train * mask.astype(np.float32))
        if cfg.augmentation_consistency:
            jitter = rng.normal(0.0, cfg.jitter_std, size=train.shape).astype(np.float32)
            keep = (rng.random(train.shape) > cfg.dropout_prob).astype(np.float32)
            train_parts.append(train * keep + jitter)
        if cfg.manifold_compactness:
            compact = position_centered(expanded, valid)
            train_parts.append(compact[valid])

        fit_matrix = np.concatenate(train_parts, axis=0)
        basis = pca_basis(fit_matrix, min(cfg.token_dim, fit_matrix.shape[1]))
        raw_tokens = expanded @ basis
        token_flat = raw_tokens[valid]
        token_mean, token_std = robust_standardize_fit(token_flat if token_flat.size else raw_tokens.reshape(-1, raw_tokens.shape[-1]))
        tokens = (raw_tokens - token_mean) / token_std
        pos_proto = position_mean(tokens, valid, grid)

        diagnostics = training_diagnostics(expanded, tokens, basis, valid, cfg, rng)
        return cls(
            config=cfg,
            grid=grid,
            input_dim=int(geo.shape[-1]),
            selected_indices=selected,
            mean=mean.astype(np.float32),
            std=std.astype(np.float32),
            basis=basis.astype(np.float32),
            token_mean=token_mean.astype(np.float32),
            token_std=token_std.astype(np.float32),
            position_proto=pos_proto.astype(np.float32),
            diagnostics=diagnostics,
        )

    def transform(self, geo: np.ndarray) -> np.ndarray:
        arr = np.asarray(geo, dtype=np.float32)
        squeeze = False
        if arr.ndim == 2:
            arr = arr[None, ...]
            squeeze = True
        if arr.ndim != 3 or arr.shape[-1] != self.input_dim:
            raise ValueError(f"geo must be [N, P, {self.input_dim}] or [P, {self.input_dim}], got {geo.shape}")
        x = arr[..., self.selected_indices]
        xz = (x - self.mean) / self.std
        expanded = expand_surface_features(xz)
        tokens = (expanded @ self.basis - self.token_mean) / self.token_std
        tokens = np.nan_to_num(tokens.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return tokens[0] if squeeze else tokens


def select_surface_channels(dim: int, cfg: LocalSurfaceProjectorConfig) -> np.ndarray:
    if cfg.depth_only:
        preferred = [4, 5, 9, 10, 11]
    elif cfg.xyz_normal_only:
        preferred = [0, 1, 2, 3, 4, 5, 10, 11]
    else:
        preferred = list(range(dim))
    idx = [i for i in preferred if i < dim]
    if not idx:
        idx = list(range(dim))
    return np.asarray(idx, dtype=np.int64)


def robust_standardize_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(values, dtype=np.float32)
    med = np.nanmedian(vals, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(vals - med), axis=0, keepdims=True)
    std = np.nanstd(vals, axis=0, keepdims=True)
    scale = np.maximum(np.maximum(1.4826 * mad, std), EPS)
    return np.nan_to_num(med, nan=0.0).astype(np.float32), np.nan_to_num(scale, nan=1.0).astype(np.float32)


def expand_surface_features(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    base = [arr, np.abs(arr), arr * arr]
    if arr.shape[-1] >= 2:
        interactions = []
        limit = min(arr.shape[-1], 8)
        for i in range(limit):
            for j in range(i + 1, limit):
                interactions.append((arr[..., i] * arr[..., j])[..., None])
        if interactions:
            base.append(np.concatenate(interactions, axis=-1))
    return np.nan_to_num(np.concatenate(base, axis=-1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def pca_basis(values: np.ndarray, dim: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    try:
        _u, _s, vt = np.linalg.svd(x, full_matrices=False)
        basis = vt[:dim].T
    except np.linalg.LinAlgError:
        basis = np.eye(x.shape[1], dim, dtype=np.float32)
    if basis.shape[1] < dim:
        pad = np.eye(x.shape[1], dim - basis.shape[1], dtype=np.float32)
        basis = np.concatenate([basis, pad], axis=1)
    return basis[:, :dim].astype(np.float32)


def position_centered(features: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.asarray(features, dtype=np.float32).copy()
    for pos in range(features.shape[1]):
        mask = valid[:, pos]
        if np.any(mask):
            out[:, pos] -= features[mask, pos].mean(axis=0, keepdims=True)
    return out


def position_mean(tokens: np.ndarray, valid: np.ndarray, grid: int) -> np.ndarray:
    proto = np.zeros((grid * grid, tokens.shape[-1]), dtype=np.float32)
    for pos in range(grid * grid):
        mask = valid[:, pos]
        if np.any(mask):
            proto[pos] = tokens[mask, pos].mean(axis=0)
        else:
            proto[pos] = tokens[:, pos].mean(axis=0)
    return proto


def training_diagnostics(
    expanded: np.ndarray,
    tokens: np.ndarray,
    basis: np.ndarray,
    valid: np.ndarray,
    cfg: LocalSurfaceProjectorConfig,
    rng: np.random.Generator,
) -> dict[str, float]:
    flat = expanded[valid]
    z = tokens[valid]
    if flat.size == 0 or z.size == 0:
        return {
            "masked_reconstruction_mse": float("nan"),
            "augmentation_consistency_mse": float("nan"),
            "local_manifold_compactness": float("nan"),
        }
    recon = (flat @ basis) @ basis.T
    masked_mse = float(np.mean((flat - recon) ** 2))
    jitter = rng.normal(0.0, cfg.jitter_std, size=flat.shape).astype(np.float32)
    aug = (flat + jitter) @ basis
    cons = float(np.mean((z - aug) ** 2))
    compact_vals = []
    for pos in range(tokens.shape[1]):
        mask = valid[:, pos]
        if int(mask.sum()) > 1:
            compact_vals.append(float(np.mean(np.var(tokens[mask, pos], axis=0))))
    compact = float(np.mean(compact_vals)) if compact_vals else float("nan")
    return {
        "masked_reconstruction_mse": masked_mse,
        "augmentation_consistency_mse": cons,
        "local_manifold_compactness": compact,
    }

