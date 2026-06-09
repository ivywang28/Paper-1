from __future__ import annotations

"""
Normal-support raw local surface encoders for Workflow 4.1.

The encoders are lightweight NumPy implementations that expose PointNet,
EdgeConv/DGCNN-style, and tiny local-attention variants. They learn only from
normal support local point packets and output z_geo tokens.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np


EPS = 1e-6
Architecture = Literal["pointnet", "edgeconv", "dgcnn", "transformer", "point_transformer"]


@dataclass(frozen=True)
class RawSurfaceEncoderConfig:
    architecture: Architecture = "pointnet"
    token_dim: int = 24
    seed: int = 0
    point_knn: int = 8
    masked_reconstruction: bool = True
    augmentation_consistency: bool = True
    local_compactness: bool = True
    use_normal_channel: bool = False
    use_normal_aux_target: bool = True
    jitter_std: float = 0.015
    point_dropout: float = 0.10
    channel_mask_prob: float = 0.20
    normal_dropout_prob: float = 0.30
    normal_noise_std: float = 0.03
    normal_loss_weight: float = 0.10


@dataclass
class RawSurfaceEncoder:
    config: RawSurfaceEncoderConfig
    input_dim: int
    feature_mean: np.ndarray
    feature_std: np.ndarray
    basis: np.ndarray
    token_mean: np.ndarray
    token_std: np.ndarray
    diagnostics: dict[str, float]

    @classmethod
    def fit(
        cls,
        local_points: np.ndarray,
        local_valid: np.ndarray,
        config: RawSurfaceEncoderConfig | None = None,
    ) -> "RawSurfaceEncoder":
        cfg = config or RawSurfaceEncoderConfig()
        points, valid, _grid_shape, _squeeze = reshape_local_points(local_points, local_valid)
        rng = np.random.default_rng(cfg.seed)
        features = build_patch_features(points, valid, cfg)
        patch_valid = valid.any(axis=-1)
        flat = features[patch_valid]
        if flat.shape[0] < 2:
            flat = features.reshape(-1, features.shape[-1])
        mean, std = robust_standardize_fit(flat)
        z_features = (features - mean) / std
        train_parts = [z_features[patch_valid]]

        if cfg.masked_reconstruction:
            masked_points, masked_valid = mask_local_points(points, valid, cfg, rng)
            masked_features = (build_patch_features(masked_points, masked_valid, cfg) - mean) / std
            train_parts.append(masked_features[patch_valid])
        if cfg.augmentation_consistency:
            aug_points, aug_valid = augment_local_points(points, valid, cfg, rng)
            aug_features = (build_patch_features(aug_points, aug_valid, cfg) - mean) / std
            train_parts.append(aug_features[patch_valid])
        if cfg.local_compactness:
            train_parts.append(position_centered(z_features, patch_valid)[patch_valid])

        train = np.concatenate([part for part in train_parts if part.size], axis=0)
        if train.shape[0] < 2:
            train = z_features.reshape(-1, z_features.shape[-1])
        basis = pca_basis(train, min(int(cfg.token_dim), train.shape[-1]))
        raw_tokens = z_features @ basis
        token_flat = raw_tokens[patch_valid]
        if token_flat.shape[0] < 2:
            token_flat = raw_tokens.reshape(-1, raw_tokens.shape[-1])
        token_mean, token_std = robust_standardize_fit(token_flat)
        tokens = (raw_tokens - token_mean) / token_std
        diagnostics = training_diagnostics(points, valid, z_features, tokens, basis, mean, std, cfg, rng)
        return cls(
            config=cfg,
            input_dim=int(points.shape[-1]),
            feature_mean=mean.astype(np.float32),
            feature_std=std.astype(np.float32),
            basis=basis.astype(np.float32),
            token_mean=token_mean.astype(np.float32),
            token_std=token_std.astype(np.float32),
            diagnostics=diagnostics,
        )

    def transform(self, local_points: np.ndarray, local_valid: np.ndarray) -> np.ndarray:
        points, valid, _grid_shape, squeeze = reshape_local_points(local_points, local_valid)
        if points.shape[-1] != self.input_dim:
            raise ValueError(f"local_points channel dim must be {self.input_dim}, got {points.shape[-1]}")
        features = build_patch_features(points, valid, self.config)
        z_features = (features - self.feature_mean) / self.feature_std
        tokens = (z_features @ self.basis - self.token_mean) / self.token_std
        tokens = np.nan_to_num(tokens.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return tokens[0] if squeeze else tokens

    def reconstruct_feature_vector(self, local_points: np.ndarray, local_valid: np.ndarray) -> np.ndarray:
        points, valid, _grid_shape, squeeze = reshape_local_points(local_points, local_valid)
        features = build_patch_features(points, valid, self.config)
        z_features = (features - self.feature_mean) / self.feature_std
        recon = (z_features @ self.basis) @ self.basis.T
        recon = recon * self.feature_std + self.feature_mean
        recon = np.nan_to_num(recon.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return recon[0] if squeeze else recon


def reshape_local_points(local_points: np.ndarray, local_valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], bool]:
    points = np.asarray(local_points, dtype=np.float32)
    valid = np.asarray(local_valid, dtype=bool)
    squeeze = False
    if points.ndim == 3:
        points = points[None, ...]
        valid = valid[None, ...]
        squeeze = True
    if points.ndim == 5:
        n, gh, gw, k, c = points.shape
        return points.reshape(n, gh * gw, k, c), valid.reshape(n, gh * gw, k), (gh, gw), squeeze
    if points.ndim == 4:
        return points, valid, (points.shape[1],), squeeze
    raise ValueError(f"local_points must be [N, Gh, Gw, K, C] or [N, P, K, C], got {points.shape}")


def selected_channel_indices(dim: int, cfg: RawSurfaceEncoderConfig) -> np.ndarray:
    idx = list(range(dim))
    normal_idx = normal_channel_indices(dim)
    if not cfg.use_normal_channel and normal_idx:
        idx = [i for i in idx if i not in normal_idx]
    return np.asarray(idx, dtype=np.int64)


def normal_channel_indices(dim: int) -> list[int]:
    if dim >= 11:
        return [7, 8, 9]
    if dim >= 9:
        return [5, 6, 7]
    return []


def build_patch_features(points: np.ndarray, valid: np.ndarray, cfg: RawSurfaceEncoderConfig) -> np.ndarray:
    arch = "edgeconv" if cfg.architecture == "dgcnn" else cfg.architecture
    arch = "transformer" if arch == "point_transformer" else arch
    if arch == "pointnet":
        return pointnet_features(points, valid, cfg)
    if arch == "edgeconv":
        return edgeconv_features(points, valid, cfg)
    if arch == "transformer":
        return transformer_features(points, valid, cfg)
    raise ValueError(f"Unsupported architecture: {cfg.architecture}")


def masked_points(points: np.ndarray, valid: np.ndarray, cfg: RawSurfaceEncoderConfig) -> np.ndarray:
    idx = selected_channel_indices(points.shape[-1], cfg)
    return np.where(valid[..., None], points[..., idx], 0.0).astype(np.float32)


def pointnet_features(points: np.ndarray, valid: np.ndarray, cfg: RawSurfaceEncoderConfig) -> np.ndarray:
    x = masked_points(points, valid, cfg)
    m = valid[..., None].astype(np.float32)
    count = np.maximum(m.sum(axis=2), 1.0)
    mean = (x * m).sum(axis=2) / count
    second = ((x * x) * m).sum(axis=2) / count
    std = np.sqrt(np.maximum(second - mean * mean, 0.0))
    maxv = np.where(valid[..., None], x, -np.inf).max(axis=2)
    maxv[~np.isfinite(maxv)] = 0.0
    valid_ratio = valid.mean(axis=2, keepdims=True).astype(np.float32)
    out = np.concatenate([mean, std, maxv, np.abs(mean), valid_ratio], axis=-1)
    return np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def edgeconv_features(points: np.ndarray, valid: np.ndarray, cfg: RawSurfaceEncoderConfig) -> np.ndarray:
    base = pointnet_features(points, valid, cfg)
    x = masked_points(points, valid, cfg)
    xyz = np.where(valid[..., None], points[..., :3], 0.0)
    n, patches, k_points, _dim = x.shape
    edge_stats = np.zeros((n, patches, 5), dtype=np.float32)
    for i in range(n):
        for p in range(patches):
            mask = valid[i, p]
            if int(mask.sum()) < 2:
                continue
            coords = xyz[i, p, mask]
            feats = x[i, p, mask]
            dist = pairwise_distance(coords, coords)
            np.fill_diagonal(dist, np.inf)
            kk = max(1, min(int(cfg.point_knn), coords.shape[0] - 1))
            neigh = np.argsort(dist, axis=1)[:, :kk]
            edges = feats[neigh] - feats[:, None, :]
            norms = np.sqrt(np.maximum(np.sum(edges[..., : min(3, edges.shape[-1])] ** 2, axis=-1), 0.0))
            edge_stats[i, p] = np.asarray(
                [
                    float(np.mean(np.abs(edges))),
                    float(np.max(np.abs(edges))),
                    float(np.mean(norms)),
                    float(np.std(norms)),
                    float(coords.shape[0] / max(k_points, 1)),
                ],
                dtype=np.float32,
            )
    return np.concatenate([base, edge_stats], axis=-1).astype(np.float32)


def transformer_features(points: np.ndarray, valid: np.ndarray, cfg: RawSurfaceEncoderConfig) -> np.ndarray:
    base = pointnet_features(points, valid, cfg)
    x = masked_points(points, valid, cfg)
    xyz = np.where(valid[..., None], points[..., :3], 0.0)
    n, patches, _k, dim = x.shape
    attn_stats = np.zeros((n, patches, dim * 2 + 2), dtype=np.float32)
    for i in range(n):
        for p in range(patches):
            mask = valid[i, p]
            if not np.any(mask):
                continue
            coords = xyz[i, p, mask]
            feats = x[i, p, mask]
            dist = pairwise_distance(coords, coords)
            weights = softmax(-dist / max(float(np.median(dist[np.isfinite(dist)])) + EPS, EPS), axis=1)
            attended = weights @ feats
            delta = attended - feats
            attn_stats[i, p, :dim] = attended.mean(axis=0)
            attn_stats[i, p, dim : 2 * dim] = np.mean(np.abs(delta), axis=0)
            attn_stats[i, p, -2] = float(np.mean(np.max(weights, axis=1)))
            attn_stats[i, p, -1] = float(mask.mean())
    return np.concatenate([base, attn_stats], axis=-1).astype(np.float32)


def mask_local_points(
    points: np.ndarray,
    valid: np.ndarray,
    cfg: RawSurfaceEncoderConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    out = points.copy()
    keep_points = rng.random(valid.shape) > cfg.point_dropout
    out_valid = valid & keep_points
    keep_channels = rng.random(points.shape) > cfg.channel_mask_prob
    out = out * keep_channels.astype(np.float32)
    for idx in normal_channel_indices(points.shape[-1]):
        keep_normal = rng.random(points.shape[:-1]) > cfg.normal_dropout_prob
        out[..., idx] = np.where(keep_normal, out[..., idx], 0.0)
    return out, out_valid


def augment_local_points(
    points: np.ndarray,
    valid: np.ndarray,
    cfg: RawSurfaceEncoderConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    out = points.copy()
    out[..., :3] += rng.normal(0.0, cfg.jitter_std, size=out[..., :3].shape).astype(np.float32)
    if out.shape[-1] > 3:
        out[..., 3] += rng.normal(0.0, cfg.jitter_std, size=out[..., 3].shape).astype(np.float32)
    for idx in normal_channel_indices(out.shape[-1]):
        keep_normal = rng.random(out.shape[:-1]) > cfg.normal_dropout_prob
        noise = rng.normal(0.0, cfg.normal_noise_std, size=out.shape[:-1]).astype(np.float32)
        out[..., idx] = np.where(keep_normal, out[..., idx] + noise, 0.0)
    scale = rng.normal(1.0, 0.02, size=out[..., :3].shape[:-1] + (1,)).astype(np.float32)
    out[..., :3] *= scale
    out_valid = valid & (rng.random(valid.shape) > cfg.point_dropout)
    return out, out_valid


def robust_standardize_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(values, dtype=np.float32)
    med = np.nanmedian(vals, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(vals - med), axis=0, keepdims=True)
    std = np.nanstd(vals, axis=0, keepdims=True)
    scale = np.maximum(np.maximum(1.4826 * mad, std), EPS)
    return np.nan_to_num(med, nan=0.0).astype(np.float32), np.nan_to_num(scale, nan=1.0).astype(np.float32)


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
    out = features.copy()
    for pos in range(features.shape[1]):
        mask = valid[:, pos]
        if np.any(mask):
            out[:, pos] -= features[mask, pos].mean(axis=0, keepdims=True)
    return out


def training_diagnostics(
    points: np.ndarray,
    valid: np.ndarray,
    z_features: np.ndarray,
    tokens: np.ndarray,
    basis: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    cfg: RawSurfaceEncoderConfig,
    rng: np.random.Generator,
) -> dict[str, float]:
    patch_valid = valid.any(axis=-1)
    flat = z_features[patch_valid]
    if flat.size == 0:
        return {
            "masked_reconstruction_mse": float("nan"),
            "augmentation_consistency_mse": float("nan"),
            "local_surface_compactness": float("nan"),
        }
    recon = (flat @ basis) @ basis.T
    masked_mse = float(np.mean((flat - recon) ** 2))
    aug_points, aug_valid = augment_local_points(points, valid, cfg, rng)
    aug_features = (build_patch_features(aug_points, aug_valid, cfg) - mean) / std
    aug_tokens = aug_features @ basis
    raw_tokens = z_features @ basis
    cons = float(np.mean((raw_tokens[patch_valid] - aug_tokens[patch_valid]) ** 2))
    compact_vals = []
    for pos in range(tokens.shape[1]):
        mask = patch_valid[:, pos]
        if int(mask.sum()) > 1:
            compact_vals.append(float(np.mean(np.var(tokens[mask, pos], axis=0))))
    compact = float(np.mean(compact_vals)) if compact_vals else float("nan")
    normal_aux = normal_auxiliary_mse(points, valid, cfg)
    return {
        "masked_reconstruction_mse": masked_mse,
        "augmentation_consistency_mse": cons,
        "local_surface_compactness": compact,
        "normal_auxiliary_mse": normal_aux,
        "weighted_normal_auxiliary_mse": normal_aux * float(cfg.normal_loss_weight) if np.isfinite(normal_aux) else float("nan"),
    }


def normal_auxiliary_mse(points: np.ndarray, valid: np.ndarray, cfg: RawSurfaceEncoderConfig) -> float:
    if not cfg.use_normal_aux_target:
        return float("nan")
    idx = normal_channel_indices(points.shape[-1])
    if not idx:
        return float("nan")
    mask = valid.astype(bool)
    normals = points[..., idx]
    vals = normals[mask]
    if vals.size == 0:
        return float("nan")
    mean = vals.mean(axis=0, keepdims=True)
    return float(np.mean((vals - mean) ** 2))


def pairwise_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0)).astype(np.float32)


def softmax(x: np.ndarray, axis: int) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(np.clip(z, -40.0, 40.0))
    return exp / np.maximum(exp.sum(axis=axis, keepdims=True), EPS)
