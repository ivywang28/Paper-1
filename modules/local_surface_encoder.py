from __future__ import annotations

"""
Local surface encoder used by Workflow 4.6 P-LSRE.

This module is a label-free H_geo component. It learns compact local surface
tokens from normal support raw point patches and never consumes RGB evidence or
test anomaly masks.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from modules.raw_surface_encoder import RawSurfaceEncoder, RawSurfaceEncoderConfig, reshape_local_points


Architecture = Literal["pointnet", "edgeconv", "dgcnn", "tiny_point_transformer", "transformer", "point_transformer"]
EPS = 1e-6


@dataclass(frozen=True)
class LocalSurfaceEncoderConfig:
    architecture: Architecture = "pointnet"
    token_dim: int = 24
    point_feature_dim: int = 24
    seed: int = 0
    point_knn: int = 8
    masked_reconstruction: bool = True
    augmentation_consistency: bool = True
    local_compactness: bool = True
    use_normal_input: bool = False
    use_normal_aux_target: bool = True
    normal_dropout_prob: float = 0.30
    normal_loss_weight: float = 0.10
    jitter_std: float = 0.015
    point_dropout: float = 0.10
    channel_mask_prob: float = 0.20
    normal_noise_std: float = 0.03


@dataclass(frozen=True)
class LocalSurfaceEncoding:
    z_geo: np.ndarray
    point_features: np.ndarray | None = None
    reconstructed_points: np.ndarray | None = None
    diagnostics: dict[str, float] | None = None


@dataclass
class LocalSurfaceEncoder:
    config: LocalSurfaceEncoderConfig
    raw_encoder: RawSurfaceEncoder
    point_mean: np.ndarray
    point_std: np.ndarray
    point_basis: np.ndarray

    @classmethod
    def fit(
        cls,
        local_points: np.ndarray,
        local_valid: np.ndarray,
        config: LocalSurfaceEncoderConfig | None = None,
    ) -> "LocalSurfaceEncoder":
        cfg = config or LocalSurfaceEncoderConfig()
        raw_cfg = RawSurfaceEncoderConfig(
            architecture=raw_architecture(cfg.architecture),
            token_dim=cfg.token_dim,
            seed=cfg.seed,
            point_knn=cfg.point_knn,
            masked_reconstruction=cfg.masked_reconstruction,
            augmentation_consistency=cfg.augmentation_consistency,
            local_compactness=cfg.local_compactness,
            use_normal_channel=cfg.use_normal_input,
            use_normal_aux_target=cfg.use_normal_aux_target,
            jitter_std=cfg.jitter_std,
            point_dropout=cfg.point_dropout,
            channel_mask_prob=cfg.channel_mask_prob,
            normal_dropout_prob=cfg.normal_dropout_prob,
            normal_noise_std=cfg.normal_noise_std,
            normal_loss_weight=cfg.normal_loss_weight,
        )
        raw = RawSurfaceEncoder.fit(local_points, local_valid, raw_cfg)
        points, valid, _grid_shape, _squeeze = reshape_local_points(local_points, local_valid)
        flat = points[valid]
        if flat.size == 0:
            flat = points.reshape(-1, points.shape[-1])
        mean, std = point_robust_fit(flat)
        z = (points - mean) / std
        valid_z = z[valid]
        if valid_z.shape[0] < 2:
            valid_z = z.reshape(-1, z.shape[-1])
        basis = point_basis(valid_z, min(int(cfg.point_feature_dim), valid_z.shape[-1]))
        return cls(cfg, raw, mean.astype(np.float32), std.astype(np.float32), basis.astype(np.float32))

    @property
    def diagnostics(self) -> dict[str, float]:
        return dict(self.raw_encoder.diagnostics)

    def transform(
        self,
        local_points: np.ndarray,
        local_valid: np.ndarray,
        return_point_features: bool = False,
        reconstruct: bool = False,
    ) -> LocalSurfaceEncoding:
        points, valid, grid_shape, squeeze = reshape_local_points(local_points, local_valid)
        tokens = self.raw_encoder.transform(local_points, local_valid)
        if squeeze:
            tokens = tokens[None, ...]
        if len(grid_shape) == 2:
            n = points.shape[0]
            gh, gw = grid_shape
            z_geo = np.asarray(tokens, dtype=np.float32).reshape(n, gh, gw, -1)
        else:
            z_geo = np.asarray(tokens, dtype=np.float32)
        if squeeze:
            z_geo = z_geo[0]

        point_features = None
        if return_point_features:
            features = self._point_features(points, valid)
            if len(grid_shape) == 2:
                n, _p, k, d = features.shape
                gh, gw = grid_shape
                features = features.reshape(n, gh, gw, k, d)
            point_features = features[0] if squeeze else features

        reconstructed = None
        if reconstruct:
            reconstructed = self._reconstruct_points(points, valid)
            if len(grid_shape) == 2:
                n, _p, k, d = reconstructed.shape
                gh, gw = grid_shape
                reconstructed = reconstructed.reshape(n, gh, gw, k, d)
            reconstructed = reconstructed[0] if squeeze else reconstructed

        return LocalSurfaceEncoding(
            z_geo=np.nan_to_num(z_geo.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0),
            point_features=point_features,
            reconstructed_points=reconstructed,
            diagnostics=self.diagnostics,
        )

    def _point_features(self, points: np.ndarray, valid: np.ndarray) -> np.ndarray:
        z = (np.asarray(points, dtype=np.float32) - self.point_mean) / self.point_std
        features = z @ self.point_basis
        features = np.where(valid[..., None], features, 0.0)
        return np.nan_to_num(features.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def _reconstruct_points(self, points: np.ndarray, valid: np.ndarray) -> np.ndarray:
        z = (np.asarray(points, dtype=np.float32) - self.point_mean) / self.point_std
        recon = (z @ self.point_basis) @ self.point_basis.T
        recon = recon * self.point_std + self.point_mean
        recon = np.where(valid[..., None], recon, 0.0)
        return np.nan_to_num(recon.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def raw_architecture(arch: str) -> str:
    if arch == "tiny_point_transformer":
        return "transformer"
    if arch == "dgcnn":
        return "edgeconv"
    if arch == "point_transformer":
        return "transformer"
    return arch


def point_robust_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(values, dtype=np.float32)
    med = np.nanmedian(vals, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(vals - med), axis=0, keepdims=True)
    std = np.nanstd(vals, axis=0, keepdims=True)
    scale = np.maximum(np.maximum(1.4826 * mad, std), EPS)
    return np.nan_to_num(med, nan=0.0), np.nan_to_num(scale, nan=1.0)


def point_basis(values: np.ndarray, dim: int) -> np.ndarray:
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
