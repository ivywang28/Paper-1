from __future__ import annotations

"""
Unified aligned token bank for FG-TREM.

The bank stores RGB, geometry, and relation tokens on the same patch grid. It
does not store or compute any final fused anomaly score.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from modules.local_surface_encoder import LocalSurfaceEncoder, LocalSurfaceEncoderConfig
from modules.raw_local_point_extractor import RawLocalPointBatch, RawLocalPointExtractor, RawLocalPointExtractorConfig


EPS = 1e-6


@dataclass(frozen=True)
class FGTREMTokenBankConfig:
    patch_grid: tuple[int, int] | int = (16, 16)
    num_points: int = 64
    token_dim: int = 24
    sampling: str = "grid"
    geo_architecture: str = "pointnet"
    include_normals: bool = False
    include_plane_residual: bool = True
    include_global_height_features: bool = True
    include_raw_relative_xyz: bool = True
    use_normal_input: bool = False
    use_normal_aux_target: bool = True
    seed: int = 0


@dataclass
class FGTREMTokenBank:
    z_rgb: np.ndarray
    z_geo: np.ndarray
    z_cross: np.ndarray
    valid_patch: np.ndarray
    patch_position: np.ndarray
    local_points: np.ndarray
    local_valid: np.ndarray
    token_pixel_coords: np.ndarray
    local_scale: np.ndarray
    valid_ratio: np.ndarray
    channel_names: tuple[str, ...]
    image_shape: tuple[int, int] | None = None
    split: str = ""
    category_ids: np.ndarray | None = None
    rgb_source: str = "patch_rgb_stats"
    geo_encoder: LocalSurfaceEncoder | None = None
    raw_batch: RawLocalPointBatch | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "z_rgb": self.z_rgb,
            "z_geo": self.z_geo,
            "z_cross": self.z_cross,
            "valid_patch": self.valid_patch,
            "patch_position": self.patch_position,
            "local_points": self.local_points,
            "local_valid": self.local_valid,
            "token_pixel_coords": self.token_pixel_coords,
            "local_scale": self.local_scale,
            "valid_ratio": self.valid_ratio,
            "channel_names": self.channel_names,
            "image_shape": self.image_shape,
            "split": self.split,
            "rgb_source": self.rgb_source,
        }


class FGTREMTokenBankBuilder:
    def __init__(self, config: FGTREMTokenBankConfig) -> None:
        self.config = config

    def build(
        self,
        rgb: np.ndarray | None,
        xyz: np.ndarray,
        depth: np.ndarray | None = None,
        normal: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        split: str = "",
        category_ids: np.ndarray | None = None,
        rgb_tokens: np.ndarray | None = None,
        geo_encoder: LocalSurfaceEncoder | None = None,
    ) -> FGTREMTokenBank:
        grid = normalize_grid(self.config.patch_grid)
        extractor = RawLocalPointExtractor(
            RawLocalPointExtractorConfig(
                patch_grid=grid,
                num_points=self.config.num_points,
                sampling=self.config.sampling,  # type: ignore[arg-type]
                include_normals=self.config.include_normals,
                include_plane_residual=self.config.include_plane_residual,
                include_global_height_features=self.config.include_global_height_features,
                include_raw_relative_xyz=self.config.include_raw_relative_xyz,
                seed=self.config.seed,
            )
        )
        batch = extractor.extract(xyz, depth, normal, valid_mask, category_ids=category_ids)
        encoder = geo_encoder
        if encoder is None:
            encoder = LocalSurfaceEncoder.fit(
                batch.local_points,
                batch.local_valid,
                LocalSurfaceEncoderConfig(
                    architecture=self.config.geo_architecture,  # type: ignore[arg-type]
                    token_dim=self.config.token_dim,
                    point_feature_dim=self.config.token_dim,
                    seed=self.config.seed,
                    use_normal_input=self.config.use_normal_input,
                    use_normal_aux_target=self.config.use_normal_aux_target,
                ),
            )
        z_geo = encoder.transform(batch.local_points, batch.local_valid).z_geo
        z_rgb, rgb_source = build_rgb_tokens(rgb, rgb_tokens, grid, self.config.token_dim)
        if z_rgb.shape[:3] != z_geo.shape[:3]:
            raise ValueError(f"z_rgb and z_geo must share [N,H,W], got {z_rgb.shape[:3]} and {z_geo.shape[:3]}")
        valid_patch = batch.local_valid.any(axis=-1)
        patch_position = patch_position_encoding(z_geo.shape[0], grid)
        z_cross = initial_relation_tokens(z_rgb, z_geo, patch_position, self.config.token_dim)
        return FGTREMTokenBank(
            z_rgb=z_rgb.astype(np.float32),
            z_geo=z_geo.astype(np.float32),
            z_cross=z_cross.astype(np.float32),
            valid_patch=valid_patch.astype(bool),
            patch_position=patch_position.astype(np.float32),
            local_points=batch.local_points,
            local_valid=batch.local_valid,
            token_pixel_coords=batch.token_pixel_coords,
            local_scale=batch.local_scale,
            valid_ratio=batch.valid_ratio,
            channel_names=batch.channel_names,
            image_shape=xyz.shape[1:3],
            split=split,
            category_ids=category_ids,
            rgb_source=rgb_source,
            geo_encoder=encoder,
            raw_batch=batch,
        )


def build_rgb_tokens(
    rgb: np.ndarray | None,
    rgb_tokens: np.ndarray | None,
    grid: tuple[int, int],
    token_dim: int,
) -> tuple[np.ndarray, str]:
    if rgb_tokens is not None:
        arr = np.asarray(rgb_tokens, dtype=np.float32)
        if arr.ndim == 3:
            gh, gw = grid
            if arr.shape[1] != gh * gw:
                raise ValueError(f"rgb_tokens patch count must be {gh * gw}, got {arr.shape[1]}")
            arr = arr.reshape(arr.shape[0], gh, gw, arr.shape[-1])
        return np.nan_to_num(arr, nan=0.0).astype(np.float32), "cached_rgb_tokens"
    if rgb is None:
        raise ValueError("rgb image or rgb_tokens are required for z_rgb.")
    arr = np.asarray(rgb)
    if arr.ndim != 4 or arr.shape[-1] < 3:
        raise ValueError(f"rgb must be [N,H,W,3], got {arr.shape}")
    return ensure_dim(patch_rgb_stats(arr[..., :3], grid), token_dim), "patch_rgb_stats"


def patch_rgb_stats(rgb: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    img = np.asarray(rgb, dtype=np.float32) / 255.0
    n, h, w, _c = img.shape
    gh, gw = grid
    out = np.zeros((n, gh, gw, 12), dtype=np.float32)
    for gy in range(gh):
        for gx in range(gw):
            y0, y1 = int(round(gy * h / gh)), int(round((gy + 1) * h / gh))
            x0, x1 = int(round(gx * w / gw)), int(round((gx + 1) * w / gw))
            block = img[:, y0:y1, x0:x1, :]
            flat = block.reshape(n, -1, 3)
            mean = flat.mean(axis=1)
            std = flat.std(axis=1)
            mn = flat.min(axis=1)
            mx = flat.max(axis=1)
            out[:, gy, gx] = np.concatenate([mean, std, mn, mx], axis=1)
    return out


def ensure_dim(tokens: np.ndarray, token_dim: int) -> np.ndarray:
    arr = np.asarray(tokens, dtype=np.float32)
    dim = int(token_dim)
    if arr.shape[-1] == dim:
        return np.nan_to_num(arr, nan=0.0).astype(np.float32)
    if arr.shape[-1] > dim:
        return np.nan_to_num(arr[..., :dim], nan=0.0).astype(np.float32)
    pad = np.zeros(arr.shape[:-1] + (dim - arr.shape[-1],), dtype=np.float32)
    return np.concatenate([arr, pad], axis=-1).astype(np.float32)


def initial_relation_tokens(z_rgb: np.ndarray, z_geo: np.ndarray, patch_position: np.ndarray, token_dim: int) -> np.ndarray:
    rgb = ensure_dim(z_rgb, token_dim)
    geo = ensure_dim(z_geo, token_dim)
    pos = ensure_dim(patch_position, token_dim)
    raw = np.concatenate([rgb, geo, np.abs(rgb - geo), rgb * geo, pos], axis=-1)
    return ensure_dim(raw, token_dim)


def patch_position_encoding(n: int, grid: tuple[int, int]) -> np.ndarray:
    gh, gw = grid
    out = np.zeros((n, gh, gw, 6), dtype=np.float32)
    for gy in range(gh):
        y = gy / max(gh - 1, 1)
        for gx in range(gw):
            x = gx / max(gw - 1, 1)
            out[:, gy, gx] = np.asarray([x, y, np.sin(np.pi * x), np.cos(np.pi * x), np.sin(np.pi * y), np.cos(np.pi * y)], dtype=np.float32)
    return out


def normalize_grid(grid: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(grid, int):
        return int(grid), int(grid)
    return int(grid[0]), int(grid[1])
