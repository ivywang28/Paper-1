from __future__ import annotations

"""
Small residual adapters for surface-state-aware RGB-3D anomaly evidence.

Purpose:
Keep the newer DINOv3 / surface-geometry / residual-deviation routing logic
separate from the original residual disentanglement script so the baseline path
stays available.

Example:
python experiments/run_residual_disentanglement.py --rgb_feature dinov3 \
  --geo_adapter surface --use_rgb_texture_adapter \
  --use_residual_deviation_adapter --use_surface_reliability_routing
"""

import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from region_residual_probe import (
    block_view,
    extract_rgb_features,
    extract_xyz_features,
    patch_max,
    read_xyz_tiff,
)


ADAPTER_CACHE_VERSION = "v1_residual_adapter_features"


def _finite_mad(values: np.ndarray) -> float:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return 0.0
    med = np.median(vals)
    return float(np.median(np.abs(vals - med)))


def _robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    vals = values[np.isfinite(values)].astype(np.float32)
    if vals.size == 0:
        return 0.0, 1.0
    med = float(np.median(vals))
    mad = _finite_mad(vals)
    scale = max(1.4826 * mad, float(vals.std(ddof=0)), 1e-6)
    return med, scale


def _valid_xyz_mask(xyz: np.ndarray) -> np.ndarray:
    finite = np.isfinite(xyz).all(axis=-1)
    nonzero = np.abs(xyz).sum(axis=-1) > 1e-12
    return finite & nonzero


def _safe_depth(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    z = xyz[..., 2].astype(np.float32, copy=False)
    fill = float(np.nanmedian(z[valid])) if valid.any() else 0.0
    return np.where(valid, z, fill).astype(np.float32, copy=False)


def extract_rgb_texture_adapter_features(rgb: np.ndarray, grid: int) -> np.ndarray:
    rgb_f = rgb.astype(np.float32) / 255.0
    gray = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    gy, gx = np.gradient(gray)
    grad = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    lap_y, _ = np.gradient(gy)
    _, lap_x = np.gradient(gx)
    lap = np.abs(lap_x + lap_y).astype(np.float32)

    blocks = block_view(gray[..., None], grid)[..., 0]
    grad_blocks = block_view(grad[..., None], grid)[..., 0]
    lap_blocks = block_view(lap[..., None], grid)[..., 0]
    contrast = blocks.max(axis=(2, 3)) - blocks.min(axis=(2, 3))
    feat = np.stack(
        [
            blocks.std(axis=(2, 3)),
            contrast,
            grad_blocks.mean(axis=(2, 3)),
            grad_blocks.std(axis=(2, 3)),
            lap_blocks.mean(axis=(2, 3)),
        ],
        axis=-1,
    )
    return np.nan_to_num(feat.reshape(grid * grid, -1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def extract_surface_geometry_adapter_features(xyz: np.ndarray, grid: int) -> np.ndarray:
    xyz = xyz.astype(np.float32, copy=False)
    valid = _valid_xyz_mask(xyz)
    z_filled = _safe_depth(xyz, valid)
    global_z = float(np.nanmedian(xyz[..., 2][valid])) if valid.any() else 0.0

    gy, gx = np.gradient(z_filled)
    normal = np.stack([-gx, -gy, np.ones_like(z_filled)], axis=-1).astype(np.float32)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    gyy, _ = np.gradient(gy)
    _, gxx = np.gradient(gx)
    curvature = np.where(valid, np.abs(gxx + gyy), np.nan).astype(np.float32)

    xyz_blocks = block_view(xyz, grid)
    z_blocks = block_view(z_filled[..., None], grid)[..., 0]
    valid_blocks = block_view(valid.astype(np.float32)[..., None], grid)[..., 0]
    normal_blocks = block_view(normal, grid)
    curv_blocks = block_view(curvature[..., None], grid)[..., 0]

    features: list[list[float]] = []
    for y in range(grid):
        for x in range(grid):
            v = valid_blocks[y, x] > 0.5
            points = xyz_blocks[y, x][v]
            z_patch = z_blocks[y, x][v]
            normals = normal_blocks[y, x][v]
            curv = curv_blocks[y, x][v]
            valid_ratio = float(v.mean())
            point_sparsity = 1.0 - valid_ratio

            if z_patch.size:
                z_std = float(np.std(z_patch))
                z_range = float(np.max(z_patch) - np.min(z_patch))
                height_contrast = abs(float(np.mean(z_patch)) - global_z)
            else:
                z_std = 0.0
                z_range = 0.0
                height_contrast = 0.0

            if normals.size:
                mean_normal = normals.mean(axis=0)
                mean_normal /= max(float(np.linalg.norm(mean_normal)), 1e-6)
                normal_variation = float(np.linalg.norm(normals - mean_normal[None, :], axis=1).mean())
            else:
                mean_normal = np.zeros(3, dtype=np.float32)
                normal_variation = 0.0

            plane_residual = 0.0
            max_plane_residual = 0.0
            if points.shape[0] >= 3:
                centered = points - points.mean(axis=0, keepdims=True)
                try:
                    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
                    plane_normal = vt[-1]
                    plane_dist = np.abs(centered @ plane_normal)
                    plane_residual = float(plane_dist.mean())
                    max_plane_residual = float(plane_dist.max())
                except np.linalg.LinAlgError:
                    plane_residual = 0.0
                    max_plane_residual = 0.0

            curv_mean = float(np.nanmean(curv)) if curv.size else 0.0
            curv_std = float(np.nanstd(curv)) if curv.size else 0.0
            features.append(
                [
                    float(mean_normal[0]),
                    float(mean_normal[1]),
                    float(mean_normal[2]),
                    normal_variation,
                    z_std,
                    z_range,
                    curv_mean,
                    curv_std,
                    point_sparsity,
                    height_contrast,
                    plane_residual,
                    max_plane_residual,
                ]
            )
    return np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def select_dino_patch_tokens(sequence: Any, expected_patch_tokens: int) -> Any:
    token_count = int(sequence.shape[1])
    if token_count < expected_patch_tokens:
        raise ValueError(f"Expected at least {expected_patch_tokens} DINO patch tokens, got {token_count}")
    if token_count == expected_patch_tokens:
        return sequence
    return sequence[:, -expected_patch_tokens:, :]


def resolve_dino_hidden_state_layers(layers: list[int], hidden_state_count: int) -> list[int]:
    resolved = [int(layer) for layer in layers]
    if not resolved:
        raise ValueError("At least one DINOv2 hidden-state layer is required.")
    invalid = [layer for layer in resolved if layer <= 0 or layer >= hidden_state_count]
    if invalid:
        raise ValueError(
            f"Invalid DINOv2 hidden-state layer(s) {invalid}; model returned indices 0..{hidden_state_count - 1} "
            "where index 0 is the embedding output."
        )
    return resolved


def dinov2_multilayer_cache_model_name(model_name: str, layers: list[int], layer_fusion: str) -> str:
    layer_text = "-".join(str(int(layer)) for layer in layers)
    return f"{model_name}|layers={layer_text}|fusion={layer_fusion}"


class DINOv2MultiLayerRGBExtractor:
    def __init__(self, model_name: str, image_size: int, device: str, layers: list[int], layer_fusion: str = "concat"):
        import torch
        from transformers import AutoModel

        if layer_fusion not in {"concat", "mean"}:
            raise ValueError(f"Unknown DINOv2 layer fusion={layer_fusion}")
        self.torch = torch
        self.model_name = model_name
        self.image_size = image_size
        self.layers = [int(layer) for layer in layers]
        self.layer_fusion = layer_fusion
        self.device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True).to(self.device)
        self.model.eval()
        patch_size = int(getattr(self.model.config, "patch_size", 14))
        if image_size % patch_size != 0:
            raise ValueError(f"dinov2 image_size={image_size} must be divisible by patch_size={patch_size}")
        self.expected_patch_tokens = (image_size // patch_size) ** 2
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, rgb: np.ndarray, grid: int) -> np.ndarray:
        return self.extract_batch([rgb], grid)[0]

    def extract_batch(self, rgbs: list[np.ndarray], grid: int) -> list[np.ndarray]:
        import torch.nn.functional as F

        batch = []
        for rgb in rgbs:
            image = Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BICUBIC
            )
            arr = np.asarray(image).astype(np.float32) / 255.0
            arr = (arr - self.mean) / self.std
            batch.append(np.transpose(arr, (2, 0, 1)))

        pixel_values = self.torch.from_numpy(np.stack(batch, axis=0)).to(self.device)
        with self.torch.inference_mode():
            out = self.model(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
            hidden_states = out.hidden_states
            layers = resolve_dino_hidden_state_layers(self.layers, len(hidden_states))
            layer_maps = []
            side = int(round(math.sqrt(self.expected_patch_tokens)))
            for layer in layers:
                tokens = select_dino_patch_tokens(hidden_states[layer], self.expected_patch_tokens)
                tokens = tokens.reshape(len(rgbs), side, side, -1).permute(0, 3, 1, 2)
                if side != grid:
                    if side % grid == 0:
                        factor = side // grid
                        tokens = F.avg_pool2d(tokens, kernel_size=factor, stride=factor)
                    else:
                        tokens = F.interpolate(tokens, size=(grid, grid), mode="bilinear", align_corners=False)
                layer_maps.append(tokens)

            if self.layer_fusion == "mean":
                tokens = self.torch.stack(layer_maps, dim=0).mean(dim=0)
            else:
                tokens = self.torch.cat(layer_maps, dim=1)

        tokens = tokens.permute(0, 2, 3, 1).reshape(len(rgbs), grid * grid, -1)
        arr = tokens.detach().cpu().numpy().astype(np.float32)
        return [arr[i] for i in range(arr.shape[0])]


class DINOv3RGBExtractor:
    def __init__(self, model_name: str, image_size: int, device: str):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.model_name = model_name
        self.image_size = image_size
        self.device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True).to(self.device)
        self.model.eval()
        patch_size = int(getattr(self.model.config, "patch_size", 16))
        if image_size % patch_size != 0:
            raise ValueError(f"dinov3 image_size={image_size} must be divisible by patch_size={patch_size}")
        self.expected_patch_tokens = (image_size // patch_size) ** 2
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, rgb: np.ndarray, grid: int) -> np.ndarray:
        return self.extract_batch([rgb], grid)[0]

    def extract_batch(self, rgbs: list[np.ndarray], grid: int) -> list[np.ndarray]:
        import torch.nn.functional as F

        batch = []
        for rgb in rgbs:
            image = Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BICUBIC
            )
            arr = np.asarray(image).astype(np.float32) / 255.0
            arr = (arr - self.mean) / self.std
            batch.append(np.transpose(arr, (2, 0, 1)))
        pixel_values = self.torch.from_numpy(np.stack(batch, axis=0)).to(self.device)
        with self.torch.inference_mode():
            out = self.model(pixel_values=pixel_values)
            tokens = select_dino_patch_tokens(out.last_hidden_state, self.expected_patch_tokens)
        side = int(round(math.sqrt(self.expected_patch_tokens)))
        tokens = tokens.reshape(len(rgbs), side, side, -1).permute(0, 3, 1, 2)
        if side != grid:
            if side % grid == 0:
                factor = side // grid
                tokens = F.avg_pool2d(tokens, kernel_size=factor, stride=factor)
            else:
                tokens = F.interpolate(tokens, size=(grid, grid), mode="bilinear", align_corners=False)
        tokens = tokens.permute(0, 2, 3, 1).reshape(len(rgbs), grid * grid, -1)
        arr = tokens.detach().cpu().numpy().astype(np.float32)
        return [arr[i] for i in range(arr.shape[0])]


def adapter_cache_path(
    cache_dir: Path,
    sample: Any,
    grid: int,
    rgb_feature: str,
    model_name: str,
    image_size: int,
) -> Path:
    raw = (
        f"{ADAPTER_CACHE_VERSION}|{sample.rgb_path}|{sample.xyz_path}|{sample.gt_path}|"
        f"{grid}|{rgb_feature}|{model_name}|{image_size}"
    )
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{sample.key}_{digest}.npz"


def load_or_extract_adapter_payload(
    sample: Any,
    grid: int,
    cache_dir: Path,
    rgb_feature: str,
    rgb_extractor: Any,
    model_name: str,
    image_size: int,
    payload_cache: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = adapter_cache_path(cache_dir, sample, grid, rgb_feature, model_name, image_size)
    cache_key = str(out)
    if payload_cache is not None and cache_key in payload_cache:
        return payload_cache[cache_key]
    if out.exists():
        with np.load(out) as data:
            payload = {k: data[k] for k in data.files}
        if payload_cache is not None:
            payload_cache[cache_key] = payload
        return payload

    rgb = np.array(Image.open(sample.rgb_path).convert("RGB"))
    xyz = read_xyz_tiff(sample.xyz_path)
    if sample.gt_path.exists():
        gt = np.array(Image.open(sample.gt_path).convert("L"))
    else:
        gt = np.zeros(rgb.shape[:2], dtype=np.uint8)

    if rgb_feature == "handcrafted":
        rgb_feat = extract_rgb_features(rgb, grid)
    elif rgb_feature in {"dinov2", "dinov2_multilayer", "dinov3"}:
        if rgb_extractor is None:
            raise ValueError(f"RGB extractor is required when rgb_feature='{rgb_feature}'")
        rgb_feat = rgb_extractor(rgb, grid)
    else:
        raise ValueError(f"Unknown rgb_feature={rgb_feature}")

    payload = {
        "rgb_feat": rgb_feat.astype(np.float32),
        "geo_feat": extract_xyz_features(xyz, grid),
        "patch_gt": patch_max(gt, grid),
        "image_label": np.array([sample.image_label], dtype=np.uint8),
    }
    np.savez_compressed(out, **payload)
    if payload_cache is not None:
        payload_cache[cache_key] = payload
    return payload


@dataclass
class ResidualDeviationAdapter:
    support_values: np.ndarray
    support_bins: np.ndarray
    global_center: float
    global_scale: float
    neighbor_radius: int
    min_bin_patches: int

    @classmethod
    def fit(
        cls,
        support_values: np.ndarray,
        support_bins: np.ndarray,
        neighbor_radius: int,
        min_bin_patches: int,
    ) -> "ResidualDeviationAdapter":
        center, scale = _robust_location_scale(support_values)
        return cls(
            support_values=support_values.astype(np.float32, copy=False),
            support_bins=support_bins.astype(np.int64, copy=False),
            global_center=center,
            global_scale=scale,
            neighbor_radius=int(neighbor_radius),
            min_bin_patches=int(min_bin_patches),
        )

    def transform(self, query_values: np.ndarray, query_bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        query_values = query_values.astype(np.float32, copy=False)
        adjusted = np.maximum((query_values - self.global_center) / self.global_scale, 0.0).astype(np.float32)
        reliability = np.full(query_values.shape, self._reliability(self.global_scale, self.support_values.size), dtype=np.float32)
        if self.support_bins.size == 0 or query_bins.size == 0:
            return adjusted, reliability

        for code in np.unique(query_bins, axis=0):
            q_mask = np.all(query_bins == code[None, :], axis=1)
            if (code < 0).any():
                continue
            near = np.all(
                (self.support_bins >= 0) & (np.abs(self.support_bins - code[None, :]) <= self.neighbor_radius),
                axis=1,
            )
            if int(near.sum()) < self.min_bin_patches:
                continue
            center, scale = _robust_location_scale(self.support_values[near])
            adjusted[q_mask] = np.maximum((query_values[q_mask] - center) / scale, 0.0)
            reliability[q_mask] = self._reliability(scale, int(near.sum()))
        adjusted *= reliability
        return adjusted.astype(np.float32), reliability.astype(np.float32)

    def _reliability(self, scale: float, count: int) -> float:
        count_factor = min(1.0, math.sqrt(max(count, 1) / max(self.min_bin_patches, 1)))
        scale_factor = self.global_scale / max(scale, self.global_scale, 1e-6)
        return float(np.clip(count_factor * scale_factor, 0.05, 1.0))
