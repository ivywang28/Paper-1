from __future__ import annotations

"""
Geometry-only peak decoder for FG-TREM H_geo.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from modules.fg_trem_token_bank import FGTREMTokenBank
from modules.geo_peak_redistribution import (
    PeakMode,
    geometry_peak_weights,
    peak_aware_redistribution,
    peak_aware_redistribution_detailed,
)
from modules.patch_to_pixel_projector import patch_projection_records, point_projection_records, upsample_patch_scores


@dataclass(frozen=True)
class GeoPeakDecoderConfig:
    mode: str = "region_preserving_peak"
    splat_radius: int = 1
    beta: float = 0.5
    min_valid_points: int = 3
    peak_variants: tuple[str, ...] = (
        "recon_only",
        "plane_normal_only",
        "depth_contrast_only",
        "combined",
        "safe_mixed",
        "region_preserving_peak",
    )


@dataclass
class GeoPeakDecodeResult:
    region: np.ndarray
    peak: np.ndarray
    peak_safe: np.ndarray
    region_upsampled: np.ndarray
    peak_variants: dict[str, np.ndarray] = field(default_factory=dict)
    peak_weights: dict[str, np.ndarray] = field(default_factory=dict)
    weight_stats: list[dict[str, Any]] = field(default_factory=list)
    patch_to_pixel_rows: list[dict[str, Any]] = field(default_factory=list)
    point_to_pixel_rows: list[dict[str, Any]] = field(default_factory=list)


class GeoPeakDecoder:
    def __init__(self, config: GeoPeakDecoderConfig | None = None) -> None:
        self.config = config or GeoPeakDecoderConfig()

    def decode(self, patch_score: np.ndarray, bank: FGTREMTokenBank) -> np.ndarray:
        detailed = self.decode_detailed(patch_score, bank)
        if self.config.mode in detailed.peak_variants:
            return detailed.peak_variants[self.config.mode]
        return detailed.peak_safe

    def decode_detailed(self, patch_score: np.ndarray, bank: FGTREMTokenBank) -> GeoPeakDecodeResult:
        scores = np.asarray(patch_score, dtype=np.float32)
        if scores.ndim == 2:
            scores = scores[None, ...]
        if scores.ndim != 3:
            raise ValueError(f"patch_score must be [H,W] or [N,H,W], got {scores.shape}")
        if scores.shape[0] != bank.local_points.shape[0]:
            if scores.shape[0] == 1 and bank.local_points.shape[0] > 1:
                scores = np.repeat(scores, bank.local_points.shape[0], axis=0)
            else:
                raise ValueError("patch_score sample count must match token bank sample count.")

        image_shapes = [infer_image_shape(bank, idx) for idx in range(scores.shape[0])]
        if len(set(image_shapes)) != 1:
            raise ValueError("GeoPeakDecoder currently expects one image shape per batch.")
        image_shape = image_shapes[0]
        region_upsampled = upsample_patch_scores(scores, image_shape, method="region_fill")

        variant_maps: dict[str, list[np.ndarray]] = {name: [] for name in self.config.peak_variants}
        variant_weights: dict[str, list[np.ndarray]] = {}
        weight_rows: list[dict[str, Any]] = []
        for idx in range(scores.shape[0]):
            patch_variants, patch_weights, rows = self._decode_one(
                scores[idx],
                bank.local_points[idx],
                bank.local_valid[idx],
                bank.token_pixel_coords[idx],
                region_upsampled[idx],
                image_shape=image_shape,
                channel_names=bank.channel_names,
                sample_index=idx,
            )
            weight_rows.extend(rows)
            for name, arr in patch_variants.items():
                variant_maps.setdefault(name, []).append(arr)
            for name, arr in patch_weights.items():
                variant_weights.setdefault(name, []).append(arr)

        stacked_variants = {name: np.asarray(rows, dtype=np.float32) for name, rows in variant_maps.items() if rows}
        stacked_weights = {name: np.asarray(rows, dtype=np.float32) for name, rows in variant_weights.items() if rows}
        safe = stacked_variants.get("region_preserving_peak")
        if safe is None:
            safe = stacked_variants.get("safe_mixed", region_upsampled)
        peak = stacked_variants.get(self.config.mode, safe)
        return GeoPeakDecodeResult(
            region=scores.astype(np.float32),
            peak=np.asarray(peak, dtype=np.float32),
            peak_safe=np.asarray(safe, dtype=np.float32),
            region_upsampled=np.asarray(region_upsampled, dtype=np.float32),
            peak_variants=stacked_variants,
            peak_weights=stacked_weights,
            weight_stats=weight_rows,
            patch_to_pixel_rows=patch_projection_records(scores, image_shape, method="region_fill"),
            point_to_pixel_rows=point_projection_records(bank.token_pixel_coords, bank.local_valid, image_shape),
        )

    def _decode_one(
        self,
        patch_score: np.ndarray,
        local_points: np.ndarray,
        local_valid: np.ndarray,
        pixel_coords: np.ndarray,
        region_upsampled: np.ndarray,
        image_shape: tuple[int, int],
        channel_names: tuple[str, ...],
        sample_index: int,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
        mode_map: dict[str, PeakMode] = {
            "recon_only": "reconstruction",
            "plane_normal_only": "plane_normal",
            "depth_contrast_only": "depth",
            "combined": "combined",
        }
        maps: dict[str, np.ndarray] = {}
        weights: dict[str, np.ndarray] = {}
        for name, mode in mode_map.items():
            result = peak_aware_redistribution_detailed(
                patch_score,
                local_points,
                local_valid,
                pixel_coords,
                image_shape=image_shape,
                channel_names=channel_names,
                mode=mode,
                splat_radius=self.config.splat_radius,
            )
            maps[name] = result.peak_map
            weights[name] = result.peak_weights

        combined_weight = weights.get("combined")
        if combined_weight is None:
            combined_weight = geometry_peak_weights(local_points, local_valid, channel_names=channel_names, mode="combined")
        uniform_weight = np.where(local_valid, 1.0, 0.0).astype(np.float32)
        safe_weight = np.where(local_valid, 0.5 * uniform_weight + 0.5 * combined_weight, 0.0).astype(np.float32)
        weights["safe_mixed"] = safe_weight
        maps["safe_mixed"] = 0.5 * region_upsampled + 0.5 * maps.get("combined", region_upsampled)

        centered_weight = center_weight_per_patch(combined_weight, local_valid, self.config.min_valid_points)
        weight_map = splat_weight_map(centered_weight, local_valid, pixel_coords, image_shape, self.config.splat_radius)
        multiplier = np.clip(1.0 + float(self.config.beta) * weight_map, 1.0 - abs(float(self.config.beta)), 1.0 + abs(float(self.config.beta)))
        maps["region_preserving_peak"] = np.nan_to_num(region_upsampled * multiplier, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        weights["region_preserving_peak"] = centered_weight

        stats = peak_weight_stats(combined_weight, local_valid, sample_index)
        return maps, weights, stats


def infer_image_shape(bank: FGTREMTokenBank, idx: int) -> tuple[int, int]:
    if bank.image_shape is not None:
        return int(bank.image_shape[0]), int(bank.image_shape[1])
    coords = bank.token_pixel_coords[idx]
    if coords.size == 0:
        gh, gw = bank.valid_patch.shape[1:3]
        return gh, gw
    max_x = int(np.nanmax(coords[..., 0])) if np.isfinite(coords[..., 0]).any() else bank.valid_patch.shape[2] - 1
    max_y = int(np.nanmax(coords[..., 1])) if np.isfinite(coords[..., 1]).any() else bank.valid_patch.shape[1] - 1
    return max(max_y + 1, bank.valid_patch.shape[1]), max(max_x + 1, bank.valid_patch.shape[2])


def center_weight_per_patch(weights: np.ndarray, valid: np.ndarray, min_valid_points: int) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    out = np.zeros(w.shape, dtype=np.float32)
    for gy in range(w.shape[0]):
        for gx in range(w.shape[1]):
            m = mask[gy, gx]
            if int(m.sum()) < int(min_valid_points):
                continue
            vals = w[gy, gx, m]
            centered = vals - float(vals.mean())
            scale = float(np.max(np.abs(centered)))
            if scale > 0:
                centered = centered / scale
            out[gy, gx, m] = np.clip(centered, -1.0, 1.0)
    return out.astype(np.float32)


def splat_weight_map(
    weights: np.ndarray,
    valid: np.ndarray,
    pixel_coords: np.ndarray,
    image_shape: tuple[int, int],
    splat_radius: int,
) -> np.ndarray:
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    acc = np.zeros((image_h, image_w), dtype=np.float32)
    count = np.zeros((image_h, image_w), dtype=np.float32)
    coords = np.asarray(pixel_coords, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    for gy in range(weights.shape[0]):
        for gx in range(weights.shape[1]):
            m = mask[gy, gx]
            if not np.any(m):
                continue
            xy = coords[gy, gx, m]
            vals = weights[gy, gx, m]
            for (x_f, y_f), val in zip(xy, vals):
                if not np.isfinite(x_f) or not np.isfinite(y_f):
                    continue
                x = int(np.clip(np.rint(x_f), 0, image_w - 1))
                y = int(np.clip(np.rint(y_f), 0, image_h - 1))
                r = max(0, int(splat_radius))
                y1, y2 = max(0, y - r), min(image_h, y + r + 1)
                x1, x2 = max(0, x - r), min(image_w, x + r + 1)
                acc[y1:y2, x1:x2] += float(val)
                count[y1:y2, x1:x2] += 1.0
    out = np.divide(acc, np.maximum(count, 1.0))
    out[count <= 0] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def peak_weight_stats(weights: np.ndarray, valid: np.ndarray, sample_index: int) -> list[dict[str, Any]]:
    w = np.asarray(weights, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    rows: list[dict[str, Any]] = []
    for gy in range(w.shape[0]):
        for gx in range(w.shape[1]):
            m = mask[gy, gx]
            vals = w[gy, gx, m]
            if vals.size:
                total = float(vals.sum())
                prob = vals / max(total, 1e-8)
                entropy = float(-np.sum(prob * np.log(np.maximum(prob, 1e-8))))
                rows.append(
                    {
                        "sample_index": sample_index,
                        "patch_i": gy,
                        "patch_j": gx,
                        "valid_points": int(vals.size),
                        "sum": total,
                        "max": float(vals.max()),
                        "mean": float(vals.mean()),
                        "std": float(vals.std()),
                        "entropy": entropy,
                        "collapsed": bool(float(vals.std()) < 1e-6),
                    }
                )
            else:
                rows.append(
                    {
                        "sample_index": sample_index,
                        "patch_i": gy,
                        "patch_j": gx,
                        "valid_points": 0,
                        "sum": 0.0,
                        "max": 0.0,
                        "mean": 0.0,
                        "std": 0.0,
                        "entropy": 0.0,
                        "collapsed": True,
                    }
                )
    return rows
