from __future__ import annotations

"""
Dense overlapping local surface patch extraction for Workflow 4.3.

This module stays label-passive: it consumes raw XYZ/depth/normal/valid maps and
records overlapping receptive fields, but never uses GT masks to build inputs.
"""

from dataclasses import dataclass

import numpy as np

from modules.patch_to_pixel_mapper import PatchMappingRecord
from modules.raw_local_point_extractor import (
    EPS,
    channel_names_for,
    encode_local_points,
    ensure_map,
    ensure_valid,
    global_height_stats,
    local_coordinate_scale,
    orient_normals,
    patch_center,
)


@dataclass(frozen=True)
class DenseLocalPatchExtractorConfig:
    patch_size: int = 16
    stride: int = 8
    num_points: int = 32
    include_normals: bool = True
    include_global_height_features: bool = True
    include_plane_residual: bool = False
    normalize_local_coords: bool = True
    local_scale_percentile: float = 75.0
    seed: int = 0


@dataclass(frozen=True)
class DenseLocalPatchBatch:
    local_points: np.ndarray
    local_valid: np.ndarray
    patch_center_xyz: np.ndarray
    patch_center_pixel: np.ndarray
    patch_receptive_field_box: np.ndarray
    valid_ratio: np.ndarray
    local_scale: np.ndarray
    channel_names: tuple[str, ...]


class DenseLocalPatchExtractor:
    def __init__(self, config: DenseLocalPatchExtractorConfig) -> None:
        self.config = config

    def extract(
        self,
        xyz: np.ndarray,
        depth: np.ndarray | None = None,
        normal: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> DenseLocalPatchBatch:
        xyz_arr = ensure_map(xyz, 3, "xyz")
        n, height, width, _ = xyz_arr.shape
        depth_arr = ensure_map(depth, 1, "depth") if depth is not None else xyz_arr[..., 2:3].copy()
        if depth_arr.shape[:3] != xyz_arr.shape[:3]:
            raise ValueError("depth must share [N, H, W] with xyz.")
        valid = ensure_valid(valid_mask, xyz_arr)
        normal_arr = resolve_normals(xyz_arr, valid, normal)
        y_starts = dense_starts(height, self.config.patch_size, self.config.stride)
        x_starts = dense_starts(width, self.config.patch_size, self.config.stride)
        grid_h, grid_w = len(y_starts), len(x_starts)
        k_points = int(self.config.num_points)
        channel_names = channel_names_for(
            self.config.include_normals,
            self.config.include_plane_residual,
            self.config.include_global_height_features,
        )
        local_points = np.zeros((n, grid_h, grid_w, k_points, len(channel_names)), dtype=np.float32)
        local_valid = np.zeros((n, grid_h, grid_w, k_points), dtype=bool)
        patch_center_xyz = np.zeros((n, grid_h, grid_w, 3), dtype=np.float32)
        patch_center_pixel = np.zeros((n, grid_h, grid_w, 2), dtype=np.float32)
        boxes = np.zeros((n, grid_h, grid_w, 4), dtype=np.int32)
        valid_ratio = np.zeros((n, grid_h, grid_w), dtype=np.float32)
        local_scale = np.ones((n, grid_h, grid_w), dtype=np.float32)

        for sample_idx in range(n):
            sample_valid = valid[sample_idx]
            global_yx = np.argwhere(sample_valid)
            global_xyz = xyz_arr[sample_idx, sample_valid]
            global_z_center, global_z_scale = global_height_stats(global_xyz)
            for gy, y0 in enumerate(y_starts):
                for gx, x0 in enumerate(x_starts):
                    y1 = min(height, y0 + int(self.config.patch_size))
                    x1 = min(width, x0 + int(self.config.patch_size))
                    boxes[sample_idx, gy, gx] = np.asarray([x0, y0, x1, y1], dtype=np.int32)
                    patch_center_pixel[sample_idx, gy, gx] = np.asarray([(x0 + x1 - 1) * 0.5, (y0 + y1 - 1) * 0.5], dtype=np.float32)
                    center = patch_center(xyz_arr[sample_idx], sample_valid, y0, y1, x0, x1, global_xyz)
                    patch_center_xyz[sample_idx, gy, gx] = center
                    selected_yx = sample_valid_points(sample_valid, y0, y1, x0, x1)
                    valid_count = min(selected_yx.shape[0], k_points)
                    valid_ratio[sample_idx, gy, gx] = valid_count / max(k_points, 1)
                    if valid_count == 0:
                        continue
                    chosen = selected_yx[:valid_count]
                    raw_xyz = xyz_arr[sample_idx, chosen[:, 0], chosen[:, 1]]
                    raw_depth = depth_arr[sample_idx, chosen[:, 0], chosen[:, 1], 0]
                    raw_normal = normal_arr[sample_idx, chosen[:, 0], chosen[:, 1]]
                    scale = local_coordinate_scale(raw_xyz, center, self.config)
                    local_scale[sample_idx, gy, gx] = scale
                    rows = encode_local_points(
                        raw_xyz,
                        raw_depth,
                        raw_normal,
                        center,
                        scale,
                        self.config.include_normals,
                        self.config.include_plane_residual,
                        self.config.include_global_height_features,
                        global_z_center,
                        global_z_scale,
                    )
                    local_points[sample_idx, gy, gx, :valid_count] = rows
                    local_valid[sample_idx, gy, gx, :valid_count] = True
        return DenseLocalPatchBatch(
            local_points=local_points,
            local_valid=local_valid,
            patch_center_xyz=patch_center_xyz,
            patch_center_pixel=patch_center_pixel,
            patch_receptive_field_box=boxes,
            valid_ratio=valid_ratio,
            local_scale=local_scale,
            channel_names=channel_names,
        )


def dense_starts(length: int, patch_size: int, stride: int) -> list[int]:
    size = max(1, int(patch_size))
    step = max(1, int(stride))
    if int(length) <= size:
        return [0]
    starts = list(range(0, int(length) - size + 1, step))
    last = int(length) - size
    if starts[-1] != last:
        starts.append(last)
    return starts


def sample_valid_points(valid: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    local = np.asarray(valid[y0:y1, x0:x1], dtype=bool)
    yx = np.argwhere(local)
    if yx.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    yx[:, 0] += int(y0)
    yx[:, 1] += int(x0)
    center = np.asarray([(y0 + y1 - 1) * 0.5, (x0 + x1 - 1) * 0.5], dtype=np.float32)
    order = np.argsort(np.sum((yx.astype(np.float32) - center[None, :]) ** 2, axis=1), kind="mergesort")
    return yx[order]


def resolve_normals(xyz: np.ndarray, valid: np.ndarray, normal: np.ndarray | None) -> np.ndarray:
    if normal is None:
        out = np.zeros_like(xyz, dtype=np.float32)
        out[..., 2] = 1.0
        out[~valid] = 0.0
        return out
    normal_arr = ensure_map(normal, 3, "normal")
    if normal_arr.shape[:3] != xyz.shape[:3]:
        raise ValueError("normal must share [N, H, W] with xyz.")
    return orient_normals(np.nan_to_num(normal_arr.astype(np.float32), nan=0.0), valid)


def normalized_patch_centers(patch_center_pixel: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    centers = np.asarray(patch_center_pixel, dtype=np.float32)
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    x = centers[..., 0] / max(image_w - 1, 1)
    y = centers[..., 1] / max(image_h - 1, 1)
    return np.stack([x, y], axis=-1).astype(np.float32)


def dense_mapping_from_boxes(
    boxes: np.ndarray,
    gt_mask: np.ndarray | None,
    valid_mask: np.ndarray | None,
) -> list[PatchMappingRecord]:
    box_arr = np.asarray(boxes, dtype=np.int32)
    if box_arr.ndim != 3 or box_arr.shape[-1] != 4:
        raise ValueError(f"boxes must be [Hd,Wd,4], got {box_arr.shape}")
    image_shape = infer_image_shape(box_arr, gt_mask, valid_mask)
    image_h, image_w = image_shape
    gt = np.zeros(image_shape, dtype=bool) if gt_mask is None else np.asarray(gt_mask, dtype=bool)
    valid = np.ones(image_shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    rows: list[PatchMappingRecord] = []
    grid_h, grid_w = box_arr.shape[:2]
    for gy in range(grid_h):
        for gx in range(grid_w):
            x1, y1, x2, y2 = [int(v) for v in box_arr[gy, gx]]
            x1, x2 = max(0, min(image_w, x1)), max(0, min(image_w, x2))
            y1, y2 = max(0, min(image_h, y1)), max(0, min(image_h, y2))
            if x2 <= x1:
                x2 = min(image_w, x1 + 1)
            if y2 <= y1:
                y2 = min(image_h, y1 + 1)
            region_gt = gt[y1:y2, x1:x2]
            region_valid = valid[y1:y2, x1:x2]
            area = max((y2 - y1) * (x2 - x1), 1)
            gt_ratio = float((region_gt > 0).sum() / area) if region_gt.size else 0.0
            rows.append(
                PatchMappingRecord(
                    patch_i=gy,
                    patch_j=gx,
                    patch_index=gy * grid_w + gx,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    image_h=image_h,
                    image_w=image_w,
                    x_center=float((x1 + x2 - 1) * 0.5),
                    y_center=float((y1 + y2 - 1) * 0.5),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    scale_x=float(x2 - x1),
                    scale_y=float(y2 - y1),
                    half_patch_offset_x=0.0,
                    half_patch_offset_y=0.0,
                    crop_offset_x=0,
                    crop_offset_y=0,
                    valid_overlap_ratio=float(region_valid.mean()) if region_valid.size else 0.0,
                    gt_overlap_ratio=gt_ratio,
                    gt_any_overlap=bool(np.any(region_gt > 0)),
                    gt_overlap_ratio_5=bool(gt_ratio > 0.05),
                    center_inside_box=True,
                    valid_mask_aligned=bool(valid.shape == image_shape),
                    gt_mask_aligned=bool(gt.shape == image_shape),
                )
            )
    return rows


def infer_image_shape(boxes: np.ndarray, gt_mask: np.ndarray | None, valid_mask: np.ndarray | None) -> tuple[int, int]:
    if gt_mask is not None:
        arr = np.asarray(gt_mask)
        return int(arr.shape[0]), int(arr.shape[1])
    if valid_mask is not None:
        arr = np.asarray(valid_mask)
        return int(arr.shape[0]), int(arr.shape[1])
    return int(np.max(boxes[..., 3])), int(np.max(boxes[..., 2]))
