from __future__ import annotations

"""
Patch-to-pixel geometry audit helpers.

The mapper is deterministic and label-passive: GT/valid masks are used only to
measure overlap and alignment diagnostics, not to modify H_geo scores.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SpatialTransformRecord:
    rgb_h: int
    rgb_w: int
    xyz_h: int
    xyz_w: int
    gt_h: int
    gt_w: int
    valid_h: int
    valid_w: int
    model_input_h: int
    model_input_w: int
    patch_grid_h: int
    patch_grid_w: int
    crop_x1: int = 0
    crop_y1: int = 0
    crop_x2: int = 0
    crop_y2: int = 0
    pad_left: int = 0
    pad_top: int = 0
    pad_right: int = 0
    pad_bottom: int = 0
    resize_scale_x: float = 1.0
    resize_scale_y: float = 1.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    align_corners: bool = False
    receptive_field_policy: str = "regular_grid_region"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PatchMappingRecord:
    patch_i: int
    patch_j: int
    patch_index: int
    grid_h: int
    grid_w: int
    image_h: int
    image_w: int
    x_center: float
    y_center: float
    x1: int
    y1: int
    x2: int
    y2: int
    scale_x: float
    scale_y: float
    half_patch_offset_x: float
    half_patch_offset_y: float
    crop_offset_x: int
    crop_offset_y: int
    valid_overlap_ratio: float
    gt_overlap_ratio: float
    gt_any_overlap: bool
    gt_overlap_ratio_5: bool
    center_inside_box: bool
    valid_mask_aligned: bool
    gt_mask_aligned: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_patch_mapping(
    patch_grid: tuple[int, int] | int,
    image_shape: tuple[int, int],
    gt_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    crop_offset: tuple[int, int] = (0, 0),
    transform: SpatialTransformRecord | None = None,
) -> list[PatchMappingRecord]:
    grid_h, grid_w = normalize_grid(patch_grid)
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    if transform is None:
        transform = build_spatial_transform_record(
            rgb_shape=(image_h, image_w),
            xyz_shape=(image_h, image_w),
            gt_shape=(image_h, image_w),
            valid_shape=(image_h, image_w),
            model_input_shape=(image_h, image_w),
            patch_grid=(grid_h, grid_w),
            crop=(crop_offset[0], crop_offset[1], 0, 0),
        )
    gt = coerce_optional_mask(gt_mask, (image_h, image_w))
    valid = coerce_optional_mask(valid_mask, (image_h, image_w), default=True)
    y_edges = np.linspace(0, image_h, grid_h + 1)
    x_edges = np.linspace(0, image_w, grid_w + 1)
    rows: list[PatchMappingRecord] = []
    scale_x = image_w / max(grid_w, 1)
    scale_y = image_h / max(grid_h, 1)
    for i in range(grid_h):
        for j in range(grid_w):
            y1, y2 = int(round(y_edges[i])), int(round(y_edges[i + 1]))
            x1, x2 = int(round(x_edges[j])), int(round(x_edges[j + 1]))
            y1, y2 = max(0, min(image_h, y1)), max(0, min(image_h, y2))
            x1, x2 = max(0, min(image_w, x1)), max(0, min(image_w, x2))
            if y2 <= y1:
                y2 = min(image_h, y1 + 1)
            if x2 <= x1:
                x2 = min(image_w, x1 + 1)
            region_valid = valid[y1:y2, x1:x2]
            region_gt = gt[y1:y2, x1:x2]
            area = max((y2 - y1) * (x2 - x1), 1)
            x_center = (x1 + x2 - 1) * 0.5
            y_center = (y1 + y2 - 1) * 0.5
            rows.append(
                PatchMappingRecord(
                    patch_i=i,
                    patch_j=j,
                    patch_index=i * grid_w + j,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    image_h=image_h,
                    image_w=image_w,
                    x_center=float(x_center),
                    y_center=float(y_center),
                    x1=int(x1),
                    y1=int(y1),
                    x2=int(x2),
                    y2=int(y2),
                    scale_x=float(scale_x),
                    scale_y=float(scale_y),
                    half_patch_offset_x=float(x_center - (j + 0.5) * scale_x),
                    half_patch_offset_y=float(y_center - (i + 0.5) * scale_y),
                    crop_offset_x=int(transform.crop_x1),
                    crop_offset_y=int(transform.crop_y1),
                    valid_overlap_ratio=float(region_valid.mean()) if region_valid.size else 0.0,
                    gt_overlap_ratio=float((region_gt > 0).sum() / area) if region_gt.size else 0.0,
                    gt_any_overlap=bool(np.any(region_gt > 0)),
                    gt_overlap_ratio_5=bool(region_gt.size and (region_gt > 0).sum() / area > 0.05),
                    center_inside_box=bool(x1 <= x_center < x2 and y1 <= y_center < y2),
                    valid_mask_aligned=bool(valid.shape == (image_h, image_w)),
                    gt_mask_aligned=bool(gt.shape == (image_h, image_w)),
                )
            )
    return rows


def build_spatial_transform_record(
    rgb_shape: tuple[int, int],
    xyz_shape: tuple[int, int],
    gt_shape: tuple[int, int],
    valid_shape: tuple[int, int],
    model_input_shape: tuple[int, int],
    patch_grid: tuple[int, int] | int,
    crop: tuple[int, int, int, int] = (0, 0, 0, 0),
    padding: tuple[int, int, int, int] = (0, 0, 0, 0),
    align_corners: bool = False,
    receptive_field_policy: str = "regular_grid_region",
) -> SpatialTransformRecord:
    grid_h, grid_w = normalize_grid(patch_grid)
    gt_h, gt_w = int(gt_shape[0]), int(gt_shape[1])
    model_h, model_w = int(model_input_shape[0]), int(model_input_shape[1])
    return SpatialTransformRecord(
        rgb_h=int(rgb_shape[0]),
        rgb_w=int(rgb_shape[1]),
        xyz_h=int(xyz_shape[0]),
        xyz_w=int(xyz_shape[1]),
        gt_h=gt_h,
        gt_w=gt_w,
        valid_h=int(valid_shape[0]),
        valid_w=int(valid_shape[1]),
        model_input_h=model_h,
        model_input_w=model_w,
        patch_grid_h=grid_h,
        patch_grid_w=grid_w,
        crop_x1=int(crop[0]),
        crop_y1=int(crop[1]),
        crop_x2=int(crop[2]),
        crop_y2=int(crop[3]),
        pad_left=int(padding[0]),
        pad_top=int(padding[1]),
        pad_right=int(padding[2]),
        pad_bottom=int(padding[3]),
        resize_scale_x=float(gt_w / max(model_w, 1)),
        resize_scale_y=float(gt_h / max(model_h, 1)),
        scale_x=float(gt_w / max(grid_w, 1)),
        scale_y=float(gt_h / max(grid_h, 1)),
        align_corners=bool(align_corners),
        receptive_field_policy=str(receptive_field_policy),
    )


def geo_observable_mask_from_mapping(
    mapping: list[PatchMappingRecord],
    image_shape: tuple[int, int],
    min_valid_ratio: float = 0.0,
) -> np.ndarray:
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    out = np.zeros((image_h, image_w), dtype=bool)
    threshold = float(min_valid_ratio)
    for row in mapping:
        if row.valid_overlap_ratio > threshold:
            out[row.y1 : row.y2, row.x1 : row.x2] = True
    return out


def gt_geo_observable_ratio(gt_mask: np.ndarray, geo_observable_mask: np.ndarray) -> float:
    gt = np.asarray(gt_mask, dtype=bool)
    geo = np.asarray(geo_observable_mask, dtype=bool)
    if gt.shape != geo.shape:
        raise ValueError(f"gt_mask shape {gt.shape} must match geo_observable_mask shape {geo.shape}")
    if not np.any(gt):
        return float("nan")
    return float(np.logical_and(gt, geo).sum() / max(gt.sum(), 1))


def normalize_grid(grid: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(grid, int):
        return int(grid), int(grid)
    return int(grid[0]), int(grid[1])


def coerce_optional_mask(mask: np.ndarray | None, shape: tuple[int, int], default: bool = False) -> np.ndarray:
    if mask is None:
        return np.full(shape, default, dtype=bool)
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.shape != shape:
        raise ValueError(f"mask shape {arr.shape} must match image shape {shape}")
    return arr.astype(bool)
