from __future__ import annotations

"""
Geometry detectability metrics for Workflow 4.4.

All GT usage in this module is evaluation-only.
"""

from typing import Any

import numpy as np

from metrics.aupro import AUPROError, compute_aupro, connected_components
from metrics.patch_topk_precision import patch_topk_overlap_precision
from metrics.topk_precision import pixel_precision_from_heatmap, topk_hit_mask
from modules.patch_to_pixel_mapper import PatchMappingRecord, gt_geo_observable_ratio


EPS = 1e-8


def evaluate_score_map(
    score_map: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
    mapping: list[PatchMappingRecord] | None = None,
) -> dict[str, float]:
    score = np.nan_to_num(np.asarray(score_map, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    gt = np.asarray(gt_mask, dtype=np.uint8)
    if score.shape != gt.shape:
        raise ValueError(f"score_map shape {score.shape} must match gt_mask shape {gt.shape}")
    valid = np.ones(gt.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != gt.shape:
        raise ValueError(f"valid_mask shape {valid.shape} must match gt_mask shape {gt.shape}")

    mask = valid & np.isfinite(score)
    out: dict[str, float] = {
        "pixel_auroc": safe_auroc_ranked(gt[mask].reshape(-1), score[mask].reshape(-1)),
        "pixel_top5_precision": pixel_precision_from_heatmap(score, gt, mask, 0.05),
        "GT_geo_observable_ratio": gt_geo_observable_ratio(gt, mask) if np.any(gt > 0) else float("nan"),
    }
    try:
        out["aupro"] = float(compute_aupro(score[None], gt[None], mask[None]))
    except AUPROError:
        out["aupro"] = float("nan")

    if mapping is not None:
        patch_score = patch_score_from_pixel_map(score, mapping)
        out["patch_top5_precision"] = patch_topk_overlap_precision(patch_score, mapping, ratio=0.05, rule="any_overlap")
        out["patch_top5_overlap_ratio_5"] = patch_topk_overlap_precision(patch_score, mapping, ratio=0.05, rule="overlap_ratio_5")
    else:
        out["patch_top5_precision"] = float("nan")
        out["patch_top5_overlap_ratio_5"] = float("nan")

    out.update(peak_distance_metrics(score, gt, mask))
    return out


def defect_scale_stats(
    gt_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
    mapping: list[PatchMappingRecord] | None = None,
) -> dict[str, float]:
    gt = np.asarray(gt_mask, dtype=bool)
    valid = np.ones(gt.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    comps = connected_components(gt)
    areas = np.asarray([len(comp) for comp in comps], dtype=np.float32)
    boundary = gt_boundary_mask(gt)
    rows: dict[str, float] = {
        "gt_area": int(gt.sum()),
        "gt_area_ratio": float(gt.mean()) if gt.size else float("nan"),
        "component_count": int(len(comps)),
        "mean_component_area": float(areas.mean()) if areas.size else 0.0,
        "median_component_area": float(np.median(areas)) if areas.size else 0.0,
        "min_component_area": float(areas.min()) if areas.size else 0.0,
        "max_component_area": float(areas.max()) if areas.size else 0.0,
        "gt_boundary_ratio": float(boundary.sum() / max(gt.sum(), 1)),
        "thin_region_ratio": thin_region_ratio(gt),
        "gt_concentrated_on_boundary": float(boundary.sum() / max(gt.sum(), 1) >= 0.75),
        "GT_geo_observable_ratio": gt_geo_observable_ratio(gt.astype(np.uint8), valid) if np.any(gt) else float("nan"),
    }
    if mapping is not None:
        overlap_rows = [row for row in mapping if row.gt_any_overlap]
        patch_areas = np.asarray([(row.y2 - row.y1) * (row.x2 - row.x1) for row in overlap_rows], dtype=np.float32)
        rows["gt_patch_overlap_count"] = int(len(overlap_rows))
        rows["gt_to_patch_area_ratio"] = float(gt.sum() / max(float(patch_areas.mean()), 1.0)) if patch_areas.size else float("nan")
        coverages = []
        for comp in comps:
            comp_mask = np.zeros(gt.shape, dtype=bool)
            comp_mask[comp[:, 0], comp[:, 1]] = True
            count = 0
            for row in mapping:
                if np.any(comp_mask[row.y1 : row.y2, row.x1 : row.x2]):
                    count += 1
            coverages.append(count)
        rows["component_patch_coverage_mean"] = float(np.mean(coverages)) if coverages else 0.0
        rows["component_patch_coverage_min"] = float(np.min(coverages)) if coverages else 0.0
    else:
        rows["gt_patch_overlap_count"] = float("nan")
        rows["gt_to_patch_area_ratio"] = float("nan")
        rows["component_patch_coverage_mean"] = float("nan")
        rows["component_patch_coverage_min"] = float("nan")
    return rows


def peak_distance_metrics(score_map: np.ndarray, gt_mask: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    score = np.asarray(score_map, dtype=np.float32)
    gt = np.asarray(gt_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(score)
    boundary = gt_boundary_mask(gt)
    if not np.any(valid) or not np.any(gt):
        return {
            "peak_distance_to_gt": float("nan"),
            "top5_distance_to_gt": float("nan"),
            "peak_inside_gt_ratio": float("nan"),
            "peak_boundary_ratio": float("nan"),
            "peak_outside_gt_ratio": float("nan"),
            "top5_inside_gt_ratio": float("nan"),
        }
    valid_flat = np.flatnonzero(valid.reshape(-1))
    peak_flat = valid_flat[int(np.argmax(score.reshape(-1)[valid_flat]))]
    py, px = np.unravel_index(peak_flat, score.shape)
    top5 = topk_hit_mask(score, valid, 0.05)
    gt_coords = np.argwhere(gt)
    top_coords = np.argwhere(top5)
    peak_dist = min_distance_to_coords(np.asarray([[py, px]], dtype=np.int64), gt_coords)
    top_dist = min_distance_to_coords(top_coords, gt_coords)
    peak_inside = bool(gt[py, px])
    peak_boundary = bool(boundary[py, px])
    return {
        "peak_distance_to_gt": float(peak_dist),
        "top5_distance_to_gt": float(top_dist),
        "peak_inside_gt_ratio": float(peak_inside),
        "peak_boundary_ratio": float(peak_boundary),
        "peak_outside_gt_ratio": float(not peak_inside),
        "top5_inside_gt_ratio": float(gt[top5].mean()) if np.any(top5) else float("nan"),
    }


def patch_score_from_pixel_map(score_map: np.ndarray, mapping: list[PatchMappingRecord]) -> np.ndarray:
    if not mapping:
        return np.zeros((0, 0), dtype=np.float32)
    grid_h, grid_w = mapping[0].grid_h, mapping[0].grid_w
    score = np.asarray(score_map, dtype=np.float32)
    patch = np.zeros((grid_h, grid_w), dtype=np.float32)
    for row in mapping:
        region = score[row.y1 : row.y2, row.x1 : row.x2]
        patch[row.patch_i, row.patch_j] = float(np.nanmean(region)) if region.size else 0.0
    return np.nan_to_num(patch, nan=0.0).astype(np.float32)


def gt_boundary_mask(gt_mask: np.ndarray) -> np.ndarray:
    gt = np.asarray(gt_mask, dtype=bool)
    if not np.any(gt):
        return np.zeros(gt.shape, dtype=bool)
    padded = np.pad(gt, 1, mode="constant", constant_values=False)
    center = padded[1:-1, 1:-1]
    eroded = (
        center
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return gt & ~eroded


def thin_region_ratio(gt_mask: np.ndarray) -> float:
    gt = np.asarray(gt_mask, dtype=bool)
    if not np.any(gt):
        return 0.0
    boundary = gt_boundary_mask(gt)
    return float(boundary.sum() / max(gt.sum(), 1))


def min_distance_to_coords(points: np.ndarray, target_coords: np.ndarray) -> float:
    if points.size == 0 or target_coords.size == 0:
        return float("nan")
    distances = []
    for y, x in points:
        dist2 = (target_coords[:, 0] - int(y)) ** 2 + (target_coords[:, 1] - int(x)) ** 2
        distances.append(float(np.sqrt(np.min(dist2))))
    return float(np.mean(distances)) if distances else float("nan")


def observability_type(aupro: float, top5: float, rgb_aupro: float | None = None) -> str:
    a = safe_float(aupro)
    t = safe_float(top5)
    r = safe_float(rgb_aupro) if rgb_aupro is not None else float("nan")
    high_geo = (np.isfinite(t) and t >= 0.10) or (np.isfinite(a) and a >= 0.55)
    low_geo = (not np.isfinite(t) or t < 0.05) and (not np.isfinite(a) or a < 0.35)
    if high_geo:
        return "geometry-observable"
    if low_geo and np.isfinite(r) and r >= 0.55:
        return "appearance-dominant"
    if low_geo:
        return "geometry-unobservable"
    return "mixed"


def safe_auroc_ranked(labels: list[float] | np.ndarray, scores: list[float] | np.ndarray) -> float:
    y = np.asarray(labels).reshape(-1)
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    pos_mask = y > 0.5
    n_pos = int(pos_mask.sum())
    n_neg = int((~pos_mask).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    sorted_pos = pos_mask[order]
    rank_sum_pos = 0.0
    i = 0
    total = sorted_scores.size
    while i < total:
        j = i + 1
        while j < total and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = (float(i + 1) + float(j)) * 0.5
        rank_sum_pos += avg_rank * float(sorted_pos[i:j].sum())
        i = j
    return float((rank_sum_pos - n_pos * (n_pos + 1) * 0.5) / max(float(n_pos * n_neg), EPS))


def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default
