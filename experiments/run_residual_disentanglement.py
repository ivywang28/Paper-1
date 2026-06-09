from __future__ import annotations

"""
Build disentangled few-shot RGB-3D residual evidence maps.

This script implements the first innovation baseline for
"Residual Calibration for Few-Shot RGB-3D Industrial Anomaly Detection":
RGB appearance residuals, 3D geometry residuals, and RGB-3D correspondence
residuals are saved separately for each query image.

Baseline example:
python experiments/run_residual_disentanglement.py \
  --dataset mvtec3d \
  --k_shots 1 2 4 8 16 \
  --repeats 5 \
  --output_dir outputs/residual_disentanglement

Optimized example:
python experiments/run_residual_disentanglement.py \
  --dataset mvtec3d \
  --k_shots 1 2 4 8 16 \
  --repeats 5 \
  --use_valid_patch_filter \
  --use_surface_state \
  --use_state_memory \
  --use_state_normalization \
  --use_enhanced_geometry_feature \
  --use_texture_prototypes \
  --use_cross_mapping \
  --save_debug \
  --output_dir outputs/residual_disentanglement_optimized

Fast smoke check:
python experiments/run_residual_disentanglement.py --smoke_test --k_shots 1 --repeats 1 --grid 4
"""

import argparse
import csv
import json
import math
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings("ignore", message="Could not find the number of physical cores.*")

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from region_residual_probe import (  # noqa: E402
    DINOv2RGBExtractor,
    NearestMemory,
    block_view,
    list_samples,
    load_or_extract,
    patch_max,
    patch_positions,
    query_global,
    read_xyz_tiff,
    standardize,
    standardize_fit,
    topk_mean,
)
from residual_adapters import (  # noqa: E402
    DINOv2MultiLayerRGBExtractor,
    DINOv3RGBExtractor,
    ResidualDeviationAdapter,
    dinov2_multilayer_cache_model_name,
    extract_rgb_texture_adapter_features,
    extract_surface_geometry_adapter_features,
    load_or_extract_adapter_payload,
)


STATE_NAMES = ("texture_complexity", "curvature", "boundary_distance", "point_sparsity")
BRANCH_ARRAYS = {
    "rgb": "R_rgb",
    "geo": "R_geo",
    "cross": "R_cross",
}


@dataclass
class LoadedSample:
    category: str
    split: str
    defect_type: str
    sample_id: str
    image_label: int
    rgb_feat: np.ndarray
    geo_feat: np.ndarray
    patch_gt: np.ndarray
    valid_mask: np.ndarray
    states: dict[str, np.ndarray]
    rgb_image: np.ndarray
    xyz_vis: np.ndarray

    @property
    def key(self) -> str:
        return f"{self.category}_{self.split}_{self.defect_type}_{self.sample_id}"


@dataclass
class CrossModalProjection:
    rgb_mean: np.ndarray
    geo_mean: np.ndarray
    rgb_basis: np.ndarray
    geo_basis: np.ndarray

    def direct_residual(self, rgb: np.ndarray, geo: np.ndarray) -> np.ndarray:
        rgb_proj = (rgb - self.rgb_mean) @ self.rgb_basis
        geo_proj = (geo - self.geo_mean) @ self.geo_basis
        dim = max(rgb_proj.shape[1], 1)
        return (np.linalg.norm(rgb_proj - geo_proj, axis=1) / math.sqrt(dim)).astype(np.float32)


@dataclass
class CrossModalMapping:
    rgb_to_geo: np.ndarray
    geo_to_rgb: np.ndarray

    def residual(self, rgb: np.ndarray, geo: np.ndarray) -> np.ndarray:
        rgb_aug = append_bias(rgb)
        geo_aug = append_bias(geo)
        pred_geo = rgb_aug @ self.rgb_to_geo
        pred_rgb = geo_aug @ self.geo_to_rgb
        rgb_err = np.linalg.norm(pred_rgb - rgb, axis=1) / math.sqrt(max(rgb.shape[1], 1))
        geo_err = np.linalg.norm(pred_geo - geo, axis=1) / math.sqrt(max(geo.shape[1], 1))
        return (0.5 * (rgb_err + geo_err)).astype(np.float32)


def append_bias(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x.astype(np.float32, copy=False), np.ones((x.shape[0], 1), dtype=np.float32)], axis=1)


def finite_mad(values: np.ndarray) -> float:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return float("nan")
    med = np.median(vals)
    return float(np.median(np.abs(vals - med)))


def robust_scale(values: np.ndarray, percentile: float = 95.0) -> float:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return 1.0
    return max(float(np.percentile(vals, percentile)), 1e-6)


def squash_distance(values: np.ndarray, scale: float | np.ndarray) -> np.ndarray:
    values = np.maximum(values.astype(np.float32, copy=False), 0.0)
    scale_arr = np.maximum(np.asarray(scale, dtype=np.float32), 1e-6)
    return (values / (values + scale_arr)).astype(np.float32)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    mask = np.isfinite(scores)
    labels = labels[mask].astype(np.uint8)
    scores = scores[mask].astype(np.float32)
    if labels.size == 0 or len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def block_nanmean(values: np.ndarray, grid: int) -> np.ndarray:
    blocks = block_view(values[..., None], grid)[..., 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        out = np.nanmean(blocks, axis=(2, 3))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1).astype(np.float32)


def distance_transform_fallback(valid: np.ndarray) -> np.ndarray:
    h, w = valid.shape
    inf = float(h + w + 1)
    dist = np.where(valid, inf, 0.0).astype(np.float32)
    for y in range(h):
        for x in range(w):
            if y > 0:
                dist[y, x] = min(dist[y, x], dist[y - 1, x] + 1.0)
            if x > 0:
                dist[y, x] = min(dist[y, x], dist[y, x - 1] + 1.0)
    for y in range(h - 1, -1, -1):
        for x in range(w - 1, -1, -1):
            if y + 1 < h:
                dist[y, x] = min(dist[y, x], dist[y + 1, x] + 1.0)
            if x + 1 < w:
                dist[y, x] = min(dist[y, x], dist[y, x + 1] + 1.0)
    return np.where(valid, dist, 0.0).astype(np.float32)


def normalized_distance_to_invalid(valid: np.ndarray) -> np.ndarray:
    if not valid.any():
        return np.zeros(valid.shape, dtype=np.float32)
    if valid.all():
        yy, xx = np.indices(valid.shape)
        border = np.minimum.reduce([yy, xx, valid.shape[0] - 1 - yy, valid.shape[1] - 1 - xx]).astype(np.float32)
        dist = border + 1.0
    else:
        try:
            from scipy.ndimage import distance_transform_edt

            dist = distance_transform_edt(valid).astype(np.float32)
        except Exception:
            dist = distance_transform_fallback(valid)
    dist = np.where(valid, dist, 0.0)
    mx = float(dist.max())
    if mx <= 1e-6:
        return np.zeros(valid.shape, dtype=np.float32)
    return (dist / mx).astype(np.float32)


def valid_patch_mask_from_xyz(xyz: np.ndarray, grid: int, min_valid_ratio: float = 0.25) -> np.ndarray:
    finite = np.isfinite(xyz).all(axis=-1)
    nonzero = np.abs(xyz).sum(axis=-1) > 1e-12
    valid = (finite & nonzero).astype(np.float32)
    blocks = block_view(valid[..., None], grid)[..., 0]
    return (blocks.mean(axis=(2, 3)).reshape(-1) >= min_valid_ratio)


def texture_complexity_from_rgb(rgb: np.ndarray, grid: int) -> dict[str, np.ndarray]:
    rgb_f = rgb.astype(np.float32) / 255.0
    gray = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    gy, gx = np.gradient(gray)
    grad = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    blocks = block_view(grad[..., None], grid)[..., 0]
    texture = blocks.mean(axis=(2, 3)) + blocks.std(axis=(2, 3))
    return {"texture_complexity": texture.reshape(-1).astype(np.float32)}


def surface_state_from_xyz(xyz: np.ndarray, grid: int) -> dict[str, np.ndarray]:
    finite = np.isfinite(xyz).all(axis=-1)
    nonzero = np.abs(xyz).sum(axis=-1) > 1e-12
    valid = finite & nonzero

    z = xyz[..., 2].astype(np.float32, copy=False)
    fill = float(np.nanmedian(z[valid])) if valid.any() else 0.0
    z_filled = np.where(valid, z, fill).astype(np.float32, copy=False)

    gy, gx = np.gradient(z_filled)
    gyy, _ = np.gradient(gy)
    _, gxx = np.gradient(gx)
    curvature = np.where(valid, np.abs(gxx + gyy), np.nan).astype(np.float32)

    boundary_distance = normalized_distance_to_invalid(valid)
    valid_blocks = block_view(valid.astype(np.float32)[..., None], grid)[..., 0]
    point_sparsity = 1.0 - valid_blocks.mean(axis=(2, 3))

    return {
        "curvature": block_nanmean(curvature, grid),
        "boundary_distance": block_nanmean(boundary_distance, grid),
        "point_sparsity": point_sparsity.reshape(-1).astype(np.float32),
    }


def extract_enhanced_geometry_features(xyz: np.ndarray, grid: int) -> np.ndarray:
    finite = np.isfinite(xyz).all(axis=-1)
    nonzero = np.abs(xyz).sum(axis=-1) > 1e-12
    valid = finite & nonzero
    z = xyz[..., 2].astype(np.float32, copy=False)
    fill = float(np.nanmedian(z[valid])) if valid.any() else 0.0
    z_filled = np.where(valid, z, fill).astype(np.float32, copy=False)

    gy, gx = np.gradient(z_filled)
    normal = np.stack([-gx, -gy, np.ones_like(z_filled)], axis=-1).astype(np.float32)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    gyy, _ = np.gradient(gy)
    _, gxx = np.gradient(gx)
    curvature = np.where(valid, np.abs(gxx + gyy), np.nan).astype(np.float32)

    normal_blocks = block_view(normal, grid)
    valid_blocks = block_view(valid.astype(np.float32)[..., None], grid)[..., 0]
    curvature_blocks = block_view(curvature[..., None], grid)[..., 0]
    xyz_blocks = block_view(xyz, grid)

    features = []
    for y in range(grid):
        for x in range(grid):
            v = valid_blocks[y, x] > 0.5
            normals = normal_blocks[y, x][v]
            points = xyz_blocks[y, x][v]
            curv = curvature_blocks[y, x][v]
            valid_ratio = float(v.mean())
            if normals.size:
                mean_normal = normals.mean(axis=0)
                mean_normal /= max(float(np.linalg.norm(mean_normal)), 1e-6)
                normal_variation = float(np.linalg.norm(normals - mean_normal[None, :], axis=1).mean())
            else:
                mean_normal = np.zeros(3, dtype=np.float32)
                normal_variation = 0.0
            if points.shape[0] >= 3:
                centered = points - points.mean(axis=0, keepdims=True)
                try:
                    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
                    plane_normal = vt[-1]
                    plane_dist = np.abs(centered @ plane_normal)
                    plane_residual = float(plane_dist.mean())
                except np.linalg.LinAlgError:
                    plane_residual = 0.0
            else:
                plane_residual = 0.0
            curv_mean = float(np.nanmean(curv)) if curv.size else 0.0
            curv_std = float(np.nanstd(curv)) if curv.size else 0.0
            features.append(
                [
                    float(mean_normal[0]),
                    float(mean_normal[1]),
                    float(mean_normal[2]),
                    normal_variation,
                    curv_mean,
                    curv_std,
                    plane_residual,
                    valid_ratio,
                ]
            )
    return np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def make_bin_edges(values: np.ndarray, num_bins: int) -> np.ndarray:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float32)
    lo = float(vals.min())
    hi = float(vals.max())
    if abs(hi - lo) < 1e-12:
        eps = max(abs(lo), 1.0) * 1e-6
        return np.linspace(lo - eps, hi + eps, num_bins + 1, dtype=np.float32)
    edges = np.quantile(vals, np.linspace(0.0, 1.0, num_bins + 1)).astype(np.float64)
    eps = max(abs(hi - lo), 1.0) * 1e-9
    for idx in range(1, len(edges)):
        if edges[idx] <= edges[idx - 1]:
            edges[idx] = edges[idx - 1] + eps
    return edges.astype(np.float32)


def assign_state_bins(
    states: dict[str, np.ndarray],
    num_bins: int = 5,
    edges: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if edges is None:
        edges = {name: make_bin_edges(states[name], num_bins) for name in STATE_NAMES}
    bins = []
    for name in STATE_NAMES:
        vals = states[name].astype(np.float32, copy=False)
        current = np.digitize(vals, edges[name][1:-1], right=False)
        current = np.clip(current, 0, len(edges[name]) - 2).astype(np.int64)
        current[~np.isfinite(vals)] = -1
        bins.append(current)
    return np.stack(bins, axis=1), edges


def query_state_memory(
    ref: np.ndarray,
    query: np.ndarray,
    ref_bins: np.ndarray,
    query_bins: np.ndarray,
    neighbor_radius: int,
    min_bin_patches: int,
    distance_device: str,
    distance_batch_size: int,
) -> np.ndarray:
    if ref.shape[0] == 0:
        raise ValueError("Cannot query an empty memory bank.")
    global_nn = NearestMemory(ref, distance_device, distance_batch_size)
    out = query_global(global_nn, query)
    if ref_bins.size == 0 or query_bins.size == 0:
        return out

    for code in np.unique(query_bins, axis=0):
        q_mask = np.all(query_bins == code[None, :], axis=1)
        if (code < 0).any():
            continue
        near = np.all((ref_bins >= 0) & (np.abs(ref_bins - code[None, :]) <= neighbor_radius), axis=1)
        if int(near.sum()) < min_bin_patches:
            continue
        local_nn = NearestMemory(ref[near], distance_device, distance_batch_size)
        out[q_mask] = query_global(local_nn, query[q_mask])
    return out.astype(np.float32)


def query_grouped_memory(
    ref: np.ndarray,
    query: np.ndarray,
    ref_groups: np.ndarray,
    query_groups: np.ndarray,
    min_group_patches: int,
    distance_device: str,
    distance_batch_size: int,
) -> np.ndarray:
    if ref.shape[0] == 0:
        raise ValueError("Cannot query an empty memory bank.")
    global_nn = NearestMemory(ref, distance_device, distance_batch_size)
    out = query_global(global_nn, query)
    for group in np.unique(query_groups):
        q_mask = query_groups == group
        r_mask = ref_groups == group
        if int(r_mask.sum()) < min_group_patches:
            continue
        local_nn = NearestMemory(ref[r_mask], distance_device, distance_batch_size)
        out[q_mask] = query_global(local_nn, query[q_mask])
    return out.astype(np.float32)


def self_nearest_residuals(ref: np.ndarray, distance_device: str = "numpy", distance_batch_size: int = 4096) -> np.ndarray:
    if ref.shape[0] < 2:
        return np.zeros(ref.shape[0], dtype=np.float32)
    ref = np.ascontiguousarray(ref.astype(np.float32, copy=False))
    ref_norm = np.sum(ref * ref, axis=1)
    outs = []
    for start in range(0, ref.shape[0], distance_batch_size):
        end = min(start + distance_batch_size, ref.shape[0])
        chunk = ref[start:end]
        dist2 = np.sum(chunk * chunk, axis=1, keepdims=True) + ref_norm[None, :] - 2.0 * (chunk @ ref.T)
        dist2 = np.maximum(dist2, 0.0)
        dist2[np.arange(end - start), np.arange(start, end)] = np.inf
        outs.append(np.sqrt(dist2.min(axis=1)).astype(np.float32))
    return np.concatenate(outs, axis=0)


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    vals = values[np.isfinite(values)].astype(np.float32)
    if vals.size == 0:
        return 0.0, 1.0
    median = float(np.median(vals))
    mad = finite_mad(vals)
    scale = max(1.4826 * mad, float(vals.std(ddof=0)), 1e-6)
    return median, scale


def state_normalize_residual(
    query_values: np.ndarray,
    support_values: np.ndarray,
    support_bins: np.ndarray,
    query_bins: np.ndarray,
    neighbor_radius: int,
    min_bin_patches: int,
) -> np.ndarray:
    global_median, global_scale = robust_location_scale(support_values)
    out = np.maximum((query_values.astype(np.float32) - global_median) / global_scale, 0.0)
    if support_bins.size == 0 or query_bins.size == 0:
        return out.astype(np.float32)
    for code in np.unique(query_bins, axis=0):
        q_mask = np.all(query_bins == code[None, :], axis=1)
        if (code < 0).any():
            continue
        near = np.all((support_bins >= 0) & (np.abs(support_bins - code[None, :]) <= neighbor_radius), axis=1)
        if int(near.sum()) < min_bin_patches:
            continue
        median, scale = robust_location_scale(support_values[near])
        out[q_mask] = np.maximum((query_values[q_mask] - median) / scale, 0.0)
    return out.astype(np.float32)


def fit_texture_prototype_groups(
    ref: np.ndarray,
    query: np.ndarray,
    n_prototypes: int,
    min_group_patches: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_clusters = min(max(1, int(n_prototypes)), ref.shape[0])
    if ref.shape[0] < max(2, min_group_patches) or n_clusters == 1:
        return np.zeros(ref.shape[0], dtype=np.int64), np.zeros(query.shape[0], dtype=np.int64)
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=5)
    ref_groups = kmeans.fit_predict(ref).astype(np.int64)
    query_groups = kmeans.predict(query).astype(np.int64)
    return ref_groups, query_groups


def active_geo_adapter(args: argparse.Namespace) -> str:
    if getattr(args, "geo_adapter", "none") != "none":
        return args.geo_adapter
    return "enhanced" if args.use_enhanced_geometry_feature else "none"


def apply_geo_adapter_features(geo_feat: np.ndarray, xyz: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    adapter = active_geo_adapter(args)
    if adapter == "none":
        return geo_feat.astype(np.float32)
    if adapter == "enhanced":
        extra = extract_enhanced_geometry_features(xyz, args.grid)
    elif adapter == "surface":
        extra = extract_surface_geometry_adapter_features(xyz, args.grid)
    else:
        raise ValueError(f"Unknown geo_adapter={adapter}")
    return np.concatenate([geo_feat.astype(np.float32), extra.astype(np.float32)], axis=1)


def fit_cross_modal_projection(ref_rgb: np.ndarray, ref_geo: np.ndarray, output_dim: int = 32) -> CrossModalProjection:
    if ref_rgb.shape[0] != ref_geo.shape[0]:
        raise ValueError("RGB and 3D support features must be paired patch-wise.")
    rgb_mean = ref_rgb.mean(axis=0, keepdims=True).astype(np.float32)
    geo_mean = ref_geo.mean(axis=0, keepdims=True).astype(np.float32)
    x = (ref_rgb - rgb_mean).astype(np.float32)
    y = (ref_geo - geo_mean).astype(np.float32)
    cross = (x.T @ y) / max(ref_rgb.shape[0] - 1, 1)
    try:
        u, _s, vt = np.linalg.svd(cross, full_matrices=False)
    except np.linalg.LinAlgError:
        dim = min(output_dim, ref_rgb.shape[1], ref_geo.shape[1])
        u = np.eye(ref_rgb.shape[1], dim, dtype=np.float32)
        vt = np.eye(dim, ref_geo.shape[1], dtype=np.float32)
    dim = max(1, min(output_dim, u.shape[1], vt.shape[0]))
    return CrossModalProjection(
        rgb_mean=rgb_mean,
        geo_mean=geo_mean,
        rgb_basis=u[:, :dim].astype(np.float32),
        geo_basis=vt.T[:, :dim].astype(np.float32),
    )


def fit_cross_modal_mapping(ref_rgb: np.ndarray, ref_geo: np.ndarray, ridge: float = 1e-3) -> CrossModalMapping:
    rgb_aug = append_bias(ref_rgb)
    geo_aug = append_bias(ref_geo)

    def solve(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        gram = src.T @ src
        reg = np.eye(gram.shape[0], dtype=np.float32) * ridge
        reg[-1, -1] = 0.0
        rhs = src.T @ dst
        try:
            return np.linalg.solve(gram + reg, rhs).astype(np.float32)
        except np.linalg.LinAlgError:
            return (np.linalg.pinv(gram + reg) @ rhs).astype(np.float32)

    return CrossModalMapping(
        rgb_to_geo=solve(rgb_aug, ref_geo),
        geo_to_rgb=solve(geo_aug, ref_rgb),
    )


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    mask = mask.astype(bool)
    seen = np.zeros(mask.shape, dtype=bool)
    comps = []
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            coords = []
            stack = [(y, x)]
            seen[y, x] = True
            while stack:
                cy, cx = stack.pop()
                coords.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            comp = np.zeros(mask.shape, dtype=bool)
            yy, xx = zip(*coords)
            comp[np.asarray(yy), np.asarray(xx)] = True
            comps.append(comp)
    return comps


def compute_aupro(
    gt: np.ndarray,
    scores: np.ndarray,
    valid_mask: np.ndarray | None = None,
    max_fpr: float = 0.30,
    num_thresholds: int = 200,
) -> float:
    gt = gt.astype(np.uint8)
    scores = scores.astype(np.float32)
    valid = np.ones(gt.shape, dtype=bool) if valid_mask is None else valid_mask.astype(bool)
    components: list[tuple[int, np.ndarray]] = []
    for idx in range(gt.shape[0]):
        for comp in connected_components((gt[idx] > 0) & valid[idx]):
            if comp.any():
                components.append((idx, comp))
    normal = (gt == 0) & valid
    if not components or not normal.any():
        return float("nan")

    finite_scores = scores[np.isfinite(scores) & valid]
    if finite_scores.size == 0:
        return float("nan")
    lo, hi = float(finite_scores.min()), float(finite_scores.max())
    thresholds = np.linspace(hi + 1e-6, lo - 1e-6, num_thresholds)
    points = [(0.0, 0.0)]
    for threshold in thresholds:
        pred = (scores >= threshold) & valid
        fpr = float((pred & normal).sum() / max(int(normal.sum()), 1))
        if fpr > max_fpr:
            continue
        overlaps = [float((pred[idx] & comp).sum() / max(int(comp.sum()), 1)) for idx, comp in components]
        points.append((fpr, float(np.mean(overlaps))))
    if points[-1][0] < max_fpr:
        points.append((max_fpr, points[-1][1]))
    points = sorted(points, key=lambda x: x[0])
    xs = np.asarray([p[0] for p in points], dtype=np.float32)
    ys = np.asarray([p[1] for p in points], dtype=np.float32)
    return float(np.trapz(ys, xs) / max(max_fpr, 1e-6))


def image_score_from_map(scores: np.ndarray, valid: np.ndarray, ratio: float) -> float:
    vals = scores[valid & np.isfinite(scores)]
    if vals.size == 0:
        vals = scores[np.isfinite(scores)]
    if vals.size == 0:
        return float("nan")
    return topk_mean(vals.astype(np.float32), ratio)


def metric_pack(
    image_labels: np.ndarray,
    residual_maps: np.ndarray,
    patch_gt: np.ndarray,
    valid_masks: np.ndarray,
    image_topk_ratio: float,
) -> dict[str, float]:
    image_scores = np.asarray(
        [image_score_from_map(residual_maps[i], valid_masks[i], image_topk_ratio) for i in range(residual_maps.shape[0])],
        dtype=np.float32,
    )
    valid_flat = valid_masks.reshape(-1).astype(bool)
    patch_scores = residual_maps.reshape(-1)
    patch_labels = patch_gt.reshape(-1)
    return {
        "image_auroc": safe_auroc(image_labels, image_scores),
        "pixel_auroc": safe_auroc(patch_labels[valid_flat], patch_scores[valid_flat]),
        "aupro": compute_aupro(patch_gt, residual_maps, valid_masks),
        "image_score_mean": float(np.nanmean(image_scores)) if image_scores.size else float("nan"),
    }


def normalize_to_uint8(values: np.ndarray) -> np.ndarray:
    vals = values.astype(np.float32, copy=False)
    finite = np.isfinite(vals)
    if not finite.any():
        return np.zeros(vals.shape, dtype=np.uint8)
    lo = float(np.percentile(vals[finite], 1))
    hi = float(np.percentile(vals[finite], 99))
    if hi <= lo:
        hi = lo + 1e-6
    out = np.clip((vals - lo) / (hi - lo), 0.0, 1.0)
    out[~finite] = 0.0
    return (out * 255.0).astype(np.uint8)


def save_patch_png(values: np.ndarray, path: Path, size: tuple[int, int], mode: str = "L") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = normalize_to_uint8(values)
    image = Image.fromarray(arr, mode="L").resize(size, Image.Resampling.NEAREST)
    if mode == "RGB":
        image = image.convert("RGB")
    image.save(path)


def xyz_depth_visualization(xyz: np.ndarray) -> np.ndarray:
    finite = np.isfinite(xyz).all(axis=-1)
    nonzero = np.abs(xyz).sum(axis=-1) > 1e-12
    valid = finite & nonzero
    z = np.where(valid, xyz[..., 2], np.nan).astype(np.float32)
    return normalize_to_uint8(z)


def load_real_sample(
    sample: Any,
    args: argparse.Namespace,
    cache_dir: Path,
    rgb_extractor: Any,
    payload_cache: dict[str, dict[str, np.ndarray]],
    state_cache: dict[str, dict[str, np.ndarray]],
) -> LoadedSample:
    if args.rgb_feature == "dinov3":
        payload = load_or_extract_adapter_payload(
            sample,
            args.grid,
            cache_dir,
            args.rgb_feature,
            rgb_extractor,
            args.dinov3_model,
            args.dinov3_image_size,
            payload_cache,
        )
    elif args.rgb_feature == "dinov2" and args.dinov2_layers:
        payload = load_or_extract_adapter_payload(
            sample,
            args.grid,
            cache_dir,
            "dinov2_multilayer",
            rgb_extractor,
            dinov2_multilayer_cache_model_name(args.dinov2_model, args.dinov2_layers, args.dinov2_layer_fusion),
            args.dinov2_image_size,
            payload_cache,
        )
    else:
        payload = load_or_extract(
            sample,
            args.grid,
            cache_dir,
            args.rgb_feature,
            rgb_extractor,
            args.dinov2_model,
            args.dinov2_image_size,
            payload_cache,
        )
    rgb = np.asarray(Image.open(sample.rgb_path).convert("RGB"), dtype=np.uint8)
    xyz = read_xyz_tiff(sample.xyz_path)
    valid_mask = valid_patch_mask_from_xyz(xyz, args.grid, args.min_valid_patch_ratio)
    state_key = f"{sample.xyz_path}|{sample.rgb_path}"
    if state_key not in state_cache:
        state_cache[state_key] = {**texture_complexity_from_rgb(rgb, args.grid), **surface_state_from_xyz(xyz, args.grid)}
    rgb_feat = payload["rgb_feat"].astype(np.float32)
    if args.use_rgb_texture_adapter:
        rgb_feat = np.concatenate([rgb_feat, extract_rgb_texture_adapter_features(rgb, args.grid)], axis=1)
    geo_feat = apply_geo_adapter_features(payload["geo_feat"].astype(np.float32), xyz, args)
    return LoadedSample(
        category=sample.category,
        split=sample.split,
        defect_type=sample.defect_type,
        sample_id=sample.sample_id,
        image_label=sample.image_label,
        rgb_feat=rgb_feat,
        geo_feat=geo_feat,
        patch_gt=payload["patch_gt"].astype(np.uint8),
        valid_mask=valid_mask.astype(bool),
        states=state_cache[state_key],
        rgb_image=rgb,
        xyz_vis=xyz_depth_visualization(xyz),
    )


def make_synthetic_category(args: argparse.Namespace) -> tuple[str, list[LoadedSample], list[LoadedSample]]:
    rng = np.random.default_rng(args.seed)
    grid = args.grid
    patches = grid * grid
    rgb_dim = 8
    geo_dim = 6
    n_train = max(max(args.k_shots) + 2, 6)
    n_test = 4
    pos = patch_positions(grid)
    base_rgb = rng.normal(size=(patches, rgb_dim)).astype(np.float32)
    base_geo = rng.normal(size=(patches, geo_dim)).astype(np.float32)
    curvature = (pos[:, 0] ** 2 + 0.5 * pos[:, 1]).astype(np.float32)
    boundary_distance = (1.0 - np.maximum.reduce([pos[:, 0], pos[:, 1], 1.0 - pos[:, 0], 1.0 - pos[:, 1]])).astype(
        np.float32
    )
    boundary_distance -= boundary_distance.min()
    boundary_distance /= max(float(boundary_distance.max()), 1e-6)
    sparsity = (0.1 + 0.6 * pos[:, 1]).astype(np.float32)
    texture = (0.15 + 0.75 * pos[:, 0]).astype(np.float32)
    states = {
        "texture_complexity": texture,
        "curvature": curvature,
        "boundary_distance": boundary_distance,
        "point_sparsity": sparsity,
    }

    def maybe_adapt_rgb(rgb_feat: np.ndarray) -> np.ndarray:
        if not args.use_rgb_texture_adapter:
            return rgb_feat.astype(np.float32)
        extra = np.stack(
            [
                texture,
                0.5 * texture,
                curvature,
                0.5 * curvature,
                sparsity,
            ],
            axis=1,
        )
        return np.concatenate([rgb_feat.astype(np.float32), extra.astype(np.float32)], axis=1)

    def maybe_enhance_geo(geo_feat: np.ndarray) -> np.ndarray:
        adapter = active_geo_adapter(args)
        if adapter == "none":
            return geo_feat.astype(np.float32)
        if adapter == "surface":
            extra = np.stack(
                [
                    np.zeros(patches, dtype=np.float32),
                    np.zeros(patches, dtype=np.float32),
                    np.ones(patches, dtype=np.float32),
                    curvature,
                    sparsity,
                    texture,
                    curvature,
                    0.5 * curvature,
                    sparsity,
                    texture,
                    curvature,
                    0.5 * curvature,
                ],
                axis=1,
            )
        else:
            extra = np.stack(
                [
                    np.zeros(patches, dtype=np.float32),
                    np.zeros(patches, dtype=np.float32),
                    np.ones(patches, dtype=np.float32),
                    curvature,
                    curvature,
                    texture,
                    sparsity,
                    1.0 - sparsity,
                ],
                axis=1,
            )
        return np.concatenate([geo_feat.astype(np.float32), extra.astype(np.float32)], axis=1)

    def image_from_index(index: int, anomaly: bool) -> np.ndarray:
        yy, xx = np.indices((grid * 8, grid * 8))
        arr = np.stack(
            [
                (xx + 17 * index) % 255,
                (yy * 2 + 11 * index) % 255,
                ((xx + yy) // 2 + 23 * index) % 255,
            ],
            axis=-1,
        ).astype(np.uint8)
        if anomaly:
            arr[10:22, 10:22, 0] = 255
        return arr

    train = []
    for idx in range(n_train):
        train.append(
            LoadedSample(
                category="synthetic",
                split="train",
                defect_type="good",
                sample_id=f"{idx:03d}",
                image_label=0,
                rgb_feat=maybe_adapt_rgb(base_rgb + rng.normal(scale=0.05, size=(patches, rgb_dim)).astype(np.float32)),
                geo_feat=maybe_enhance_geo(base_geo + rng.normal(scale=0.05, size=(patches, geo_dim)).astype(np.float32)),
                patch_gt=np.zeros(patches, dtype=np.uint8),
                valid_mask=np.ones(patches, dtype=bool),
                states={name: value.copy() for name, value in states.items()},
                rgb_image=image_from_index(idx, False),
                xyz_vis=normalize_to_uint8(sparsity.reshape(grid, grid)).repeat(8, axis=0).repeat(8, axis=1),
            )
        )

    test = []
    anomaly_patch = (grid // 2) * grid + (grid // 2)
    for idx in range(n_test):
        is_anom = idx >= n_test // 2
        rgb_feat = base_rgb + rng.normal(scale=0.06, size=(patches, rgb_dim)).astype(np.float32)
        geo_feat = base_geo + rng.normal(scale=0.06, size=(patches, geo_dim)).astype(np.float32)
        gt = np.zeros(patches, dtype=np.uint8)
        if is_anom:
            rgb_feat[anomaly_patch] += 2.5
            geo_feat[anomaly_patch] -= 2.0
            gt[anomaly_patch] = 1
        test.append(
            LoadedSample(
                category="synthetic",
                split="test",
                defect_type="dent" if is_anom else "good",
                sample_id=f"{idx:03d}",
                image_label=int(is_anom),
                rgb_feat=maybe_adapt_rgb(rgb_feat),
                geo_feat=maybe_enhance_geo(geo_feat),
                patch_gt=gt,
                valid_mask=np.ones(patches, dtype=bool),
                states={name: value.copy() for name, value in states.items()},
                rgb_image=image_from_index(idx, is_anom),
                xyz_vis=normalize_to_uint8(sparsity.reshape(grid, grid)).repeat(8, axis=0).repeat(8, axis=1),
            )
        )
    return "synthetic", train, test


def discover_mvtec3d_categories(root: Path) -> list[str]:
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}. Pass --data_root or use --smoke_test.")
    categories = [p.name for p in sorted(root.iterdir()) if p.is_dir() and (p / "train").exists() and (p / "test").exists()]
    if not categories:
        raise FileNotFoundError(f"No MVTec 3D-AD category folders found under {root}.")
    return categories


def load_real_category(
    args: argparse.Namespace,
    category: str,
    cache_dir: Path,
    rgb_extractor: Any,
    payload_cache: dict[str, dict[str, np.ndarray]],
    state_cache: dict[str, dict[str, np.ndarray]],
) -> tuple[str, list[LoadedSample], list[LoadedSample]]:
    train_good = [s for s in list_samples(args.data_root, category, "train") if s.defect_type == "good"]
    test_samples = list_samples(args.data_root, category, "test")
    if args.max_test_per_type is not None:
        limited = []
        for defect_type in sorted({s.defect_type for s in test_samples}):
            limited.extend([s for s in test_samples if s.defect_type == defect_type][: args.max_test_per_type])
        test_samples = limited
    train = [load_real_sample(s, args, cache_dir, rgb_extractor, payload_cache, state_cache) for s in train_good]
    test = [load_real_sample(s, args, cache_dir, rgb_extractor, payload_cache, state_cache) for s in test_samples]
    if not train:
        raise ValueError(f"No train/good samples found for category={category}")
    if not test:
        raise ValueError(f"No test samples found for category={category}")
    return category, train, test


def select_support(train_good: list[LoadedSample], k_shot: int, seed: int) -> list[LoadedSample]:
    if len(train_good) < k_shot:
        raise ValueError(f"Only {len(train_good)} train/good samples are available, cannot sample k={k_shot}.")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(train_good), size=k_shot, replace=False)
    return [train_good[int(i)] for i in indices]


def concatenate_features(samples: list[LoadedSample], key: str) -> np.ndarray:
    return np.concatenate([getattr(s, key) for s in samples], axis=0).astype(np.float32)


def concatenate_vectors(samples: list[LoadedSample], key: str) -> np.ndarray:
    return np.concatenate([getattr(s, key).reshape(-1) for s in samples], axis=0)


def concatenate_states(samples: list[LoadedSample]) -> dict[str, np.ndarray]:
    return {name: np.concatenate([s.states[name].reshape(-1) for s in samples], axis=0).astype(np.float32) for name in STATE_NAMES}


def build_memory_mask(samples: list[LoadedSample], use_valid_patch_filter: bool) -> np.ndarray:
    mask = np.ones(sum(s.valid_mask.size for s in samples), dtype=bool)
    if use_valid_patch_filter:
        valid = concatenate_vectors(samples, "valid_mask").astype(bool)
        normal = concatenate_vectors(samples, "patch_gt").astype(np.uint8) == 0
        mask = valid & normal
        if not mask.any():
            mask = np.ones_like(mask, dtype=bool)
    return mask


def compute_branch_residuals(
    *,
    support: list[LoadedSample],
    queries: list[LoadedSample],
    args: argparse.Namespace,
    query_geo_for_cross: np.ndarray | None = None,
) -> dict[str, Any]:
    support_rgb = concatenate_features(support, "rgb_feat")
    support_geo = concatenate_features(support, "geo_feat")
    query_rgb = concatenate_features(queries, "rgb_feat")
    query_geo = concatenate_features(queries, "geo_feat")
    memory_mask = build_memory_mask(support, args.use_valid_patch_filter)

    mem_rgb_raw = support_rgb[memory_mask]
    mem_geo_raw = support_geo[memory_mask]
    rgb_mean, rgb_std = standardize_fit(mem_rgb_raw)
    geo_mean, geo_std = standardize_fit(mem_geo_raw)
    mem_rgb = standardize(mem_rgb_raw, rgb_mean, rgb_std)
    mem_geo = standardize(mem_geo_raw, geo_mean, geo_std)
    query_rgb_z = standardize(query_rgb, rgb_mean, rgb_std)
    query_geo_z = standardize(query_geo, geo_mean, geo_std)
    query_geo_cross = query_geo if query_geo_for_cross is None else query_geo_for_cross.astype(np.float32, copy=False)
    if query_geo_cross.shape != query_geo.shape:
        raise ValueError(f"query_geo_for_cross shape {query_geo_cross.shape} does not match query_geo shape {query_geo.shape}")
    query_geo_cross_z = standardize(query_geo_cross, geo_mean, geo_std)
    support_rgb_z_all = standardize(support_rgb, rgb_mean, rgb_std)
    support_geo_z_all = standardize(support_geo, geo_mean, geo_std)

    support_bins = np.empty((0, 0), dtype=np.int64)
    query_bins = np.empty((0, 0), dtype=np.int64)
    if (
        args.use_state_memory
        or args.use_state_normalization
        or args.use_residual_deviation_adapter
        or args.use_surface_reliability_routing
    ):
        support_states = concatenate_states(support)
        query_states = concatenate_states(queries)
        support_bins_all, edges = assign_state_bins(support_states, args.state_bins)
        query_bins, _ = assign_state_bins(query_states, args.state_bins, edges)
        support_bins = support_bins_all[memory_mask]

    global_rgb_nn = NearestMemory(mem_rgb, args.distance_device, args.distance_batch_size)
    global_geo_nn = NearestMemory(mem_geo, args.distance_device, args.distance_batch_size)
    if args.use_state_memory:
        geo_dist = query_state_memory(
            mem_geo,
            query_geo_z,
            support_bins,
            query_bins,
            args.state_neighbor_radius,
            args.min_state_bin_patches,
            args.distance_device,
            args.distance_batch_size,
        )
    else:
        geo_dist = query_global(global_geo_nn, query_geo_z)

    if args.use_texture_prototypes:
        ref_groups, query_groups = fit_texture_prototype_groups(
            mem_rgb,
            query_rgb_z,
            args.texture_prototypes,
            args.min_texture_prototype_patches,
            args.seed,
        )
        rgb_dist = query_grouped_memory(
            mem_rgb,
            query_rgb_z,
            ref_groups,
            query_groups,
            args.min_texture_prototype_patches,
            args.distance_device,
            args.distance_batch_size,
        )
    elif args.use_state_memory:
        rgb_dist = query_state_memory(
            mem_rgb,
            query_rgb_z,
            support_bins,
            query_bins,
            args.state_neighbor_radius,
            args.min_state_bin_patches,
            args.distance_device,
            args.distance_batch_size,
        )
    else:
        rgb_dist = query_global(global_rgb_nn, query_rgb_z)

    rgb_dist_raw = rgb_dist.copy()
    geo_dist_raw = geo_dist.copy()
    rgb_reliability = np.ones_like(rgb_dist, dtype=np.float32)
    geo_reliability = np.ones_like(geo_dist, dtype=np.float32)

    def apply_deviation_or_routing(query_dist: np.ndarray, support_residual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        adapter = ResidualDeviationAdapter.fit(
            support_residual,
            support_bins,
            args.state_neighbor_radius,
            args.min_state_bin_patches,
        )
        adjusted, reliability = adapter.transform(query_dist, query_bins)
        if args.use_residual_deviation_adapter:
            return adjusted.astype(np.float32), reliability.astype(np.float32)
        return (query_dist * reliability).astype(np.float32), reliability.astype(np.float32)

    if args.use_residual_deviation_adapter or args.use_surface_reliability_routing:
        support_rgb_residual = self_nearest_residuals(mem_rgb, args.distance_device, args.distance_batch_size)
        support_geo_residual = self_nearest_residuals(mem_geo, args.distance_device, args.distance_batch_size)
        rgb_dist, rgb_reliability = apply_deviation_or_routing(rgb_dist, support_rgb_residual)
        geo_dist, geo_reliability = apply_deviation_or_routing(geo_dist, support_geo_residual)
    elif args.use_state_normalization:
        support_rgb_residual = self_nearest_residuals(mem_rgb, args.distance_device, args.distance_batch_size)
        support_geo_residual = self_nearest_residuals(mem_geo, args.distance_device, args.distance_batch_size)
        rgb_dist = state_normalize_residual(
            rgb_dist,
            support_rgb_residual,
            support_bins,
            query_bins,
            args.state_neighbor_radius,
            args.min_state_bin_patches,
        )
        geo_dist = state_normalize_residual(
            geo_dist,
            support_geo_residual,
            support_bins,
            query_bins,
            args.state_neighbor_radius,
            args.min_state_bin_patches,
        )

    if args.use_cross_mapping:
        cross_model = fit_cross_modal_mapping(mem_rgb, mem_geo, args.cross_mapping_ridge)
        cross_dist = cross_model.residual(query_rgb_z, query_geo_cross_z)
        support_cross = cross_model.residual(support_rgb_z_all[memory_mask], support_geo_z_all[memory_mask])
    else:
        cross_model = fit_cross_modal_projection(mem_rgb, mem_geo, args.cross_dim)
        cross_dist = cross_model.direct_residual(query_rgb_z, query_geo_cross_z)
        support_cross = cross_model.direct_residual(support_rgb_z_all[memory_mask], support_geo_z_all[memory_mask])

    cross_dist_raw = cross_dist.copy()
    cross_reliability = np.ones_like(cross_dist, dtype=np.float32)

    if args.use_residual_deviation_adapter or args.use_surface_reliability_routing:
        cross_dist, cross_reliability = apply_deviation_or_routing(cross_dist, support_cross)
    elif args.use_state_normalization:
        cross_dist = state_normalize_residual(
            cross_dist,
            support_cross,
            support_bins,
            query_bins,
            args.state_neighbor_radius,
            args.min_state_bin_patches,
        )
    elif args.use_state_memory:
        cross_scale = state_residual_scale(
            support_cross,
            support_bins,
            query_bins,
            args.state_neighbor_radius,
            args.min_state_bin_patches,
            args.scale_percentile,
        )
        cross_dist = squash_distance(cross_dist, cross_scale)

    patches_per_image = queries[0].rgb_feat.shape[0]
    n_query = len(queries)
    return {
        "R_rgb": rgb_dist.reshape(n_query, patches_per_image).astype(np.float32),
        "R_geo": geo_dist.reshape(n_query, patches_per_image).astype(np.float32),
        "R_cross": cross_dist.reshape(n_query, patches_per_image).astype(np.float32),
        "R_rgb_raw": rgb_dist_raw.reshape(n_query, patches_per_image).astype(np.float32),
        "R_geo_raw": geo_dist_raw.reshape(n_query, patches_per_image).astype(np.float32),
        "R_cross_raw": cross_dist_raw.reshape(n_query, patches_per_image).astype(np.float32),
        "W_rgb": rgb_reliability.reshape(n_query, patches_per_image).astype(np.float32),
        "W_geo": geo_reliability.reshape(n_query, patches_per_image).astype(np.float32),
        "W_cross": cross_reliability.reshape(n_query, patches_per_image).astype(np.float32),
        "memory_patches": int(mem_rgb.shape[0]),
        "support_samples": ";".join(s.sample_id for s in support),
    }


def state_residual_scale(
    support_values: np.ndarray,
    support_bins: np.ndarray,
    query_bins: np.ndarray,
    neighbor_radius: int,
    min_bin_patches: int,
    percentile: float,
) -> np.ndarray:
    global_scale = robust_scale(support_values, percentile)
    out = np.full(query_bins.shape[0], global_scale, dtype=np.float32)
    for code in np.unique(query_bins, axis=0):
        q_mask = np.all(query_bins == code[None, :], axis=1)
        if (code < 0).any():
            continue
        near = np.all((support_bins >= 0) & (np.abs(support_bins - code[None, :]) <= neighbor_radius), axis=1)
        if int(near.sum()) < min_bin_patches:
            continue
        out[q_mask] = robust_scale(support_values[near], percentile)
    return out


def grid_map(values: np.ndarray, grid: int) -> np.ndarray:
    return values.reshape(grid, grid).astype(np.float32)


def save_query_outputs(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    sample: LoadedSample,
    residuals: dict[str, np.ndarray],
    sample_index: int,
    k_shot: int,
    repeat_idx: int,
    seed: int,
) -> dict[str, Any]:
    sample_dir = run_dir / "samples" / f"{sample.defect_type}_{sample.sample_id}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    grid = args.grid
    size = (sample.rgb_image.shape[1], sample.rgb_image.shape[0])

    maps = {
        "R_rgb": grid_map(residuals["R_rgb"][sample_index], grid),
        "R_geo": grid_map(residuals["R_geo"][sample_index], grid),
        "R_cross": grid_map(residuals["R_cross"][sample_index], grid),
        "R_rgb_raw": grid_map(residuals["R_rgb_raw"][sample_index], grid),
        "R_geo_raw": grid_map(residuals["R_geo_raw"][sample_index], grid),
        "R_cross_raw": grid_map(residuals["R_cross_raw"][sample_index], grid),
        "W_rgb": grid_map(residuals["W_rgb"][sample_index], grid),
        "W_geo": grid_map(residuals["W_geo"][sample_index], grid),
        "W_cross": grid_map(residuals["W_cross"][sample_index], grid),
        "gt_mask": sample.patch_gt.reshape(grid, grid).astype(np.uint8),
        "valid_mask": sample.valid_mask.reshape(grid, grid).astype(np.uint8),
        "texture_complexity_map": grid_map(sample.states["texture_complexity"], grid),
        "curvature_map": grid_map(sample.states["curvature"], grid),
        "boundary_distance_map": grid_map(sample.states["boundary_distance"], grid),
        "point_sparsity_map": grid_map(sample.states["point_sparsity"], grid),
    }

    npz_path = sample_dir / "residual_maps.npz"
    np.savez_compressed(
        npz_path,
        **maps,
        rgb_image=sample.rgb_image,
        xyz_vis=sample.xyz_vis,
        category=sample.category,
        defect_type=sample.defect_type,
        sample_id=sample.sample_id,
        k_shot=np.array([k_shot], dtype=np.int32),
        repeat_idx=np.array([repeat_idx], dtype=np.int32),
        seed=np.array([seed], dtype=np.int32),
    )

    Image.fromarray(sample.rgb_image, mode="RGB").save(sample_dir / "rgb.png")
    Image.fromarray(sample.xyz_vis, mode="L").save(sample_dir / "xyz_depth_vis.png")
    save_patch_png(maps["gt_mask"], sample_dir / "gt_mask.png", size)
    save_patch_png(maps["valid_mask"], sample_dir / "valid_mask.png", size)
    save_patch_png(maps["R_rgb"], sample_dir / "R_rgb.png", size)
    save_patch_png(maps["R_geo"], sample_dir / "R_geo.png", size)
    save_patch_png(maps["R_cross"], sample_dir / "R_cross.png", size)

    if args.save_debug or args.use_surface_state:
        save_patch_png(maps["texture_complexity_map"], sample_dir / "texture_complexity_map.png", size)
        save_patch_png(maps["curvature_map"], sample_dir / "curvature_map.png", size)
        save_patch_png(maps["boundary_distance_map"], sample_dir / "boundary_map.png", size)
        save_patch_png(maps["point_sparsity_map"], sample_dir / "sparsity_map.png", size)
    if args.save_debug:
        save_patch_png(maps["R_rgb_raw"], sample_dir / "R_rgb_raw.png", size)
        save_patch_png(maps["R_geo_raw"], sample_dir / "R_geo_raw.png", size)
        save_patch_png(maps["R_cross_raw"], sample_dir / "R_cross_raw.png", size)
        save_patch_png(maps["W_rgb"], sample_dir / "W_rgb.png", size)
        save_patch_png(maps["W_geo"], sample_dir / "W_geo.png", size)
        save_patch_png(maps["W_cross"], sample_dir / "W_cross.png", size)
        save_debug_contact_sheet(sample_dir, sample, maps, size)

    return {
        "dataset": args.dataset,
        "category": sample.category,
        "k_shot": k_shot,
        "repeat_idx": repeat_idx,
        "seed": seed,
        "defect_type": sample.defect_type,
        "sample_id": sample.sample_id,
        "image_label": sample.image_label,
        "npz_path": str(npz_path),
        "rgb_png": str(sample_dir / "rgb.png"),
        "xyz_png": str(sample_dir / "xyz_depth_vis.png"),
    }


def save_debug_contact_sheet(sample_dir: Path, sample: LoadedSample, maps: dict[str, np.ndarray], size: tuple[int, int]) -> None:
    panels = [
        Image.fromarray(sample.rgb_image, mode="RGB").resize(size),
        Image.fromarray(sample.xyz_vis, mode="L").convert("RGB").resize(size),
    ]
    for key in (
        "gt_mask",
        "valid_mask",
        "R_rgb",
        "R_geo",
        "R_cross",
        "W_rgb",
        "W_geo",
        "W_cross",
        "texture_complexity_map",
        "curvature_map",
        "boundary_distance_map",
        "point_sparsity_map",
    ):
        panel = Image.fromarray(normalize_to_uint8(maps[key]), mode="L").resize(size, Image.Resampling.NEAREST).convert("RGB")
        panels.append(panel)
    sheet = Image.new("RGB", (size[0] * len(panels), size[1]), color=(255, 255, 255))
    for idx, panel in enumerate(panels):
        sheet.paste(panel, (idx * size[0], 0))
    sheet.save(sample_dir / "debug_contact_sheet.png")


def run_category(
    *,
    args: argparse.Namespace,
    category: str,
    train_good: list[LoadedSample],
    queries: list[LoadedSample],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metric_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    image_labels = np.asarray([s.image_label for s in queries], dtype=np.uint8)
    patch_gt = np.stack([s.patch_gt.reshape(args.grid, args.grid) for s in queries], axis=0).astype(np.uint8)
    base_valid_masks = np.stack([s.valid_mask.reshape(args.grid, args.grid) for s in queries], axis=0).astype(bool)
    eval_valid = base_valid_masks if args.use_valid_patch_filter else np.ones_like(base_valid_masks, dtype=bool)

    for k_shot in args.k_shots:
        for repeat_idx in range(args.repeats):
            run_seed = args.seed + repeat_idx
            support = select_support(train_good, k_shot, run_seed)
            run_dir = args.output_dir / category / f"k{k_shot}" / f"repeat_{repeat_idx:02d}_seed_{run_seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            residuals = compute_branch_residuals(support=support, queries=queries, args=args)

            for idx, sample in enumerate(queries):
                row = save_query_outputs(
                    args=args,
                    run_dir=run_dir,
                    sample=sample,
                    residuals=residuals,
                    sample_index=idx,
                    k_shot=k_shot,
                    repeat_idx=repeat_idx,
                    seed=run_seed,
                )
                row.update(
                    {
                        "support_samples": residuals["support_samples"],
                        "memory_patches": residuals["memory_patches"],
                        "R_rgb_topk": image_score_from_map(residuals["R_rgb"][idx], eval_valid[idx].reshape(-1), args.image_topk_ratio),
                        "R_geo_topk": image_score_from_map(residuals["R_geo"][idx], eval_valid[idx].reshape(-1), args.image_topk_ratio),
                        "R_cross_topk": image_score_from_map(residuals["R_cross"][idx], eval_valid[idx].reshape(-1), args.image_topk_ratio),
                        "W_rgb_mean": float(np.nanmean(residuals["W_rgb"][idx])),
                        "W_geo_mean": float(np.nanmean(residuals["W_geo"][idx])),
                        "W_cross_mean": float(np.nanmean(residuals["W_cross"][idx])),
                    }
                )
                manifest_rows.append(row)

            for branch, key in BRANCH_ARRAYS.items():
                maps = residuals[key].reshape(len(queries), args.grid, args.grid)
                metrics = metric_pack(image_labels, maps, patch_gt, eval_valid, args.image_topk_ratio)
                metric_rows.append(
                    {
                        "dataset": args.dataset,
                        "category": category,
                        "k_shot": k_shot,
                        "repeat_idx": repeat_idx,
                        "seed": run_seed,
                        "branch": branch,
                        "test_images": len(queries),
                        "memory_patches": residuals["memory_patches"],
                        "support_samples": residuals["support_samples"],
                        "rgb_feature": args.rgb_feature,
                        "dinov2_layers": "-".join(map(str, args.dinov2_layers)) if args.dinov2_layers else "",
                        "dinov2_layer_fusion": args.dinov2_layer_fusion if args.dinov2_layers else "",
                        "use_valid_patch_filter": int(args.use_valid_patch_filter),
                        "use_surface_state": int(args.use_surface_state),
                        "use_state_memory": int(args.use_state_memory),
                        "use_state_normalization": int(args.use_state_normalization),
                        "use_enhanced_geometry_feature": int(args.use_enhanced_geometry_feature),
                        "use_texture_prototypes": int(args.use_texture_prototypes),
                        "use_cross_mapping": int(args.use_cross_mapping),
                        "geo_adapter": active_geo_adapter(args),
                        "use_rgb_texture_adapter": int(args.use_rgb_texture_adapter),
                        "use_residual_deviation_adapter": int(args.use_residual_deviation_adapter),
                        "use_surface_reliability_routing": int(args.use_surface_reliability_routing),
                        **metrics,
                    }
                )
    return metric_rows, manifest_rows


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return f if math.isfinite(f) else None
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run few-shot RGB-3D residual disentanglement.")
    parser.add_argument("--dataset", choices=["mvtec3d", "synthetic"], default="mvtec3d")
    parser.add_argument(
        "--data_root",
        "--data-root",
        dest="data_root",
        type=Path,
        default=Path(r"D:\LAAAAAB\LAB-Paper\Paper-2\data\mvtec_3d\mvtec_3d_anomaly_detection"),
    )
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--max_categories", "--max-categories", dest="max_categories", type=int, default=None)
    parser.add_argument("--k_shots", "--k-shots", dest="k_shots", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument(
        "--rgb_feature",
        "--rgb-feature",
        dest="rgb_feature",
        choices=["handcrafted", "dinov2", "dinov3"],
        default="handcrafted",
    )
    parser.add_argument("--dinov2_model", "--dinov2-model", dest="dinov2_model", default="facebook/dinov2-small")
    parser.add_argument("--dinov2_image_size", "--dinov2-image-size", dest="dinov2_image_size", type=int, default=224)
    parser.add_argument(
        "--dinov2_layers",
        "--dinov2-layers",
        dest="dinov2_layers",
        nargs="+",
        type=int,
        default=None,
        help="Use true multi-layer DINOv2 hidden states, e.g. --dinov2_layers 6 9 12. Omit for the original final-layer DINOv2 path.",
    )
    parser.add_argument(
        "--dinov2_layer_fusion",
        "--dinov2-layer-fusion",
        dest="dinov2_layer_fusion",
        choices=["concat", "mean"],
        default="concat",
    )
    parser.add_argument("--dinov3_model", "--dinov3-model", dest="dinov3_model", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    parser.add_argument("--dinov3_image_size", "--dinov3-image-size", dest="dinov3_image_size", type=int, default=224)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--distance_device", "--distance-device", dest="distance_device", choices=["auto", "cuda", "cpu", "numpy"], default="auto")
    parser.add_argument("--distance_batch_size", "--distance-batch-size", dest="distance_batch_size", type=int, default=4096)
    parser.add_argument("--cache_dir", "--cache-dir", dest="cache_dir", type=Path, default=None)
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", type=Path, default=Path("outputs/residual_disentanglement"))
    parser.add_argument("--max_test_per_type", "--max-test-per-type", dest="max_test_per_type", type=int, default=None)
    parser.add_argument("--image_topk_ratio", "--image-topk-ratio", dest="image_topk_ratio", type=float, default=0.05)
    parser.add_argument("--scale_percentile", "--scale-percentile", dest="scale_percentile", type=float, default=95.0)
    parser.add_argument("--cross_dim", "--cross-dim", dest="cross_dim", type=int, default=32)
    parser.add_argument("--cross_mapping_ridge", "--cross-mapping-ridge", dest="cross_mapping_ridge", type=float, default=1e-3)
    parser.add_argument("--min_valid_patch_ratio", "--min-valid-patch-ratio", dest="min_valid_patch_ratio", type=float, default=0.25)
    parser.add_argument("--state_bins", "--state-bins", dest="state_bins", type=int, default=5)
    parser.add_argument("--state_neighbor_radius", "--state-neighbor-radius", dest="state_neighbor_radius", type=int, default=1)
    parser.add_argument("--min_state_bin_patches", "--min-state-bin-patches", dest="min_state_bin_patches", type=int, default=4)
    parser.add_argument("--texture_prototypes", "--texture-prototypes", dest="texture_prototypes", type=int, default=8)
    parser.add_argument("--min_texture_prototype_patches", "--min-texture-prototype-patches", dest="min_texture_prototype_patches", type=int, default=4)
    parser.add_argument("--use_valid_patch_filter", action="store_true")
    parser.add_argument("--use_surface_state", action="store_true")
    parser.add_argument("--use_state_memory", action="store_true")
    parser.add_argument("--use_state_normalization", action="store_true")
    parser.add_argument("--use_enhanced_geometry_feature", action="store_true")
    parser.add_argument("--geo_adapter", "--geo-adapter", dest="geo_adapter", choices=["none", "enhanced", "surface"], default="none")
    parser.add_argument("--use_rgb_texture_adapter", action="store_true")
    parser.add_argument("--use_residual_deviation_adapter", action="store_true")
    parser.add_argument("--use_surface_reliability_routing", action="store_true")
    parser.add_argument("--use_texture_prototypes", action="store_true")
    parser.add_argument("--use_cross_mapping", action="store_true")
    parser.add_argument("--save_debug", action="store_true")
    parser.add_argument("--smoke_test", "--smoke-test", dest="smoke_test", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.smoke_test:
        args.dataset = "synthetic"
        args.output_dir = args.output_dir if args.output_dir != Path("outputs/residual_disentanglement") else Path("outputs/residual_disentanglement_smoke")
        args.distance_device = "numpy"
        args.max_test_per_type = None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or (args.output_dir / "feature_cache")

    rgb_extractor = None
    if args.rgb_feature == "dinov2" and args.dataset != "synthetic":
        if args.dinov2_layers:
            layer_text = ",".join(map(str, args.dinov2_layers))
            print(
                f"[setup] loading {args.dinov2_model} multi-layer DINOv2 layers={layer_text} "
                f"fusion={args.dinov2_layer_fusion} on device={args.device}"
            )
            rgb_extractor = DINOv2MultiLayerRGBExtractor(
                args.dinov2_model,
                args.dinov2_image_size,
                args.device,
                args.dinov2_layers,
                args.dinov2_layer_fusion,
            )
        else:
            print(f"[setup] loading {args.dinov2_model} on device={args.device}")
            rgb_extractor = DINOv2RGBExtractor(args.dinov2_model, args.dinov2_image_size, args.device)
    elif args.rgb_feature == "dinov3" and args.dataset != "synthetic":
        print(f"[setup] loading {args.dinov3_model} on device={args.device}")
        rgb_extractor = DINOv3RGBExtractor(args.dinov3_model, args.dinov3_image_size, args.device)

    payload_cache: dict[str, dict[str, np.ndarray]] = {}
    state_cache: dict[str, dict[str, np.ndarray]] = {}
    all_metrics: list[dict[str, Any]] = []
    all_manifest: list[dict[str, Any]] = []

    if args.dataset == "synthetic":
        categories = ["synthetic"]
    else:
        categories = args.categories or discover_mvtec3d_categories(args.data_root)
        if args.max_categories is not None:
            categories = categories[: args.max_categories]

    for category in categories:
        if args.dataset == "synthetic":
            loaded_category, train_good, queries = make_synthetic_category(args)
        else:
            loaded_category, train_good, queries = load_real_category(
                args,
                category,
                cache_dir,
                rgb_extractor,
                payload_cache,
                state_cache,
            )
        print(
            f"[run] category={loaded_category} train_good={len(train_good)} "
            f"queries={len(queries)} k={args.k_shots} repeats={args.repeats}"
        )
        metrics, manifest = run_category(args=args, category=loaded_category, train_good=train_good, queries=queries)
        all_metrics.extend(metrics)
        all_manifest.extend(manifest)

    write_csv(args.output_dir / "residual_branch_metrics.csv", all_metrics)
    write_csv(args.output_dir / "residual_samples.csv", all_manifest)
    config = {key: json_ready(value) for key, value in vars(args).items()}
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.output_dir / 'residual_branch_metrics.csv'}")
    print(f"[done] wrote {args.output_dir / 'residual_samples.csv'}")


if __name__ == "__main__":
    main()


