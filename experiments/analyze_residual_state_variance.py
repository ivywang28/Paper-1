from __future__ import annotations

"""
Analyze whether normal RGB/3D residuals are heteroscedastic across surface states.

Full MVTec 3D-AD example:
python experiments/analyze_residual_state_variance.py \
  --dataset mvtec3d \
  --data_root D:\LAAAAAB\LAB-Paper\Paper-2\data\mvtec_3d\mvtec_3d_anomaly_detection \
  --k_shots 1 2 4 8 16 \
  --repeats 20 \
  --output_dir outputs/residual_state_analysis

PowerShell one-line example:
python experiments/analyze_residual_state_variance.py --dataset mvtec3d --k_shots 1 2 4 8 16 --repeats 20 --output_dir outputs/residual_state_analysis

PowerShell multi-line example:
python experiments/analyze_residual_state_variance.py `
  --dataset mvtec3d `
  --k_shots 1 2 4 8 16 `
  --repeats 20 `
  --output_dir outputs/residual_state_analysis

Fast startup check:
python experiments/analyze_residual_state_variance.py \
  --smoke_test \
  --k_shots 1 2 4 8 16 \
  --repeats 2 \
  --output_dir outputs/residual_state_analysis_smoke
"""

import argparse
import csv
import json
import math
import os
import platform
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings("ignore", message="Could not find the number of physical cores.*")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

from region_residual_probe import (
    DINOv2RGBExtractor,
    NearestMemory,
    block_view,
    fit_region_memory,
    list_samples,
    load_or_extract,
    patch_positions,
    query_global,
    query_region,
    read_xyz_tiff,
    standardize,
    standardize_fit,
)

try:
    from support_calibrated_link import (
        explainability_from_distance,
        image_patch_quality,
        region_self_nearest_distances,
        reliability_gate,
        robust_scale,
        self_nearest_distances,
        soft_gate,
        squash_distance,
    )

    HAS_SUPPORT_CALIBRATION = True
    SUPPORT_CALIBRATION_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - only used when optional module breaks.
    HAS_SUPPORT_CALIBRATION = False
    SUPPORT_CALIBRATION_IMPORT_ERROR = repr(exc)


GEOMETRY_STATE_METRICS = ["curvature", "boundary_proximity", "point_sparsity"]
RGB_STATE_METRICS = ["rgb_texture_strength"]
STATE_METRICS = GEOMETRY_STATE_METRICS + RGB_STATE_METRICS
RESIDUAL_TYPES = ["rgb", "3d", "cross_modal"]
KSHOT_COLORS = {
    1: "#25345D",
    2: "#4C5F94",
    4: "#7B8CC2",
    8: "#C99AAE",
    16: "#D45C6F",
}
RESIDUAL_COLORS = {
    "rgb": "#25345D",
    "3d": "#C56A40",
    "cross_modal": "#5E8C61",
}


def apply_intro_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def save_publication_figure(fig: plt.Figure, out_path: Path, dpi: int = 600) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    for suffix in [".svg", ".pdf", ".tiff"]:
        fig.savefig(out_path.with_suffix(suffix), dpi=dpi, bbox_inches="tight", facecolor="white")


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.18,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#272727",
    )


@dataclass
class CategoryArrays:
    category: str
    train_rgb: np.ndarray
    train_geo: np.ndarray
    train_rgb_reliability: np.ndarray
    train_geo_reliability: np.ndarray
    train_ids: list[str]
    target_rgb: np.ndarray
    target_geo: np.ndarray
    target_patch_gt: np.ndarray
    target_rgb_reliability: np.ndarray
    target_geo_reliability: np.ndarray
    target_states: dict[str, np.ndarray]
    target_ids: list[str]

    @property
    def patches_per_image(self) -> int:
        return int(self.train_rgb.shape[1])

    @property
    def normal_mask(self) -> np.ndarray:
        return self.target_patch_gt.reshape(-1) == 0


def local_robust_scale(values: np.ndarray, percentile: float = 95.0) -> float:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return 1.0
    return max(float(np.percentile(vals, percentile)), 1e-6)


def local_squash_distance(distance: np.ndarray, scale: float) -> np.ndarray:
    scale = max(float(scale), 1e-6)
    distance = np.maximum(distance.astype(np.float32, copy=False), 0.0)
    return (distance / (distance + scale)).astype(np.float32)


def finite_mad(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    med = np.median(values)
    return float(np.median(np.abs(values - med)))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_ready(v) for v in value]
    if isinstance(value, tuple):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def block_nanmean(values: np.ndarray, grid: int) -> np.ndarray:
    blocks = block_view(values[..., None], grid)[..., 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        out = np.nanmean(blocks, axis=(2, 3))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1).astype(np.float32)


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
    curvature = np.abs(gxx + gyy).astype(np.float32)
    curvature = np.where(valid, curvature, np.nan)

    valid_f = valid.astype(np.float32)
    boundary = np.zeros_like(valid_f, dtype=np.float32)
    boundary[:-1, :] += valid_f[:-1, :] != valid_f[1:, :]
    boundary[1:, :] += valid_f[1:, :] != valid_f[:-1, :]
    boundary[:, :-1] += valid_f[:, :-1] != valid_f[:, 1:]
    boundary[:, 1:] += valid_f[:, 1:] != valid_f[:, :-1]
    boundary = np.clip(boundary, 0.0, 1.0)

    valid_blocks = block_view(valid_f[..., None], grid)[..., 0]
    point_sparsity = 1.0 - valid_blocks.mean(axis=(2, 3))

    return {
        "curvature": block_nanmean(curvature, grid),
        "boundary_proximity": block_nanmean(boundary, grid),
        "point_sparsity": point_sparsity.reshape(-1).astype(np.float32),
    }


def surface_state_for_sample(sample: Any, grid: int, cache: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    key = str(sample.xyz_path)
    if key not in cache:
        cache[key] = surface_state_from_xyz(read_xyz_tiff(sample.xyz_path), grid)
    return cache[key]


def rgb_state_from_image(rgb: np.ndarray, grid: int) -> dict[str, np.ndarray]:
    rgb = rgb.astype(np.float32) / 255.0
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gy, gx = np.gradient(gray)
    texture = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    blocks = block_view(texture[..., None], grid)[..., 0]
    return {
        "rgb_texture_strength": blocks.mean(axis=(2, 3)).reshape(-1).astype(np.float32),
    }


def rgb_state_for_sample(sample: Any, grid: int, cache: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    key = str(sample.rgb_path)
    if key not in cache:
        rgb = np.array(Image.open(sample.rgb_path).convert("RGB"))
        cache[key] = rgb_state_from_image(rgb, grid)
    return cache[key]


def make_bin_edges(values: np.ndarray, num_bins: int) -> np.ndarray:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float32)
    lo = float(vals.min())
    hi = float(vals.max())
    if not math.isfinite(lo) or not math.isfinite(hi) or abs(hi - lo) < 1e-12:
        eps = max(abs(lo), 1.0) * 1e-6
        return np.linspace(lo - eps, hi + eps, num_bins + 1, dtype=np.float32)

    edges = np.quantile(vals, np.linspace(0.0, 1.0, num_bins + 1)).astype(np.float64)
    eps = max(abs(hi - lo), 1.0) * 1e-9
    for idx in range(1, len(edges)):
        if edges[idx] <= edges[idx - 1]:
            edges[idx] = edges[idx - 1] + eps
    edges[0] = min(edges[0], lo)
    edges[-1] = max(edges[-1], hi)
    return edges.astype(np.float32)


def assign_bins(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    bins = np.digitize(values, edges[1:-1], right=False)
    bins = np.clip(bins, 0, len(edges) - 2)
    bins[~np.isfinite(values)] = -1
    return bins.astype(np.int64)


def stats_for_bins(
    *,
    dataset: str,
    category: str,
    shot: int,
    repeat_idx: int,
    seed: int,
    grid: int,
    stage: str,
    residuals: dict[str, np.ndarray],
    states: dict[str, np.ndarray],
    normal_mask: np.ndarray,
    bin_edges: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for state_name in STATE_METRICS:
        edges = bin_edges[state_name]
        bin_ids = assign_bins(states[state_name], edges)
        for residual_type in RESIDUAL_TYPES:
            residual = residuals[residual_type]
            for bin_index in range(len(edges) - 1):
                mask = normal_mask & (bin_ids == bin_index) & np.isfinite(residual)
                vals = residual[mask]
                if vals.size:
                    mean = float(vals.mean())
                    std = float(vals.std(ddof=0))
                    variance = float(vals.var(ddof=0))
                    mad = finite_mad(vals)
                else:
                    mean = std = variance = mad = float("nan")
                rows.append(
                    {
                        "dataset": dataset,
                        "category": category,
                        "k_shot": shot,
                        "repeat_idx": repeat_idx,
                        "seed": seed,
                        "grid": grid,
                        "stage": stage,
                        "state_metric": state_name,
                        "bin_index": bin_index,
                        "bin_label": f"bin_{bin_index + 1}_low_to_high",
                        "bin_min": float(edges[bin_index]),
                        "bin_max": float(edges[bin_index + 1]),
                        "residual_type": residual_type,
                        "n_patches": int(vals.size),
                        "mean": mean,
                        "std": std,
                        "variance": variance,
                        "mad": mad,
                    }
                )
    return rows


def fit_raw_residuals(
    ref_rgb: np.ndarray,
    ref_geo: np.ndarray,
    target_rgb: np.ndarray,
    target_geo: np.ndarray,
    distance_device: str,
    distance_batch_size: int,
    scale_percentile: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rgb_mean, rgb_std = standardize_fit(ref_rgb)
    geo_mean, geo_std = standardize_fit(ref_geo)
    ref_rgb_z = standardize(ref_rgb, rgb_mean, rgb_std)
    ref_geo_z = standardize(ref_geo, geo_mean, geo_std)
    target_rgb_z = standardize(target_rgb, rgb_mean, rgb_std)
    target_geo_z = standardize(target_geo, geo_mean, geo_std)

    rgb_nn = NearestMemory(ref_rgb_z, distance_device, distance_batch_size)
    geo_nn = NearestMemory(ref_geo_z, distance_device, distance_batch_size)
    rgb_dist = query_global(rgb_nn, target_rgb_z)
    geo_dist = query_global(geo_nn, target_geo_z)

    support_rgb_dist = self_nearest_distances(ref_rgb_z, distance_batch_size) if HAS_SUPPORT_CALIBRATION else rgb_dist
    support_geo_dist = self_nearest_distances(ref_geo_z, distance_batch_size) if HAS_SUPPORT_CALIBRATION else geo_dist
    rgb_scale = local_robust_scale(support_rgb_dist, scale_percentile)
    geo_scale = local_robust_scale(support_geo_dist, scale_percentile)
    cross_modal = np.abs(local_squash_distance(rgb_dist, rgb_scale) - local_squash_distance(geo_dist, geo_scale))

    raw = {
        "rgb": rgb_dist.astype(np.float32),
        "3d": geo_dist.astype(np.float32),
        "cross_modal": cross_modal.astype(np.float32),
    }
    standardized = {
        "ref_rgb_z": ref_rgb_z,
        "ref_geo_z": ref_geo_z,
        "target_rgb_z": target_rgb_z,
        "target_geo_z": target_geo_z,
        "rgb_dist": rgb_dist,
        "geo_dist": geo_dist,
        "support_rgb_dist": support_rgb_dist,
        "support_geo_dist": support_geo_dist,
    }
    return raw, standardized


def fit_calibrated_residuals(
    *,
    args: argparse.Namespace,
    grid: int,
    ref_rgb_z: np.ndarray,
    ref_geo_z: np.ndarray,
    target_rgb_z: np.ndarray,
    target_geo_z: np.ndarray,
    rgb_dist: np.ndarray,
    geo_dist: np.ndarray,
    support_rgb_dist: np.ndarray,
    support_geo_dist: np.ndarray,
    ref_rgb_reliability: np.ndarray,
    ref_geo_reliability: np.ndarray,
    target_rgb_reliability: np.ndarray,
    target_geo_reliability: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray]:
    if not HAS_SUPPORT_CALIBRATION:
        return {}

    patches_per_image = grid * grid
    ref_images = max(1, ref_rgb_z.shape[0] // patches_per_image)
    target_images = max(1, target_rgb_z.shape[0] // patches_per_image)
    pos_ref = np.tile(patch_positions(grid), (ref_images, 1))
    pos_target = np.tile(patch_positions(grid), (target_images, 1))

    n_regions = min(args.k_regions, max(2, ref_rgb_z.shape[0] // 8))
    n_regions = max(1, min(n_regions, ref_rgb_z.shape[0]))
    if n_regions == 1:
        ref_assign = np.zeros(ref_rgb_z.shape[0], dtype=np.int64)
        assignments = np.zeros((target_rgb_z.shape[0], 1), dtype=np.int64)
    else:
        region_source = np.concatenate([ref_rgb_z, ref_geo_z, pos_ref * args.position_weight], axis=1)
        kmeans = KMeans(n_clusters=n_regions, random_state=seed, n_init=1)
        ref_assign = kmeans.fit_predict(region_source)
        region_x = np.concatenate([target_rgb_z, target_geo_z, pos_target * args.position_weight], axis=1)
        region_dist = kmeans.transform(region_x)
        top_regions = max(1, min(args.top_regions, n_regions))
        assignments = np.argsort(region_dist, axis=1)[:, :top_regions]

    global_rgb_nn = NearestMemory(ref_rgb_z, args.distance_device, args.distance_batch_size)
    global_geo_nn = NearestMemory(ref_geo_z, args.distance_device, args.distance_batch_size)
    region_memory = fit_region_memory(
        ref_rgb_z,
        ref_geo_z,
        ref_assign,
        n_regions,
        False,
        1.0,
        1.0,
        args.distance_device,
        args.distance_batch_size,
    )
    rgb_region_dist = query_region(region_memory["rgb_nns"], assignments, target_rgb_z, global_rgb_nn)
    geo_region_dist = query_region(region_memory["geo_nns"], assignments, target_geo_z, global_geo_nn)
    support_rgb_region_dist = region_self_nearest_distances(
        ref_rgb_z,
        ref_assign,
        n_regions,
        support_rgb_dist,
        args.distance_batch_size,
    )
    support_geo_region_dist = region_self_nearest_distances(
        ref_geo_z,
        ref_assign,
        n_regions,
        support_geo_dist,
        args.distance_batch_size,
    )

    rgb_scale = robust_scale(support_rgb_dist, args.scale_percentile)
    geo_scale = robust_scale(support_geo_dist, args.scale_percentile)
    rgb_region_scale = robust_scale(support_rgb_region_dist, args.scale_percentile)
    geo_region_scale = robust_scale(support_geo_region_dist, args.scale_percentile)

    e_app = squash_distance(rgb_dist, rgb_scale)
    e_geo = squash_distance(geo_dist, geo_scale)
    e_xmod = np.abs(e_app - e_geo).astype(np.float32)
    x_app = explainability_from_distance(rgb_region_dist, rgb_region_scale)
    x_geo = explainability_from_distance(geo_region_dist, geo_region_scale)
    u_app = 1.0 - x_app
    u_geo = 1.0 - x_geo
    u_joint = np.maximum(u_app, u_geo)
    u_app_gate = soft_gate(u_app, args.unexplainedness_power, args.unexplainedness_floor)
    u_geo_gate = soft_gate(u_geo, args.unexplainedness_power, args.unexplainedness_floor)
    u_joint_gate = soft_gate(u_joint, args.unexplainedness_power, args.unexplainedness_floor)

    region_counts = np.bincount(ref_assign, minlength=n_regions).astype(np.float32)
    max_region_count = max(float(region_counts.max()), 1.0)
    region_reliability = (region_counts[assignments].max(axis=1) / max_region_count).astype(np.float32)
    ref_region_reliability = (region_counts[ref_assign] / max_region_count).astype(np.float32)

    r_app = reliability_gate(
        np.clip(target_rgb_reliability * region_reliability, 0.0, 1.0),
        args.reliability_power,
        args.reliability_floor,
    )
    r_geo = reliability_gate(
        np.clip(target_geo_reliability * region_reliability, 0.0, 1.0),
        args.reliability_power,
        args.reliability_floor,
    )
    r_xmod = reliability_gate(
        np.minimum(
            np.clip(target_rgb_reliability * region_reliability, 0.0, 1.0),
            np.clip(target_geo_reliability * region_reliability, 0.0, 1.0),
        ),
        args.reliability_power,
        args.reliability_floor,
    )

    ref_e_app = squash_distance(support_rgb_dist, rgb_scale)
    ref_e_geo = squash_distance(support_geo_dist, geo_scale)
    ref_e_xmod = np.abs(ref_e_app - ref_e_geo).astype(np.float32)
    ref_x_app = explainability_from_distance(support_rgb_region_dist, rgb_region_scale)
    ref_x_geo = explainability_from_distance(support_geo_region_dist, geo_region_scale)
    ref_u_app_gate = soft_gate(1.0 - ref_x_app, args.unexplainedness_power, args.unexplainedness_floor)
    ref_u_geo_gate = soft_gate(1.0 - ref_x_geo, args.unexplainedness_power, args.unexplainedness_floor)
    ref_u_joint_gate = soft_gate(
        np.maximum(1.0 - ref_x_app, 1.0 - ref_x_geo),
        args.unexplainedness_power,
        args.unexplainedness_floor,
    )
    ref_r_app = reliability_gate(
        np.clip(ref_rgb_reliability * ref_region_reliability, 0.0, 1.0),
        args.reliability_power,
        args.reliability_floor,
    )
    ref_r_geo = reliability_gate(
        np.clip(ref_geo_reliability * ref_region_reliability, 0.0, 1.0),
        args.reliability_power,
        args.reliability_floor,
    )
    ref_r_xmod = reliability_gate(
        np.minimum(
            np.clip(ref_rgb_reliability * ref_region_reliability, 0.0, 1.0),
            np.clip(ref_geo_reliability * ref_region_reliability, 0.0, 1.0),
        ),
        args.reliability_power,
        args.reliability_floor,
    )

    score_app = e_app * u_app_gate * r_app
    score_geo = e_geo * u_geo_gate * r_geo
    score_xmod = e_xmod * u_joint_gate * r_xmod
    ref_score_app = ref_e_app * ref_u_app_gate * ref_r_app
    ref_score_geo = ref_e_geo * ref_u_geo_gate * ref_r_geo
    ref_score_xmod = ref_e_xmod * ref_u_joint_gate * ref_r_xmod

    return {
        "rgb": squash_distance(score_app, robust_scale(ref_score_app, args.normal_score_percentile)).astype(np.float32),
        "3d": squash_distance(score_geo, robust_scale(ref_score_geo, args.normal_score_percentile)).astype(np.float32),
        "cross_modal": squash_distance(
            score_xmod,
            robust_scale(ref_score_xmod, args.normal_score_percentile),
        ).astype(np.float32),
    }


def collect_distribution_values(
    distribution_values: dict[tuple[int, str, str], list[np.ndarray]],
    shot: int,
    stage: str,
    residuals: dict[str, np.ndarray],
    normal_mask: np.ndarray,
    rng: np.random.Generator,
    max_points_per_run: int,
) -> None:
    for residual_type, values in residuals.items():
        vals = values[normal_mask & np.isfinite(values)]
        if vals.size > max_points_per_run:
            vals = vals[rng.choice(vals.size, size=max_points_per_run, replace=False)]
        distribution_values.setdefault((shot, residual_type, stage), []).append(vals.astype(np.float32))


def analyze_one_repeat(
    *,
    args: argparse.Namespace,
    dataset: str,
    category_data: CategoryArrays,
    shot: int,
    repeat_idx: int,
    seed: int,
    ref_indices: np.ndarray,
    bin_edges: dict[str, np.ndarray],
    distribution_values: dict[tuple[int, str, str], list[np.ndarray]],
) -> list[dict[str, Any]]:
    ref_rgb = category_data.train_rgb[ref_indices].reshape(-1, category_data.train_rgb.shape[-1])
    ref_geo = category_data.train_geo[ref_indices].reshape(-1, category_data.train_geo.shape[-1])
    target_rgb = category_data.target_rgb.reshape(-1, category_data.target_rgb.shape[-1])
    target_geo = category_data.target_geo.reshape(-1, category_data.target_geo.shape[-1])
    ref_rgb_reliability = category_data.train_rgb_reliability[ref_indices].reshape(-1)
    ref_geo_reliability = category_data.train_geo_reliability[ref_indices].reshape(-1)
    target_rgb_reliability = category_data.target_rgb_reliability.reshape(-1)
    target_geo_reliability = category_data.target_geo_reliability.reshape(-1)

    raw_residuals, standardized = fit_raw_residuals(
        ref_rgb,
        ref_geo,
        target_rgb,
        target_geo,
        args.distance_device,
        args.distance_batch_size,
        args.scale_percentile,
    )
    rows = stats_for_bins(
        dataset=dataset,
        category=category_data.category,
        shot=shot,
        repeat_idx=repeat_idx,
        seed=seed,
        grid=args.grid,
        stage="raw",
        residuals=raw_residuals,
        states=category_data.target_states,
        normal_mask=category_data.normal_mask,
        bin_edges=bin_edges,
    )
    rng = np.random.default_rng(seed + 17_171)
    collect_distribution_values(
        distribution_values,
        shot,
        "raw",
        raw_residuals,
        category_data.normal_mask,
        rng,
        args.max_distribution_points_per_run,
    )

    if args.enable_calibration and HAS_SUPPORT_CALIBRATION:
        calibrated_residuals = fit_calibrated_residuals(
            args=args,
            grid=args.grid,
            ref_rgb_z=standardized["ref_rgb_z"],
            ref_geo_z=standardized["ref_geo_z"],
            target_rgb_z=standardized["target_rgb_z"],
            target_geo_z=standardized["target_geo_z"],
            rgb_dist=standardized["rgb_dist"],
            geo_dist=standardized["geo_dist"],
            support_rgb_dist=standardized["support_rgb_dist"],
            support_geo_dist=standardized["support_geo_dist"],
            ref_rgb_reliability=ref_rgb_reliability,
            ref_geo_reliability=ref_geo_reliability,
            target_rgb_reliability=target_rgb_reliability,
            target_geo_reliability=target_geo_reliability,
            seed=seed,
        )
        rows.extend(
            stats_for_bins(
                dataset=dataset,
                category=category_data.category,
                shot=shot,
                repeat_idx=repeat_idx,
                seed=seed,
                grid=args.grid,
                stage="calibrated",
                residuals=calibrated_residuals,
                states=category_data.target_states,
                normal_mask=category_data.normal_mask,
                bin_edges=bin_edges,
            )
        )
        collect_distribution_values(
            distribution_values,
            shot,
            "calibrated",
            calibrated_residuals,
            category_data.normal_mask,
            rng,
            args.max_distribution_points_per_run,
        )
    return rows


def compute_category_bin_edges(category_data: CategoryArrays, num_bins: int) -> dict[str, np.ndarray]:
    normal_mask = category_data.normal_mask
    edges = {}
    for state_name in STATE_METRICS:
        edges[state_name] = make_bin_edges(category_data.target_states[state_name][normal_mask], num_bins)
    return edges


def discover_mvtec3d_categories(root: Path) -> list[str]:
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset root does not exist: {root}. Pass --data_root to the MVTec 3D-AD directory."
        )
    categories = [
        p.name
        for p in sorted(root.iterdir())
        if p.is_dir() and (p / "train").exists() and (p / "test").exists()
    ]
    if not categories:
        raise FileNotFoundError(
            f"No MVTec 3D-AD category folders found under {root}. Expected category/train and category/test."
        )
    return categories


def limited_test_samples(samples: list[Any], max_test_per_type: int | None) -> list[Any]:
    if max_test_per_type is None:
        return samples
    limited = []
    for defect_type in sorted({s.defect_type for s in samples}):
        pool = [s for s in samples if s.defect_type == defect_type]
        limited.extend(pool[:max_test_per_type])
    return limited


def load_mvtec3d_category(
    args: argparse.Namespace,
    category: str,
    dinov2_extractor: DINOv2RGBExtractor | None,
    payload_cache: dict[str, dict[str, np.ndarray]],
    state_cache: dict[str, dict[str, np.ndarray]],
    rgb_state_cache: dict[str, dict[str, np.ndarray]],
) -> CategoryArrays:
    train_good = [s for s in list_samples(args.data_root, category, "train") if s.defect_type == "good"]
    if not train_good:
        raise ValueError(f"No train/good samples found for category={category}")
    target_samples = limited_test_samples(list_samples(args.data_root, category, "test"), args.max_test_per_type)
    if not target_samples:
        raise ValueError(f"No test samples found for category={category}")

    cache_dir = args.cache_dir or (args.output_dir / "feature_cache")

    def payload(sample: Any) -> dict[str, np.ndarray]:
        return load_or_extract(
            sample,
            args.grid,
            cache_dir,
            args.rgb_feature,
            dinov2_extractor,
            args.dinov2_model,
            args.dinov2_image_size,
            payload_cache=payload_cache,
        )

    train_payloads = [payload(sample) for sample in train_good]
    target_payloads = [payload(sample) for sample in target_samples]

    train_rgb = np.stack([p["rgb_feat"] for p in train_payloads], axis=0)
    train_geo = np.stack([p["geo_feat"] for p in train_payloads], axis=0)
    target_rgb = np.stack([p["rgb_feat"] for p in target_payloads], axis=0)
    target_geo = np.stack([p["geo_feat"] for p in target_payloads], axis=0)
    target_patch_gt = np.stack([p["patch_gt"].astype(np.uint8) for p in target_payloads], axis=0)

    target_states: dict[str, np.ndarray] = {name: [] for name in STATE_METRICS}  # type: ignore[assignment]
    for sample in target_samples:
        sample_states = surface_state_for_sample(sample, args.grid, state_cache)
        sample_states = {**sample_states, **rgb_state_for_sample(sample, args.grid, rgb_state_cache)}
        for name in STATE_METRICS:
            target_states[name].append(sample_states[name])
    target_states = {name: np.concatenate(parts, axis=0) for name, parts in target_states.items()}

    if args.enable_calibration and HAS_SUPPORT_CALIBRATION:
        train_quality = [image_patch_quality(sample, args.grid) for sample in train_good]
        target_quality = [image_patch_quality(sample, args.grid) for sample in target_samples]
        train_rgb_rel = np.stack([q["rgb_reliability"] for q in train_quality], axis=0)
        train_geo_rel = np.stack([q["geo_reliability"] for q in train_quality], axis=0)
        target_rgb_rel = np.stack([q["rgb_reliability"] for q in target_quality], axis=0)
        target_geo_rel = np.stack([q["geo_reliability"] for q in target_quality], axis=0)
    else:
        train_rgb_rel = np.ones(train_rgb.shape[:2], dtype=np.float32)
        train_geo_rel = np.ones(train_geo.shape[:2], dtype=np.float32)
        target_rgb_rel = np.ones(target_rgb.shape[:2], dtype=np.float32)
        target_geo_rel = np.ones(target_geo.shape[:2], dtype=np.float32)

    return CategoryArrays(
        category=category,
        train_rgb=train_rgb.astype(np.float32),
        train_geo=train_geo.astype(np.float32),
        train_rgb_reliability=train_rgb_rel.astype(np.float32),
        train_geo_reliability=train_geo_rel.astype(np.float32),
        train_ids=[s.sample_id for s in train_good],
        target_rgb=target_rgb.astype(np.float32),
        target_geo=target_geo.astype(np.float32),
        target_patch_gt=target_patch_gt.astype(np.uint8),
        target_rgb_reliability=target_rgb_rel.astype(np.float32),
        target_geo_reliability=target_geo_rel.astype(np.float32),
        target_states=target_states,
        target_ids=[f"{s.defect_type}/{s.sample_id}" for s in target_samples],
    )


def synthetic_category(args: argparse.Namespace) -> CategoryArrays:
    rng = np.random.default_rng(args.seed)
    grid = args.grid
    patches = grid * grid
    n_train = max(max(args.k_shots) + 2, 12)
    n_target = 8
    rgb_dim = 10
    geo_dim = 8

    pos = patch_positions(grid)
    curvature_one = (pos[:, 0] ** 2 + 0.5 * pos[:, 1]).astype(np.float32)
    boundary_one = np.maximum.reduce([pos[:, 0], pos[:, 1], 1.0 - pos[:, 0], 1.0 - pos[:, 1]]).astype(np.float32)
    boundary_one = ((boundary_one - boundary_one.min()) / max(float(boundary_one.ptp()), 1e-6)).astype(np.float32)
    sparsity_one = (0.15 + 0.65 * pos[:, 1] + 0.05 * rng.normal(size=patches)).clip(0.0, 1.0).astype(np.float32)
    texture_one = (0.15 + 0.70 * pos[:, 0] + 0.10 * rng.normal(size=patches)).clip(0.0, 1.0).astype(np.float32)

    base_rgb = rng.normal(size=(patches, rgb_dim)).astype(np.float32) * 0.4
    base_geo = rng.normal(size=(patches, geo_dim)).astype(np.float32) * 0.4
    rgb_state_scale = (0.05 + 0.24 * texture_one + 0.10 * boundary_one).reshape(1, patches, 1)
    geo_state_scale = (0.05 + 0.22 * sparsity_one + 0.08 * boundary_one).reshape(1, patches, 1)

    train_rgb = base_rgb[None, :, :] + rng.normal(size=(n_train, patches, rgb_dim)).astype(np.float32) * rgb_state_scale
    train_geo = base_geo[None, :, :] + rng.normal(size=(n_train, patches, geo_dim)).astype(np.float32) * geo_state_scale
    target_rgb = base_rgb[None, :, :] + rng.normal(size=(n_target, patches, rgb_dim)).astype(np.float32) * (rgb_state_scale * 1.2)
    target_geo = base_geo[None, :, :] + rng.normal(size=(n_target, patches, geo_dim)).astype(np.float32) * (geo_state_scale * 1.2)

    target_patch_gt = np.zeros((n_target, patches), dtype=np.uint8)
    target_states = {
        "curvature": np.tile(curvature_one, n_target),
        "boundary_proximity": np.tile(boundary_one, n_target),
        "point_sparsity": np.tile(sparsity_one, n_target),
        "rgb_texture_strength": np.tile(texture_one, n_target),
    }
    train_rgb_rel = np.tile((1.0 - 0.25 * boundary_one).astype(np.float32), (n_train, 1))
    train_geo_rel = np.tile((1.0 - 0.65 * sparsity_one).clip(0.1, 1.0).astype(np.float32), (n_train, 1))
    target_rgb_rel = np.tile((1.0 - 0.25 * boundary_one).astype(np.float32), (n_target, 1))
    target_geo_rel = np.tile((1.0 - 0.65 * sparsity_one).clip(0.1, 1.0).astype(np.float32), (n_target, 1))

    return CategoryArrays(
        category="synthetic_surface",
        train_rgb=train_rgb.astype(np.float32),
        train_geo=train_geo.astype(np.float32),
        train_rgb_reliability=train_rgb_rel,
        train_geo_reliability=train_geo_rel,
        train_ids=[f"train_good_{i:03d}" for i in range(n_train)],
        target_rgb=target_rgb.astype(np.float32),
        target_geo=target_geo.astype(np.float32),
        target_patch_gt=target_patch_gt,
        target_rgb_reliability=target_rgb_rel,
        target_geo_reliability=target_geo_rel,
        target_states=target_states,
        target_ids=[f"test_good_{i:03d}" for i in range(n_target)],
    )


def run_category_analysis(
    *,
    args: argparse.Namespace,
    dataset: str,
    category_data: CategoryArrays,
    distribution_values: dict[tuple[int, str, str], list[np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    max_shot = max(args.k_shots)
    if category_data.train_rgb.shape[0] < max_shot:
        raise ValueError(
            f"{category_data.category} has only {category_data.train_rgb.shape[0]} normal support samples, "
            f"cannot run k={max_shot}."
        )
    if not category_data.normal_mask.any():
        raise ValueError(f"{category_data.category} has no normal target patches after GT filtering.")

    bin_edges = compute_category_bin_edges(category_data, args.num_bins)
    rows: list[dict[str, Any]] = []
    for shot in args.k_shots:
        for repeat_idx in range(args.repeats):
            seed = args.seed + repeat_idx
            rng = np.random.default_rng(seed)
            ref_indices = rng.choice(category_data.train_rgb.shape[0], size=shot, replace=False)
            print(f"[run] category={category_data.category} k={shot} repeat={repeat_idx + 1}/{args.repeats} seed={seed}")
            rows.extend(
                analyze_one_repeat(
                    args=args,
                    dataset=dataset,
                    category_data=category_data,
                    shot=shot,
                    repeat_idx=repeat_idx,
                    seed=seed,
                    ref_indices=ref_indices,
                    bin_edges=bin_edges,
                    distribution_values=distribution_values,
                )
            )
    return rows, {name: edges.astype(float).tolist() for name, edges in bin_edges.items()}


def mean_rows_by_key(rows: list[dict[str, Any]], key_fields: list[str], value_field: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[float]] = {}
    for row in rows:
        if row.get("stage") != "raw":
            continue
        value = row.get(value_field)
        if value is None:
            continue
        try:
            val = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        key = tuple(row[field] for field in key_fields)
        grouped.setdefault(key, []).append(val)
    out = []
    for key, vals in sorted(grouped.items()):
        item = {field: key[idx] for idx, field in enumerate(key_fields)}
        item[f"mean_{value_field}"] = float(np.mean(vals))
        item["n_rows"] = len(vals)
        out.append(item)
    return out


def plot_state_variance(rows: list[dict[str, Any]], state_metric: str, out_path: Path, k_shots: list[int]) -> None:
    plot_rows = [
        r
        for r in mean_rows_by_key(
            rows,
            ["state_metric", "residual_type", "k_shot", "bin_index"],
            "variance",
        )
        if r["state_metric"] == state_metric
    ]
    fig, axes = plt.subplots(1, len(RESIDUAL_TYPES), figsize=(5.0 * len(RESIDUAL_TYPES), 4.0), squeeze=False)
    for ax, residual_type in zip(axes[0], RESIDUAL_TYPES):
        for shot in k_shots:
            series = sorted(
                [r for r in plot_rows if r["residual_type"] == residual_type and int(r["k_shot"]) == shot],
                key=lambda r: int(r["bin_index"]),
            )
            if not series:
                continue
            x = [int(r["bin_index"]) + 1 for r in series]
            y = [float(r["mean_variance"]) for r in series]
            ax.plot(x, y, marker="o", linewidth=1.8, label=f"k={shot}")
        ax.set_title(residual_type)
        ax.set_xlabel(f"{state_metric} bin")
        ax.set_ylabel("normal residual variance")
        ax.grid(True, alpha=0.25)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_intro_state_variance(
    rows: list[dict[str, Any]],
    state_metric: str,
    residual_type: str,
    out_path: Path,
    k_shots: list[int],
    title: str,
) -> None:
    apply_intro_publication_style()
    plot_rows = [
        r
        for r in mean_rows_by_key(
            rows,
            ["state_metric", "residual_type", "k_shot", "bin_index"],
            "variance",
        )
        if r["state_metric"] == state_metric and r["residual_type"] == residual_type
    ]
    fig, ax = plt.subplots(figsize=(3.45, 2.62))
    for shot in k_shots:
        series = sorted(
            [r for r in plot_rows if int(r["k_shot"]) == shot],
            key=lambda r: int(r["bin_index"]),
        )
        if not series:
            continue
        ax.plot(
            [int(r["bin_index"]) + 1 for r in series],
            [float(r["mean_variance"]) for r in series],
            marker="o",
            markersize=3.6,
            linewidth=1.25,
            color=KSHOT_COLORS.get(int(shot), "#767676"),
            markeredgecolor="white",
            markeredgewidth=0.45,
            label=f"k={shot}",
        )
    ax.set_title(title)
    xlabel_by_state = {
        "curvature": "Curvature bin (low to high)",
        "point_sparsity": "Point sparsity bin (low to high)",
        "rgb_texture_strength": "RGB texture bin (low to high)",
        "boundary_proximity": "Boundary bin (low to high)",
    }
    ax.set_xlabel(xlabel_by_state.get(state_metric, "Surface-state bin (low to high)"))
    ax.set_ylabel("Normal residual variance")
    ax.set_yscale("log")
    ax.set_xticks(range(1, 6))
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.45, alpha=0.75)
    ax.tick_params(axis="both", length=2.5, width=0.7, color="#272727")
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            ncol=1,
            loc="upper left",
            handlelength=1.6,
            borderaxespad=0.2,
            labelspacing=0.25,
        )
    fig.tight_layout()
    save_publication_figure(fig, out_path)
    plt.close(fig)


def compute_kshot_stability(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[float]] = {}
    for row in rows:
        if row.get("stage") != "raw":
            continue
        variance = float(row["variance"])
        if not math.isfinite(variance):
            continue
        key = (
            row["category"],
            row["state_metric"],
            row["residual_type"],
            row["k_shot"],
            row["bin_index"],
        )
        grouped.setdefault(key, []).append(variance)

    detail = []
    for key, vals in grouped.items():
        if len(vals) < 2:
            continue
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals, ddof=0))
        detail.append(
            {
                "category": key[0],
                "state_metric": key[1],
                "residual_type": key[2],
                "k_shot": int(key[3]),
                "bin_index": int(key[4]),
                "mean_variance": mean_val,
                "std_across_repeats": std_val,
                "cv_across_repeats": float(std_val / max(abs(mean_val), 1e-12)),
                "repeat_count": len(vals),
            }
        )

    summary_groups: dict[tuple[Any, ...], list[float]] = {}
    for item in detail:
        key = (item["state_metric"], item["residual_type"], item["k_shot"])
        summary_groups.setdefault(key, []).append(float(item["cv_across_repeats"]))

    summary = []
    for key, vals in sorted(summary_groups.items()):
        summary.append(
            {
                "state_metric": key[0],
                "residual_type": key[1],
                "k_shot": int(key[2]),
                "mean_cv_variance_across_bins": float(np.mean(vals)),
                "median_cv_variance_across_bins": float(np.median(vals)),
                "n_groups": len(vals),
            }
        )
    return summary


def plot_kshot_stability(stability_rows: list[dict[str, Any]], out_path: Path, k_shots: list[int]) -> None:
    fig, axes = plt.subplots(1, len(RESIDUAL_TYPES), figsize=(5.0 * len(RESIDUAL_TYPES), 4.0), squeeze=False)
    for ax, residual_type in zip(axes[0], RESIDUAL_TYPES):
        for state_metric in STATE_METRICS:
            series = sorted(
                [
                    r
                    for r in stability_rows
                    if r["residual_type"] == residual_type and r["state_metric"] == state_metric
                ],
                key=lambda r: int(r["k_shot"]),
            )
            if not series:
                continue
            ax.plot(
                [int(r["k_shot"]) for r in series],
                [float(r["mean_cv_variance_across_bins"]) for r in series],
                marker="o",
                linewidth=1.8,
                label=state_metric,
            )
        ax.set_xticks(k_shots)
        ax.set_title(residual_type)
        ax.set_xlabel("k-shot")
        ax.set_ylabel("CV of bin variance across repeats")
        ax.grid(True, alpha=0.25)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)
        else:
            ax.text(
                0.5,
                0.5,
                "Need at least two repeats",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_intro_kshot_stability(stability_rows: list[dict[str, Any]], out_path: Path, k_shots: list[int]) -> None:
    apply_intro_publication_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.62))
    for residual_type in RESIDUAL_TYPES:
        y = []
        x = []
        for shot in k_shots:
            vals = [
                float(r["mean_cv_variance_across_bins"])
                for r in stability_rows
                if r["residual_type"] == residual_type and int(r["k_shot"]) == shot
            ]
            if vals:
                x.append(shot)
                y.append(float(np.mean(vals)))
        if x:
            label = {"rgb": "RGB", "3d": "3D", "cross_modal": "cross-modal"}[residual_type]
            ax.plot(
                x,
                y,
                marker="o",
                markersize=3.8,
                linewidth=1.35,
                color=RESIDUAL_COLORS[residual_type],
                markeredgecolor="white",
                markeredgewidth=0.45,
                label=label,
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks(k_shots)
    ax.set_xticklabels([str(k) for k in k_shots])
    ax.set_xlabel("Normal support size k")
    ax.set_ylabel("Instability across repeats")
    ax.set_title("Residual statistics stabilize as k increases")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.45, alpha=0.75)
    ax.tick_params(axis="both", length=2.5, width=0.7, color="#272727")
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            loc="upper right",
            handlelength=1.6,
            borderaxespad=0.2,
        )
    fig.tight_layout()
    save_publication_figure(fig, out_path)
    plt.close(fig)


def plot_calibration_distribution(
    distribution_values: dict[tuple[int, str, str], list[np.ndarray]],
    out_path: Path,
    k_shots: list[int],
) -> bool:
    has_calibrated = any(key[2] == "calibrated" for key in distribution_values)
    if not has_calibrated:
        return False

    fig, axes = plt.subplots(
        len(RESIDUAL_TYPES),
        len(k_shots),
        figsize=(4.2 * len(k_shots), 3.2 * len(RESIDUAL_TYPES)),
        squeeze=False,
    )
    for row_idx, residual_type in enumerate(RESIDUAL_TYPES):
        for col_idx, shot in enumerate(k_shots):
            ax = axes[row_idx][col_idx]
            for stage, color in [("raw", "#4477AA"), ("calibrated", "#CC6677")]:
                chunks = distribution_values.get((shot, residual_type, stage), [])
                if not chunks:
                    continue
                values = np.concatenate(chunks, axis=0)
                values = values[np.isfinite(values)]
                if values.size == 0:
                    continue
                ax.hist(values, bins=40, density=True, alpha=0.45, color=color, label=stage)
            ax.set_title(f"{residual_type}, k={shot}")
            ax.set_xlabel("normal residual")
            ax.set_ylabel("density")
            ax.grid(True, alpha=0.20)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return True


def write_outputs(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    category_bin_edges: dict[str, dict[str, list[float]]],
    distribution_values: dict[tuple[int, str, str], list[np.ndarray]],
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "residual_state_stats.csv", rows)
    stability_rows = compute_kshot_stability(rows)

    payload = {
        "config": {
            "dataset": "synthetic" if args.smoke_test else args.dataset,
            "data_root": str(args.data_root),
            "categories": args.categories,
            "k_shots": args.k_shots,
            "repeats": args.repeats,
            "seed": args.seed,
            "grid": args.grid,
            "num_bins": args.num_bins,
            "rgb_feature": args.rgb_feature,
            "calibration_requested": bool(args.enable_calibration),
            "calibration_available": bool(HAS_SUPPORT_CALIBRATION),
            "calibration_import_error": SUPPORT_CALIBRATION_IMPORT_ERROR,
            "python": sys.version,
            "platform": platform.platform(),
        },
        "category_bin_edges": category_bin_edges,
        "stats": rows,
        "kshot_stability": stability_rows,
    }
    (args.output_dir / "residual_state_stats.json").write_text(
        json.dumps(json_ready(payload), indent=2),
        encoding="utf-8",
    )

    plot_state_variance(rows, "curvature", args.output_dir / "curvature_vs_residual_variance.png", args.k_shots)
    plot_state_variance(rows, "boundary_proximity", args.output_dir / "boundary_vs_residual_variance.png", args.k_shots)
    plot_state_variance(rows, "point_sparsity", args.output_dir / "sparsity_vs_residual_variance.png", args.k_shots)
    plot_state_variance(rows, "rgb_texture_strength", args.output_dir / "rgb_texture_vs_residual_variance.png", args.k_shots)
    plot_kshot_stability(stability_rows, args.output_dir / "kshot_residual_stability.png", args.k_shots)
    plot_intro_state_variance(
        rows,
        "curvature",
        "3d",
        args.output_dir / "intro_3d_curvature_residual_variance.png",
        args.k_shots,
        "3D residual: curvature",
    )
    plot_intro_state_variance(
        rows,
        "point_sparsity",
        "3d",
        args.output_dir / "intro_3d_sparsity_residual_variance.png",
        args.k_shots,
        "3D residual: sparse points",
    )
    plot_intro_state_variance(
        rows,
        "rgb_texture_strength",
        "rgb",
        args.output_dir / "intro_rgb_texture_residual_variance.png",
        args.k_shots,
        "RGB residual: texture",
    )
    plot_intro_kshot_stability(
        stability_rows,
        args.output_dir / "intro_fewshot_residual_stability.png",
        args.k_shots,
    )
    plot_calibration_distribution(
        distribution_values,
        args.output_dir / "calibration_before_after_distribution.png",
        args.k_shots,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze residual variance across normal surface-state bins for few-shot RGB-3D anomaly detection."
    )
    parser.add_argument("--dataset", choices=["mvtec3d"], default="mvtec3d")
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
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--num_bins", "--num-bins", dest="num_bins", type=int, default=5)
    parser.add_argument("--max_test_per_type", "--max-test-per-type", dest="max_test_per_type", type=int, default=None)
    parser.add_argument("--rgb_feature", "--rgb-feature", dest="rgb_feature", choices=["handcrafted", "dinov2"], default="handcrafted")
    parser.add_argument("--dinov2_model", "--dinov2-model", dest="dinov2_model", default="facebook/dinov2-small")
    parser.add_argument("--dinov2_image_size", "--dinov2-image-size", dest="dinov2_image_size", type=int, default=224)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--distance_device", "--distance-device", dest="distance_device", choices=["auto", "cuda", "cpu", "numpy"], default="auto")
    parser.add_argument("--distance_batch_size", "--distance-batch-size", dest="distance_batch_size", type=int, default=4096)
    parser.add_argument("--cache_dir", "--cache-dir", dest="cache_dir", type=Path, default=None)
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", type=Path, default=Path("outputs/residual_state_analysis"))
    parser.add_argument("--k_regions", "--k-regions", dest="k_regions", type=int, default=16)
    parser.add_argument("--top_regions", "--top-regions", dest="top_regions", type=int, default=2)
    parser.add_argument("--position_weight", "--position-weight", dest="position_weight", type=float, default=2.0)
    parser.add_argument("--scale_percentile", "--scale-percentile", dest="scale_percentile", type=float, default=95.0)
    parser.add_argument("--normal_score_percentile", "--normal-score-percentile", dest="normal_score_percentile", type=float, default=95.0)
    parser.add_argument("--unexplainedness_power", "--unexplainedness-power", dest="unexplainedness_power", type=float, default=1.0)
    parser.add_argument("--unexplainedness_floor", "--unexplainedness-floor", dest="unexplainedness_floor", type=float, default=0.0)
    parser.add_argument("--reliability_power", "--reliability-power", dest="reliability_power", type=float, default=0.5)
    parser.add_argument("--reliability_floor", "--reliability-floor", dest="reliability_floor", type=float, default=None)
    parser.add_argument("--disable_calibration", "--disable-calibration", dest="disable_calibration", action="store_true")
    parser.add_argument("--max_distribution_points_per_run", "--max-distribution-points-per-run", dest="max_distribution_points_per_run", type=int, default=5000)
    parser.add_argument("--smoke_test", "--smoke-test", dest="smoke_test", action="store_true")
    # Bash uses "\" for line continuation, but PowerShell treats it as a normal
    # argument. Ignore isolated backslashes so copied shell examples still run.
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != "\\"])

    args.k_shots = sorted(dict.fromkeys(args.k_shots))
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")
    if args.num_bins < 2:
        raise ValueError("--num_bins must be >= 2")
    if args.grid < 2:
        raise ValueError("--grid must be >= 2")
    if args.reliability_floor is None:
        args.reliability_floor = 1.0 if args.rgb_feature == "dinov2" else 0.0
    args.enable_calibration = (not args.disable_calibration) and HAS_SUPPORT_CALIBRATION
    if args.smoke_test:
        args.grid = min(args.grid, 4)
        args.distance_device = "numpy"
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    distribution_values: dict[tuple[int, str, str], list[np.ndarray]] = {}
    all_rows: list[dict[str, Any]] = []
    category_bin_edges: dict[str, dict[str, list[float]]] = {}

    if args.smoke_test:
        print("[setup] running synthetic smoke test")
        category_data = synthetic_category(args)
        rows, edges = run_category_analysis(
            args=args,
            dataset="synthetic",
            category_data=category_data,
            distribution_values=distribution_values,
        )
        all_rows.extend(rows)
        category_bin_edges[category_data.category] = edges
    else:
        categories = args.categories or discover_mvtec3d_categories(args.data_root)
        if args.max_categories is not None:
            categories = categories[: args.max_categories]
        args.categories = categories

        dinov2_extractor = None
        if args.rgb_feature == "dinov2":
            print(f"[setup] loading {args.dinov2_model} on device={args.device}")
            dinov2_extractor = DINOv2RGBExtractor(args.dinov2_model, args.dinov2_image_size, args.device)

        payload_cache: dict[str, dict[str, np.ndarray]] = {}
        state_cache: dict[str, dict[str, np.ndarray]] = {}
        rgb_state_cache: dict[str, dict[str, np.ndarray]] = {}
        for category in categories:
            print(f"[setup] loading category={category}")
            category_data = load_mvtec3d_category(
                args,
                category,
                dinov2_extractor,
                payload_cache,
                state_cache,
                rgb_state_cache,
            )
            rows, edges = run_category_analysis(
                args=args,
                dataset=args.dataset,
                category_data=category_data,
                distribution_values=distribution_values,
            )
            all_rows.extend(rows)
            category_bin_edges[category] = edges

    write_outputs(args, all_rows, category_bin_edges, distribution_values)
    print(f"[done] wrote {args.output_dir / 'residual_state_stats.csv'}")
    print(f"[done] wrote {args.output_dir / 'residual_state_stats.json'}")
    print(f"[done] wrote figures under {args.output_dir}")


if __name__ == "__main__":
    main()
