from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores.*")

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, roc_curve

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
    topk_mean,
)


def percentile_threshold_for_recall(positive_scores: np.ndarray, recall: float = 0.95) -> float:
    positive_scores = positive_scores[np.isfinite(positive_scores)]
    if positive_scores.size == 0:
        return float("nan")
    return float(np.percentile(positive_scores, max(0.0, min(100.0, (1.0 - recall) * 100.0))))


def fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _thresholds = roc_curve(y_true, scores)
    idx = np.where(tpr >= target_tpr)[0]
    return float(fpr[idx[0]]) if len(idx) else 1.0


def squash_distance(distance: np.ndarray, scale: float) -> np.ndarray:
    scale = max(float(scale), 1e-6)
    distance = np.maximum(distance.astype(np.float32, copy=False), 0.0)
    return distance / (distance + scale)


def explainability_from_distance(distance: np.ndarray, scale: float) -> np.ndarray:
    scale = max(float(scale), 1e-6)
    return np.exp(-np.maximum(distance.astype(np.float32, copy=False), 0.0) / scale).astype(np.float32)


def robust_scale(values: np.ndarray, percentile: float = 95.0) -> float:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return 1.0
    scale = float(np.percentile(vals, percentile))
    return max(scale, 1e-6)


def self_nearest_distances(x: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    x = np.ascontiguousarray(x.astype(np.float32, copy=False))
    n = x.shape[0]
    if n < 2:
        return np.zeros(n, dtype=np.float32)
    ref_norm = np.sum(x * x, axis=1)
    outs = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = x[start:end]
        dist2 = np.sum(chunk * chunk, axis=1, keepdims=True) + ref_norm[None, :] - 2.0 * (chunk @ x.T)
        dist2 = np.maximum(dist2, 0.0)
        dist2[np.arange(end - start), np.arange(start, end)] = np.inf
        outs.append(np.sqrt(dist2.min(axis=1)).astype(np.float32))
    return np.concatenate(outs, axis=0)


def region_self_nearest_distances(
    x: np.ndarray,
    assignments: np.ndarray,
    n_regions: int,
    fallback: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    out = fallback.astype(np.float32, copy=True)
    for rid in range(n_regions):
        idx = np.where(assignments == rid)[0]
        if idx.size >= 2:
            out[idx] = self_nearest_distances(x[idx], batch_size)
    return out


def reliability_gate(values: np.ndarray, power: float, floor: float) -> np.ndarray:
    values = np.clip(values.astype(np.float32, copy=False), 0.0, 1.0)
    floor = float(np.clip(floor, 0.0, 1.0))
    if power <= 0:
        gated = np.ones_like(values, dtype=np.float32)
    else:
        gated = np.power(values, power).astype(np.float32)
    return (floor + (1.0 - floor) * gated).astype(np.float32)


def soft_gate(values: np.ndarray, power: float, floor: float) -> np.ndarray:
    values = np.clip(values.astype(np.float32, copy=False), 0.0, 1.0)
    floor = float(np.clip(floor, 0.0, 1.0))
    if power <= 0:
        gated = np.ones_like(values, dtype=np.float32)
    else:
        gated = np.power(values, power).astype(np.float32)
    return (floor + (1.0 - floor) * gated).astype(np.float32)


def reliability_weighted_average(scores: list[np.ndarray], weights: list[np.ndarray]) -> np.ndarray:
    numerator = np.zeros_like(scores[0], dtype=np.float32)
    denominator = np.zeros_like(scores[0], dtype=np.float32)
    for score, weight in zip(scores, weights):
        numerator += score.astype(np.float32, copy=False) * weight.astype(np.float32, copy=False)
        denominator += weight.astype(np.float32, copy=False)
    return numerator / np.maximum(denominator, 1e-6)


def image_patch_quality(sample, grid: int) -> dict[str, np.ndarray]:
    rgb = np.asarray(Image.open(sample.rgb_path).convert("RGB"), dtype=np.float32) / 255.0
    rgb_blocks = block_view(rgb, grid)
    saturation = ((rgb_blocks <= 0.02) | (rgb_blocks >= 0.98)).mean(axis=(2, 3, 4))
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gy, gx = np.gradient(gray)
    grad = np.sqrt(gx * gx + gy * gy)
    grad_blocks = block_view(grad[..., None], grid)[..., 0]
    texture = grad_blocks.mean(axis=(2, 3))
    texture_rel = texture / (texture + 0.03)
    rgb_reliability = (1.0 - saturation) * (0.5 + 0.5 * texture_rel)

    xyz = read_xyz_tiff(sample.xyz_path)
    finite = np.isfinite(xyz).all(axis=-1)
    nonzero = np.abs(xyz).sum(axis=-1) > 1e-12
    valid = (finite & nonzero).astype(np.float32)
    valid_blocks = block_view(valid[..., None], grid)[..., 0]
    geo_reliability = valid_blocks.mean(axis=(2, 3))

    return {
        "rgb_reliability": np.clip(rgb_reliability.reshape(-1), 0.0, 1.0).astype(np.float32),
        "geo_reliability": np.clip(geo_reliability.reshape(-1), 0.0, 1.0).astype(np.float32),
    }


def metric_pack(
    image_labels: np.ndarray,
    image_scores: np.ndarray,
    patch_labels: np.ndarray,
    patch_scores: np.ndarray,
    patch_image_labels: np.ndarray,
) -> dict[str, float]:
    image_labels = image_labels.astype(np.uint8)
    image_scores = image_scores.astype(np.float32)
    patch_labels = patch_labels.astype(np.uint8)
    patch_scores = patch_scores.astype(np.float32)
    patch_image_labels = patch_image_labels.astype(np.uint8)

    normal_image_scores = image_scores[image_labels == 0]
    normal_image_patches = patch_scores[patch_image_labels == 0]
    defect_patch_scores = patch_scores[patch_labels == 1]
    anomaly_image_scores = image_scores[image_labels == 1]

    patch_threshold = percentile_threshold_for_recall(defect_patch_scores, 0.95)
    image_threshold = percentile_threshold_for_recall(anomaly_image_scores, 0.95)
    return {
        "i_auroc": float(roc_auc_score(image_labels, image_scores)) if len(np.unique(image_labels)) > 1 else float("nan"),
        "p_auroc": float(roc_auc_score(patch_labels, patch_scores)) if len(np.unique(patch_labels)) > 1 else float("nan"),
        "i_fpr95": fpr_at_tpr(image_labels, image_scores, 0.95),
        "p_fpr95": fpr_at_tpr(patch_labels, patch_scores, 0.95),
        "normal_image_fpr_at_anom95": (
            float(np.mean(normal_image_scores >= image_threshold))
            if normal_image_scores.size and np.isfinite(image_threshold)
            else float("nan")
        ),
        "normal_patch_fpr_at_defect95": (
            float(np.mean(normal_image_patches >= patch_threshold))
            if normal_image_patches.size and np.isfinite(patch_threshold)
            else float("nan")
        ),
        "normal_image_p95": float(np.percentile(normal_image_scores, 95)) if normal_image_scores.size else float("nan"),
        "normal_patch_p95": float(np.percentile(normal_image_patches, 95)) if normal_image_patches.size else float("nan"),
        "normal_patch_mean": float(normal_image_patches.mean()) if normal_image_patches.size else float("nan"),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_one(
    args: argparse.Namespace,
    category: str,
    shot: int,
    seed: int,
    dinov2_extractor: DINOv2RGBExtractor | None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rng = np.random.default_rng(seed)
    train_good = [s for s in list_samples(args.data_root, category, "train") if s.defect_type == "good"]
    if len(train_good) < shot:
        raise ValueError(f"{category} has only {len(train_good)} train/good samples, cannot use shot={shot}")
    ref_samples = [train_good[i] for i in rng.choice(len(train_good), size=shot, replace=False)]

    test_samples = list_samples(args.data_root, category, "test")
    if args.max_test_per_type is not None:
        limited = []
        for defect_type in sorted({s.defect_type for s in test_samples}):
            pool = [s for s in test_samples if s.defect_type == defect_type]
            limited.extend(pool[: args.max_test_per_type])
        test_samples = limited

    payload_cache: dict[str, dict[str, np.ndarray]] = {}
    ref_payloads = [
        load_or_extract(
            sample,
            args.grid,
            args.cache_dir,
            args.rgb_feature,
            dinov2_extractor,
            args.dinov2_model,
            args.dinov2_image_size,
            payload_cache,
        )
        for sample in ref_samples
    ]
    test_payloads = [
        load_or_extract(
            sample,
            args.grid,
            args.cache_dir,
            args.rgb_feature,
            dinov2_extractor,
            args.dinov2_model,
            args.dinov2_image_size,
            payload_cache,
        )
        for sample in test_samples
    ]

    ref_rgb = np.concatenate([p["rgb_feat"] for p in ref_payloads], axis=0)
    ref_geo = np.concatenate([p["geo_feat"] for p in ref_payloads], axis=0)
    rgb_mean, rgb_std = standardize_fit(ref_rgb)
    geo_mean, geo_std = standardize_fit(ref_geo)
    ref_rgb_z = standardize(ref_rgb, rgb_mean, rgb_std)
    ref_geo_z = standardize(ref_geo, geo_mean, geo_std)

    patches_per_image = args.grid * args.grid
    pos_ref = np.tile(patch_positions(args.grid), (len(ref_samples), 1))
    region_source = np.concatenate([ref_rgb_z, ref_geo_z, pos_ref * args.position_weight], axis=1)
    n_regions = min(args.k_regions, max(2, ref_rgb_z.shape[0] // 8))
    kmeans = KMeans(n_clusters=n_regions, random_state=seed, n_init=1)
    ref_assign = kmeans.fit_predict(region_source)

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
    region_counts = np.bincount(ref_assign, minlength=n_regions).astype(np.float32)
    max_region_count = max(float(region_counts.max()), 1.0)
    support_rgb_global_dist = self_nearest_distances(ref_rgb_z, args.distance_batch_size)
    support_geo_global_dist = self_nearest_distances(ref_geo_z, args.distance_batch_size)
    support_rgb_region_dist = region_self_nearest_distances(
        ref_rgb_z,
        ref_assign,
        n_regions,
        support_rgb_global_dist,
        args.distance_batch_size,
    )
    support_geo_region_dist = region_self_nearest_distances(
        ref_geo_z,
        ref_assign,
        n_regions,
        support_geo_global_dist,
        args.distance_batch_size,
    )

    test_rgb_z = standardize(np.concatenate([p["rgb_feat"] for p in test_payloads], axis=0), rgb_mean, rgb_std)
    test_geo_z = standardize(np.concatenate([p["geo_feat"] for p in test_payloads], axis=0), geo_mean, geo_std)
    pos_test = np.tile(patch_positions(args.grid), (len(test_samples), 1))
    region_x = np.concatenate([test_rgb_z, test_geo_z, pos_test * args.position_weight], axis=1)
    region_dist = kmeans.transform(region_x)
    top_regions = max(1, min(args.top_regions, n_regions))
    assignments = np.argsort(region_dist, axis=1)[:, :top_regions]

    rgb_global_dist = query_global(global_rgb_nn, test_rgb_z)
    geo_global_dist = query_global(global_geo_nn, test_geo_z)
    rgb_region_dist = query_region(region_memory["rgb_nns"], assignments, test_rgb_z, global_rgb_nn)
    geo_region_dist = query_region(region_memory["geo_nns"], assignments, test_geo_z, global_geo_nn)

    if args.scale_source == "support":
        rgb_scale = robust_scale(support_rgb_global_dist, args.scale_percentile)
        geo_scale = robust_scale(support_geo_global_dist, args.scale_percentile)
        rgb_region_scale = robust_scale(support_rgb_region_dist, args.scale_percentile)
        geo_region_scale = robust_scale(support_geo_region_dist, args.scale_percentile)
    else:
        rgb_scale = robust_scale(rgb_global_dist, args.scale_percentile)
        geo_scale = robust_scale(geo_global_dist, args.scale_percentile)
        rgb_region_scale = robust_scale(rgb_region_dist, args.scale_percentile)
        geo_region_scale = robust_scale(geo_region_dist, args.scale_percentile)

    e_app = squash_distance(rgb_global_dist, rgb_scale)
    e_geo = squash_distance(geo_global_dist, geo_scale)
    e_xmod = np.abs(e_app - e_geo).astype(np.float32)

    x_app = explainability_from_distance(rgb_region_dist, rgb_region_scale)
    x_geo = explainability_from_distance(geo_region_dist, geo_region_scale)
    u_app = 1.0 - x_app
    u_geo = 1.0 - x_geo
    u_joint = np.maximum(u_app, u_geo)
    u_app_gate = soft_gate(u_app, args.unexplainedness_power, args.unexplainedness_floor)
    u_geo_gate = soft_gate(u_geo, args.unexplainedness_power, args.unexplainedness_floor)
    u_joint_gate = soft_gate(u_joint, args.unexplainedness_power, args.unexplainedness_floor)

    quality = [image_patch_quality(sample, args.grid) for sample in test_samples]
    rgb_reliability = np.concatenate([q["rgb_reliability"] for q in quality], axis=0)
    geo_reliability = np.concatenate([q["geo_reliability"] for q in quality], axis=0)
    region_reliability = (region_counts[assignments].max(axis=1) / max_region_count).astype(np.float32)
    r_app_raw = np.clip(rgb_reliability * region_reliability, 0.0, 1.0)
    r_geo_raw = np.clip(geo_reliability * region_reliability, 0.0, 1.0)
    r_xmod_raw = np.minimum(r_app_raw, r_geo_raw)
    r_app = reliability_gate(r_app_raw, args.reliability_power, args.reliability_floor)
    r_geo = reliability_gate(r_geo_raw, args.reliability_power, args.reliability_floor)
    r_xmod = reliability_gate(r_xmod_raw, args.reliability_power, args.reliability_floor)

    ref_quality = [image_patch_quality(sample, args.grid) for sample in ref_samples]
    ref_rgb_reliability = np.concatenate([q["rgb_reliability"] for q in ref_quality], axis=0)
    ref_geo_reliability = np.concatenate([q["geo_reliability"] for q in ref_quality], axis=0)
    ref_region_reliability = (region_counts[ref_assign] / max_region_count).astype(np.float32)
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

    ref_e_app = squash_distance(support_rgb_global_dist, rgb_scale)
    ref_e_geo = squash_distance(support_geo_global_dist, geo_scale)
    ref_e_xmod = np.abs(ref_e_app - ref_e_geo).astype(np.float32)
    ref_x_app = explainability_from_distance(support_rgb_region_dist, rgb_region_scale)
    ref_x_geo = explainability_from_distance(support_geo_region_dist, geo_region_scale)
    ref_u_app = 1.0 - ref_x_app
    ref_u_geo = 1.0 - ref_x_geo
    ref_u_joint = np.maximum(ref_u_app, ref_u_geo)
    ref_u_app_gate = soft_gate(ref_u_app, args.unexplainedness_power, args.unexplainedness_floor)
    ref_u_geo_gate = soft_gate(ref_u_geo, args.unexplainedness_power, args.unexplainedness_floor)
    ref_u_joint_gate = soft_gate(ref_u_joint, args.unexplainedness_power, args.unexplainedness_floor)

    score_app_base = e_app * u_app_gate
    score_geo_base = e_geo * u_geo_gate
    score_xmod_base = e_xmod * u_joint_gate
    score_app = score_app_base * r_app
    score_geo = score_geo_base * r_geo
    score_xmod = score_xmod_base * r_xmod

    ref_score_app = ref_e_app * ref_u_app_gate * ref_r_app
    ref_score_geo = ref_e_geo * ref_u_geo_gate * ref_r_geo
    ref_score_xmod = ref_e_xmod * ref_u_joint_gate * ref_r_xmod
    app_normal_scale = robust_scale(ref_score_app, args.normal_score_percentile)
    geo_normal_scale = robust_scale(ref_score_geo, args.normal_score_percentile)
    xmod_normal_scale = robust_scale(ref_score_xmod, args.normal_score_percentile)
    score_app_normalized = squash_distance(score_app, app_normal_scale)
    score_geo_normalized = squash_distance(score_geo, geo_normal_scale)
    score_xmod_normalized = squash_distance(score_xmod, xmod_normal_scale)

    score_no_reliability = np.maximum.reduce([score_app_base, score_geo_base, score_xmod_base])
    score_support_calibrated_hardmax = np.maximum.reduce([score_app, score_geo, score_xmod])
    score_modal_weighted = reliability_weighted_average([score_app, score_geo], [r_app, r_geo])
    score_normalized_modal_weighted = reliability_weighted_average(
        [score_app_normalized, score_geo_normalized],
        [r_app, r_geo],
    )
    score_normalized_source_max = np.maximum.reduce(
        [
            score_app_normalized,
            score_geo_normalized,
            args.xmod_weight * score_xmod_normalized,
        ]
    )
    score_support_calibrated_weighted = np.maximum(
        score_normalized_modal_weighted,
        args.xmod_weight * score_xmod_normalized,
    )
    if args.final_fusion == "hardmax":
        score_support_calibrated = score_support_calibrated_hardmax
    elif args.final_fusion == "weighted":
        score_support_calibrated = score_support_calibrated_weighted
    elif args.final_fusion == "source_max":
        score_support_calibrated = score_normalized_source_max
    else:
        raise ValueError(f"Unknown final_fusion={args.final_fusion}")

    method_scores = {
        "rgb_global_residual": rgb_global_dist,
        "geo_global_residual": geo_global_dist,
        "dual_global_avg_residual": 0.5 * (
            squash_distance(rgb_global_dist, rgb_scale) + squash_distance(geo_global_dist, geo_scale)
        ),
        "evidence_max": np.maximum.reduce([e_app, e_geo, e_xmod]),
        "unexplained_max": u_joint,
        "support_calibrated_no_reliability": score_no_reliability,
        "support_calibrated_hardmax": score_support_calibrated_hardmax,
        "support_calibrated_modal_weighted": score_modal_weighted,
        "support_calibrated_normalized_source_max": score_normalized_source_max,
        "support_calibrated_weighted": score_support_calibrated_weighted,
        "support_calibrated": score_support_calibrated,
        "support_calibrated_app": score_app,
        "support_calibrated_geo": score_geo,
        "support_calibrated_xmod": score_xmod,
        "support_calibrated_app_normalized": score_app_normalized,
        "support_calibrated_geo_normalized": score_geo_normalized,
        "support_calibrated_xmod_normalized": score_xmod_normalized,
    }

    image_labels = np.asarray([sample.image_label for sample in test_samples], dtype=np.uint8)
    patch_labels = np.concatenate([p["patch_gt"].astype(np.uint8) for p in test_payloads], axis=0)
    patch_image_labels = np.repeat(image_labels, patches_per_image)

    metric_rows: list[dict[str, object]] = []
    for method, patch_scores in method_scores.items():
        score_grid = patch_scores.reshape(len(test_samples), patches_per_image)
        image_scores = np.asarray([topk_mean(score_grid[i], args.image_topk_ratio) for i in range(len(test_samples))])
        metrics = metric_pack(image_labels, image_scores, patch_labels, patch_scores, patch_image_labels)
        metric_rows.append(
            {
                "category": category,
                "shot": shot,
                "seed": seed,
                "grid": args.grid,
                "k_regions": n_regions,
                "top_regions": top_regions,
                "rgb_feature": args.rgb_feature,
                "method": method,
                "reference_samples": ";".join(s.sample_id for s in ref_samples),
                "test_images": len(test_samples),
                **metrics,
            }
        )

    prediction_rows: list[dict[str, object]] = []
    final_grid = score_support_calibrated.reshape(len(test_samples), patches_per_image)
    e_app_grid = e_app.reshape(len(test_samples), patches_per_image)
    e_geo_grid = e_geo.reshape(len(test_samples), patches_per_image)
    e_xmod_grid = e_xmod.reshape(len(test_samples), patches_per_image)
    x_app_grid = x_app.reshape(len(test_samples), patches_per_image)
    x_geo_grid = x_geo.reshape(len(test_samples), patches_per_image)
    r_app_grid = r_app.reshape(len(test_samples), patches_per_image)
    r_geo_grid = r_geo.reshape(len(test_samples), patches_per_image)
    for idx, sample in enumerate(test_samples):
        prediction_rows.append(
            {
                "category": category,
                "shot": shot,
                "seed": seed,
                "sample_id": sample.sample_id,
                "defect_type": sample.defect_type,
                "image_label": sample.image_label,
                "final_image_score": f"{topk_mean(final_grid[idx], args.image_topk_ratio):.6f}",
                "evidence_app_topk": f"{topk_mean(e_app_grid[idx], args.image_topk_ratio):.6f}",
                "evidence_geo_topk": f"{topk_mean(e_geo_grid[idx], args.image_topk_ratio):.6f}",
                "evidence_xmod_topk": f"{topk_mean(e_xmod_grid[idx], args.image_topk_ratio):.6f}",
                "explainability_app_mean": f"{float(x_app_grid[idx].mean()):.6f}",
                "explainability_geo_mean": f"{float(x_geo_grid[idx].mean()):.6f}",
                "reliability_app_mean": f"{float(r_app_grid[idx].mean()):.6f}",
                "reliability_geo_mean": f"{float(r_geo_grid[idx].mean()):.6f}",
                "final_method": "support_calibrated",
            }
        )

    return metric_rows, prediction_rows


def summarize(metric_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_method: dict[str, list[dict[str, object]]] = {}
    for row in metric_rows:
        by_method.setdefault(str(row["method"]), []).append(row)
    summary = []
    metric_names = [
        "i_auroc",
        "p_auroc",
        "i_fpr95",
        "p_fpr95",
        "normal_image_fpr_at_anom95",
        "normal_patch_fpr_at_defect95",
        "normal_image_p95",
        "normal_patch_p95",
    ]
    for method, rows in sorted(by_method.items()):
        out: dict[str, object] = {"method": method, "runs": len(rows)}
        for key in metric_names:
            vals = np.asarray([float(r[key]) for r in rows], dtype=np.float32)
            vals = vals[np.isfinite(vals)]
            out[key] = float(vals.mean()) if vals.size else float("nan")
        summary.append(out)
    return summary


def report_markdown(config: dict, summary_rows: list[dict[str, object]]) -> str:
    lines = [
        "# Support-Calibrated Link Probe",
        "",
        "This probe adds an explicit evidence -> explainability -> reliability -> final score path.",
        "The current implementation is a minimum viable diagnostic, not a trained final network.",
        "",
        "## Config",
        "",
    ]
    for key, value in config.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Mean Metrics",
            "",
            "| Method | I-AUROC | P-AUROC | I-FPR95 | P-FPR95 | Normal image FPR@anom95 | Normal patch FPR@defect95 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            "| {method} | {i_auroc:.4f} | {p_auroc:.4f} | {i_fpr95:.4f} | {p_fpr95:.4f} | "
            "{normal_image_fpr_at_anom95:.4f} | {normal_patch_fpr_at_defect95:.4f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Method Meaning",
            "",
            "- `evidence_max`: defect-like evidence only.",
            "- `unexplained_max`: target-normal unexplainedness only.",
            "- `support_calibrated_no_reliability`: evidence times soft unexplainedness.",
            "- `support_calibrated_hardmax`: the previous hard max over calibrated sources.",
            "- `support_calibrated_weighted`: source-normalized, reliability-weighted fusion.",
            "- `support_calibrated`: selected final score from `--final-fusion`.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the support-calibrated evidence link probe.")
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\LAAAAAB\LAB-Paper\Paper-2\data\mvtec_3d\mvtec_3d_anomaly_detection"))
    parser.add_argument("--categories", nargs="+", default=["bagel", "cable_gland", "cookie", "dowel"])
    parser.add_argument("--shots", nargs="+", type=int, default=[4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--k-regions", type=int, default=16)
    parser.add_argument("--top-regions", type=int, default=2)
    parser.add_argument("--position-weight", type=float, default=2.0)
    parser.add_argument("--image-topk-ratio", type=float, default=0.05)
    parser.add_argument("--scale-source", choices=["support", "test"], default="support")
    parser.add_argument("--scale-percentile", type=float, default=95.0)
    parser.add_argument("--normal-score-percentile", type=float, default=95.0)
    parser.add_argument("--unexplainedness-power", type=float, default=1.0)
    parser.add_argument("--unexplainedness-floor", type=float, default=0.0)
    parser.add_argument("--reliability-power", type=float, default=0.5)
    parser.add_argument("--reliability-floor", type=float, default=None)
    parser.add_argument("--xmod-weight", type=float, default=0.5)
    parser.add_argument("--final-fusion", choices=["hardmax", "weighted", "source_max"], default="hardmax")
    parser.add_argument("--rgb-feature", choices=["handcrafted", "dinov2"], default="handcrafted")
    parser.add_argument("--dinov2-model", default="facebook/dinov2-small")
    parser.add_argument("--dinov2-image-size", type=int, default=224)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--distance-device", default="auto", choices=["auto", "cuda", "cpu", "numpy"])
    parser.add_argument("--distance-batch-size", type=int, default=4096)
    parser.add_argument("--max-test-per-type", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/support_calibrated_link"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir = args.cache_dir or (args.out_dir / "feature_cache")
    if args.reliability_floor is None:
        args.reliability_floor = 1.0 if args.rgb_feature == "dinov2" else 0.0

    dinov2_extractor = None
    if args.rgb_feature == "dinov2":
        dinov2_extractor = DINOv2RGBExtractor(args.dinov2_model, args.dinov2_image_size, args.device)

    config = {
        "data_root": str(args.data_root),
        "categories": args.categories,
        "shots": args.shots,
        "seeds": args.seeds,
        "grid": args.grid,
        "k_regions": args.k_regions,
        "top_regions": args.top_regions,
        "scale_source": args.scale_source,
        "scale_percentile": args.scale_percentile,
        "normal_score_percentile": args.normal_score_percentile,
        "unexplainedness_power": args.unexplainedness_power,
        "unexplainedness_floor": args.unexplainedness_floor,
        "reliability_power": args.reliability_power,
        "reliability_floor": args.reliability_floor,
        "xmod_weight": args.xmod_weight,
        "final_fusion": args.final_fusion,
        "rgb_feature": args.rgb_feature,
        "max_test_per_type": args.max_test_per_type,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
    }
    (args.out_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for category in args.categories:
        for shot in args.shots:
            for seed in args.seeds:
                print(f"[run] category={category} shot={shot} seed={seed}")
                rows, preds = run_one(args, category, shot, seed, dinov2_extractor)
                metric_rows.extend(rows)
                prediction_rows.extend(preds)

    summary_rows = summarize(metric_rows)
    write_csv(args.out_dir / "metrics_table.csv", metric_rows)
    write_csv(args.out_dir / "metrics_summary.csv", summary_rows)
    write_csv(args.out_dir / "predictions.csv", prediction_rows)
    (args.out_dir / "report.md").write_text(report_markdown(config, summary_rows), encoding="utf-8")
    print(f"[done] wrote {(args.out_dir / 'report.md').resolve()}")


if __name__ == "__main__":
    main()
