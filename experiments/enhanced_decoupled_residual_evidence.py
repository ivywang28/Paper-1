from __future__ import annotations

"""
Enhanced decoupled residual evidence modeling for innovation point 1.

Purpose:
Build and evaluate stronger RGB, Geo and Cross residual maps without image-level
fusion, gating, router logic, or test-label-based parameter selection. The
script reads residual outputs produced by run_residual_disentanglement.py and
optionally combines single-layer and multi-layer DINOv2 feature caches.

Example:
python experiments/enhanced_decoupled_residual_evidence.py \
  --single_input_dir outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe \
  --multi_input_dir outputs/residual_disentanglement_dinov2_multilayer_surface_adapter_vfilter_probe \
  --output_dir outputs/enhanced_decoupled_residual_evidence_probe \
  --k_shots 1 --groups_per_category_k 1
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from run_residual_disentanglement import compute_aupro, normalize_to_uint8  # noqa: E402
from run_targeted_geo_reconstruction import (  # noqa: E402
    aggregate_image_score,
    build_geo_variants,
    finite_mean,
    gt_topk_precision,
    load_npz_maps,
    pixel_auroc,
    positive_robust_z,
    read_csv,
    resolve_output_path,
    safe_auroc,
    safe_float,
    safe_int,
    support_like_normalize,
    topk_mask,
)
from stronger_decoupled_residuals import (  # noqa: E402
    component_filter,
    fit_relation_projection,
    linear_r2,
    relation_features,
    safe_corr,
    standardize_fit,
    tiny_kcentroids,
    topk_jaccard,
)


BRANCHES = ("rgb", "geo", "cross")
FINAL_VARIANTS = {
    "rgb": "H_rgb",
    "geo": "H_geo",
    "cross": "H_cross",
}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    seen = set(fieldnames)
    for row in rows[1:]:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def row_key(row: dict[str, str]) -> tuple[str, int, int, str, str]:
    return (
        row.get("category", ""),
        safe_int(row.get("k_shot")),
        safe_int(row.get("repeat_idx")),
        row.get("defect_type", ""),
        row.get("sample_id", ""),
    )


def group_key(row: dict[str, str]) -> tuple[str, int, int]:
    return (row.get("category", ""), safe_int(row.get("k_shot")), safe_int(row.get("repeat_idx")))


def selected_groups(rows: list[dict[str, str]], args: argparse.Namespace) -> list[list[dict[str, str]]]:
    k_filter = set(args.k_shots)
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        k = safe_int(row.get("k_shot"))
        if k_filter and k not in k_filter:
            continue
        grouped[group_key(row)].append(row)
    items = sorted(grouped.items(), key=lambda item: str(item[0]))
    if args.groups_per_category_k is None:
        groups = [parts for _key, parts in items]
    else:
        counts: dict[tuple[str, int], int] = defaultdict(int)
        groups = []
        for (category, k, _repeat), parts in items:
            if counts[(category, k)] >= args.groups_per_category_k:
                continue
            groups.append(parts)
            counts[(category, k)] += 1
    if args.max_groups is not None:
        groups = groups[: args.max_groups]
    return groups


def feature_cache_glob(cache_dir: Path, category: str, split: str, defect_type: str, sample_id: str) -> Path | None:
    matches = sorted(cache_dir.glob(f"{category}_{split}_{defect_type}_{sample_id}_*.npz"))
    return matches[0] if matches else None


def load_feature_payload(cache_dir: Path, category: str, split: str, defect_type: str, sample_id: str) -> dict[str, np.ndarray] | None:
    path = feature_cache_glob(cache_dir, category, split, defect_type, sample_id)
    if path is None:
        return None
    with np.load(path) as data:
        payload = {}
        for key in ("rgb_feat", "geo_feat", "patch_gt"):
            if key in data.files:
                payload[key] = data[key].astype(np.float32)
    return payload


def patch_neighbors(pos: int, grid: int, radius: int) -> list[int]:
    y, x = divmod(pos, grid)
    out = []
    for yy in range(max(0, y - radius), min(grid, y + radius + 1)):
        for xx in range(max(0, x - radius), min(grid, x + radius + 1)):
            out.append(yy * grid + xx)
    return out


def position_memory_distance_radius(
    support: np.ndarray,
    query: np.ndarray,
    grid: int,
    radius: int,
    mode: str,
    centroid_k: int,
) -> np.ndarray:
    patches = grid * grid
    out = np.zeros((patches,), dtype=np.float32)
    for pos in range(patches):
        neighbors = patch_neighbors(pos, grid, radius)
        ref = support[:, neighbors, :].reshape(-1, support.shape[-1])
        q = query[pos : pos + 1]
        if mode == "mean":
            ref = ref.mean(axis=0, keepdims=True)
        elif mode == "kcentroid" and ref.shape[0] > centroid_k:
            ref = tiny_kcentroids(ref.astype(np.float32), centroid_k)
        diff = ref.astype(np.float32) - q.astype(np.float32)
        out[pos] = float(np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0)).min())
    return out.reshape(grid, grid)


def support_leave_one_out_residuals(
    support: np.ndarray,
    grid: int,
    radius: int,
    mode: str,
    centroid_k: int,
) -> np.ndarray:
    if support.shape[0] < 2:
        return np.zeros((support.shape[0], grid, grid), dtype=np.float32)
    maps = []
    for idx in range(support.shape[0]):
        ref = np.delete(support, idx, axis=0)
        maps.append(position_memory_distance_radius(ref, support[idx], grid, radius, mode, centroid_k))
    return np.stack(maps, axis=0).astype(np.float32)


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    vals = values[np.isfinite(values)].astype(np.float32)
    if vals.size == 0:
        return 0.0, 1.0
    median = float(np.median(vals))
    mad = float(np.median(np.abs(vals - median)))
    return median, max(1.4826 * mad, float(vals.std(ddof=0)), 1e-6)


def support_calibrate(values: np.ndarray, support_values: np.ndarray, mode: str = "mad") -> np.ndarray:
    ref = support_values[np.isfinite(support_values)].astype(np.float32)
    if ref.size < 4:
        return values.astype(np.float32)
    if mode == "meanstd":
        center = float(ref.mean())
        scale = max(float(ref.std(ddof=0)), 1e-6)
    elif mode == "quantile":
        q95 = max(float(np.quantile(ref, 0.95)), 1e-6)
        out = values.astype(np.float32) / q95
        out[~np.isfinite(out)] = 0.0
        return np.maximum(out, 0.0).astype(np.float32)
    else:
        center, scale = robust_location_scale(ref)
    out = np.maximum((values.astype(np.float32) - center) / scale, 0.0)
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32)


def weak_decorrelate_cross(cross: np.ndarray, rgb: np.ndarray, geo: np.ndarray, valid: np.ndarray, beta: float) -> np.ndarray:
    mask = valid.astype(bool) & np.isfinite(cross) & np.isfinite(rgb) & np.isfinite(geo)
    if int(mask.sum()) < 8:
        return cross.astype(np.float32)
    target = cross[mask].reshape(-1).astype(np.float64)
    predictors = np.stack(
        [
            rgb[mask].reshape(-1).astype(np.float64),
            geo[mask].reshape(-1).astype(np.float64),
            np.ones(int(mask.sum()), dtype=np.float64),
        ],
        axis=1,
    )
    coef, *_ = np.linalg.lstsq(predictors, target, rcond=None)
    pred = np.zeros_like(cross, dtype=np.float32)
    pred[mask] = (predictors @ coef).astype(np.float32)
    residual = support_like_normalize(np.maximum(cross.astype(np.float32) - pred, 0.0), valid)
    out = (1.0 - beta) * cross.astype(np.float32) + beta * residual.astype(np.float32)
    return np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def local_feature_mean(features: np.ndarray, grid: int, radius: int) -> np.ndarray:
    if radius <= 0:
        return features.astype(np.float32)
    patches = grid * grid
    out = np.zeros_like(features, dtype=np.float32)
    for pos in range(patches):
        neighbors = patch_neighbors(pos, grid, radius)
        out[pos] = features[neighbors].mean(axis=0)
    return out


def relation_position_maps_for_group(
    group_rows: list[dict[str, str]],
    cache_dir: Path,
    grid: int,
    relation_dim: int,
    centroid_k: int,
    position_radius: int,
    local_radius: int,
    prefix: str,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    first = group_rows[0]
    category = first.get("category", "")
    support_ids = [sid for sid in str(first.get("support_samples", "")).split(";") if sid]
    payloads = [load_feature_payload(cache_dir, category, "train", "good", sid) for sid in support_ids]
    payloads = [p for p in payloads if p is not None and "rgb_feat" in p and "geo_feat" in p]
    if not payloads:
        return {}, {}

    support_rgb = np.stack([p["rgb_feat"] for p in payloads], axis=0).astype(np.float32)
    support_geo = np.stack([p["geo_feat"] for p in payloads], axis=0).astype(np.float32)
    rgb_mean, rgb_std = standardize_fit(support_rgb.reshape(-1, support_rgb.shape[-1]))
    geo_mean, geo_std = standardize_fit(support_geo.reshape(-1, support_geo.shape[-1]))
    support_rgb_z = ((support_rgb.reshape(-1, support_rgb.shape[-1]) - rgb_mean) / rgb_std).reshape(support_rgb.shape)
    support_geo_z = ((support_geo.reshape(-1, support_geo.shape[-1]) - geo_mean) / geo_std).reshape(support_geo.shape)

    rgb_basis, geo_basis, rgb_stats, geo_stats = fit_relation_projection(support_rgb, support_geo, relation_dim)
    support_relation = np.stack(
        [
            relation_features(support_rgb[i], support_geo[i], rgb_basis, geo_basis, rgb_stats, geo_stats)
            for i in range(support_rgb.shape[0])
        ],
        axis=0,
    )
    support_relation_local = np.stack(
        [local_feature_mean(support_relation[i], grid, local_radius) for i in range(support_relation.shape[0])],
        axis=0,
    )

    support_residuals = {
        f"{prefix}_rgb_position_memory": support_leave_one_out_residuals(
            support_rgb_z, grid, position_radius, "memory", centroid_k
        ),
        f"{prefix}_rgb_position_kcentroid": support_leave_one_out_residuals(
            support_rgb_z, grid, position_radius, "kcentroid", centroid_k
        ),
        f"{prefix}_cross_relation_position": support_leave_one_out_residuals(
            support_relation, grid, position_radius, "memory", centroid_k
        ),
        f"{prefix}_cross_relation_local": support_leave_one_out_residuals(
            support_relation_local, grid, position_radius, "memory", centroid_k
        ),
    }

    out: dict[str, dict[str, np.ndarray]] = {}
    for row in group_rows:
        payload = load_feature_payload(cache_dir, category, "test", row.get("defect_type", ""), row.get("sample_id", ""))
        if payload is None or "rgb_feat" not in payload or "geo_feat" not in payload:
            continue
        query_rgb = ((payload["rgb_feat"] - rgb_mean) / rgb_std).astype(np.float32)
        query_rel = relation_features(payload["rgb_feat"], payload["geo_feat"], rgb_basis, geo_basis, rgb_stats, geo_stats)
        query_rel_local = local_feature_mean(query_rel, grid, local_radius)
        key = "|".join(map(str, row_key(row)))
        out[key] = {
            f"{prefix}_rgb_position_memory": position_memory_distance_radius(
                support_rgb_z, query_rgb, grid, position_radius, "memory", centroid_k
            ),
            f"{prefix}_rgb_position_kcentroid": position_memory_distance_radius(
                support_rgb_z, query_rgb, grid, position_radius, "kcentroid", centroid_k
            ),
            f"{prefix}_cross_relation_position": position_memory_distance_radius(
                support_relation, query_rel, grid, position_radius, "memory", centroid_k
            ),
            f"{prefix}_cross_relation_local": position_memory_distance_radius(
                support_relation_local, query_rel_local, grid, position_radius, "memory", centroid_k
            ),
        }
    return out, support_residuals


def geo_confidence(maps: dict[str, np.ndarray]) -> np.ndarray:
    valid = maps["valid_mask"].astype(bool)
    boundary = np.clip(maps.get("boundary_distance_map", np.ones(valid.shape)).astype(np.float32), 0.0, 1.0)
    sparsity = np.clip(maps.get("point_sparsity_map", np.zeros(valid.shape)).astype(np.float32), 0.0, 1.0)
    curvature = positive_robust_z(maps.get("curvature_map", np.zeros(valid.shape)).astype(np.float32), valid)
    confidence = valid.astype(np.float32) * (0.30 + 0.70 * boundary) * (1.0 - 0.65 * sparsity)
    confidence *= 1.0 / (1.0 + 0.15 * curvature)
    return np.clip(confidence, 0.0, 1.0).astype(np.float32)


def geo_support_stability_for_group(
    group_rows: list[dict[str, str]],
    cache_dir: Path,
    grid: int,
) -> np.ndarray | None:
    first = group_rows[0]
    category = first.get("category", "")
    support_ids = [sid for sid in str(first.get("support_samples", "")).split(";") if sid]
    payloads = [load_feature_payload(cache_dir, category, "train", "good", sid) for sid in support_ids]
    payloads = [p for p in payloads if p is not None and "geo_feat" in p]
    if len(payloads) < 2:
        return None
    support_geo = np.stack([p["geo_feat"] for p in payloads], axis=0).astype(np.float32)
    variation = support_geo.std(axis=0).mean(axis=1).reshape(grid, grid)
    valid = np.isfinite(variation)
    norm = positive_robust_z(variation, valid)
    stability = 1.0 / (1.0 + norm)
    return np.clip(stability, 0.15, 1.0).astype(np.float32)


def add_base_variants(
    variants: dict[str, np.ndarray],
    maps: dict[str, np.ndarray],
    prefix: str,
) -> None:
    valid = maps["valid_mask"].astype(bool)
    geo_variants = build_geo_variants(maps)
    variants[f"{prefix}_rgb_raw"] = maps["R_rgb"].astype(np.float32)
    variants[f"{prefix}_rgb_robust_calibrated"] = support_like_normalize(maps["R_rgb"], valid)
    variants[f"{prefix}_rgb_component_refined"] = component_filter(variants[f"{prefix}_rgb_robust_calibrated"], valid)
    variants[f"{prefix}_geo_baseline"] = maps["R_geo"].astype(np.float32)
    variants[f"{prefix}_geo_multiscale"] = geo_variants["multiscale_surface_geo"]
    variants[f"{prefix}_geo_support_normalized"] = geo_variants["multiscale_support_norm_geo"]
    variants[f"{prefix}_geo_valid_confidence"] = (
        variants[f"{prefix}_geo_support_normalized"] * geo_confidence(maps)
    ).astype(np.float32)
    variants[f"{prefix}_geo_component_refined"] = component_filter(variants[f"{prefix}_geo_valid_confidence"], valid)
    variants[f"{prefix}_cross_raw"] = maps["R_cross"].astype(np.float32)
    variants[f"{prefix}_cross_robust_calibrated"] = support_like_normalize(maps["R_cross"], valid)
    variants[f"{prefix}_cross_component_refined"] = component_filter(variants[f"{prefix}_cross_robust_calibrated"], valid)


def choose_final_maps(variants: dict[str, np.ndarray], valid: np.ndarray, args: argparse.Namespace) -> dict[str, np.ndarray]:
    # Fixed support-only choices: no test GT is used here.
    rgb_key = "multi_rgb_position_memory" if "multi_rgb_position_memory" in variants else "single_rgb_position_memory"
    if rgb_key not in variants:
        rgb_key = "single_rgb_component_refined"
    if args.prefer_original_rgb and "single_rgb_component_refined" in variants:
        rgb_key = "single_rgb_component_refined"

    geo_key = "single_geo_support_stability_valid" if "single_geo_support_stability_valid" in variants else "single_geo_component_refined"
    cross_key = "multi_cross_raw" if "multi_cross_raw" in variants else "multi_cross_robust_calibrated"
    if args.prefer_cross_relation and "multi_cross_relation_local" in variants:
        cross_key = "multi_cross_relation_local"
    if cross_key not in variants:
        cross_key = "multi_cross_component_refined"
    if cross_key not in variants:
        cross_key = "single_cross_component_refined"

    h_rgb = variants[rgb_key].astype(np.float32)
    if args.use_safe_rgb_ensemble and "multi_rgb_component_refined" in variants:
        extra = variants["multi_rgb_component_refined"].astype(np.float32)
        vals = extra[valid & np.isfinite(extra)]
        tau = float(np.quantile(vals, args.safe_rgb_tau)) if vals.size else 1.0
        h_rgb = h_rgb + args.safe_rgb_alpha * np.maximum(extra - tau, 0.0)

    return {
        "H_rgb": h_rgb.astype(np.float32),
        "H_geo": variants[geo_key].astype(np.float32),
        "H_cross": variants[cross_key].astype(np.float32),
        "_rgb_source": np.asarray(rgb_key),
        "_geo_source": np.asarray(geo_key),
        "_cross_source": np.asarray(cross_key),
    }


def evaluate_map(scores: np.ndarray, gt: np.ndarray, valid: np.ndarray, label: int) -> dict[str, float]:
    return {
        "sample_pixel_auroc": pixel_auroc(scores, gt, valid),
        "top1_precision": gt_topk_precision(scores, gt, valid, 0.01) if label == 1 else float("nan"),
        "top5_precision": gt_topk_precision(scores, gt, valid, 0.05) if label == 1 else float("nan"),
        "top10_precision": gt_topk_precision(scores, gt, valid, 0.10) if label == 1 else float("nan"),
        "normal_false_response": float(np.nanmean(scores[valid])) if label == 0 and valid.any() else float("nan"),
        "valid_top5_score": aggregate_image_score(scores, valid, "valid_top5"),
    }


def save_enhanced_sample(
    out_dir: Path,
    row: dict[str, str],
    maps: dict[str, np.ndarray],
    variants: dict[str, np.ndarray],
    final_maps: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, str]:
    sample_dir = out_dir / "samples" / row.get("category", "") / f"k{row.get('k_shot')}" / f"repeat_{row.get('repeat_idx')}" / f"{row.get('defect_type')}_{row.get('sample_id')}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    npz_path = sample_dir / "enhanced_residual_maps.npz"
    save_payload = {
        "H_rgb": final_maps["H_rgb"],
        "H_geo": final_maps["H_geo"],
        "H_cross": final_maps["H_cross"],
        "R_rgb_raw": maps["R_rgb"],
        "R_geo_raw": maps["R_geo"],
        "R_cross_raw": maps["R_cross"],
        "gt_mask": maps["gt_mask"],
        "valid_mask": maps["valid_mask"],
        "rgb_image": maps["rgb_image"],
        "xyz_vis": maps["xyz_vis"],
        "rgb_source": final_maps["_rgb_source"],
        "geo_source": final_maps["_geo_source"],
        "cross_source": final_maps["_cross_source"],
    }
    for key in (
        "single_rgb_component_refined",
        "multi_rgb_component_refined",
        "single_geo_component_refined",
        "single_geo_support_stability_valid",
        "single_cross_component_refined",
        "multi_cross_component_refined",
        "multi_cross_relation_local",
    ):
        if key in variants:
            save_payload[key] = variants[key].astype(np.float32)
    np.savez_compressed(npz_path, **save_payload)

    if args.save_heatmaps:
        size = (maps["rgb_image"].shape[1], maps["rgb_image"].shape[0])
        Image.fromarray(maps["rgb_image"].astype(np.uint8), mode="RGB").save(sample_dir / "rgb.png")
        Image.fromarray(normalize_to_uint8(maps["xyz_vis"]), mode="L").save(sample_dir / "xyz_depth_vis.png")
        for name in ("H_rgb", "H_geo", "H_cross"):
            Image.fromarray(normalize_to_uint8(final_maps[name]), mode="L").resize(size, Image.Resampling.NEAREST).save(
                sample_dir / f"{name}.png"
            )
        Image.fromarray(normalize_to_uint8(maps["gt_mask"]), mode="L").resize(size, Image.Resampling.NEAREST).save(sample_dir / "gt_mask.png")
        Image.fromarray(normalize_to_uint8(maps["valid_mask"]), mode="L").resize(size, Image.Resampling.NEAREST).save(sample_dir / "valid_mask.png")
    return {"enhanced_npz_path": str(npz_path)}


def collect_enhanced_records(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[np.ndarray]]]]:
    single_rows = read_csv(args.single_input_dir / "residual_samples.csv")
    multi_rows = read_csv(args.multi_input_dir / "residual_samples.csv") if args.multi_input_dir else []
    multi_by_key = {row_key(row): row for row in multi_rows}
    layer_dirs = parse_layer_input_dirs(args.layer_input_dirs)
    layer_rows_by_key: dict[str, dict[tuple[str, int, int, str, str], dict[str, str]]] = {}
    for layer_name, layer_dir in layer_dirs.items():
        rows = read_csv(layer_dir / "residual_samples.csv")
        layer_rows_by_key[layer_name] = {row_key(row): row for row in rows}
    single_cache = args.single_feature_cache or (args.single_input_dir / "feature_cache")
    multi_cache = args.multi_feature_cache or ((args.multi_input_dir / "feature_cache") if args.multi_input_dir else None)

    all_records: list[dict[str, Any]] = []
    map_store: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: {"scores": [], "gt": [], "valid": []})

    for group_idx, group in enumerate(selected_groups(single_rows, args)):
        single_feature_maps, single_support = relation_position_maps_for_group(
            group,
            single_cache,
            args.grid,
            args.relation_dim,
            args.centroid_k,
            args.position_radius,
            args.local_relation_radius,
            "single",
        )
        multi_feature_maps: dict[str, dict[str, np.ndarray]] = {}
        multi_support: dict[str, np.ndarray] = {}
        if multi_cache is not None and multi_cache.exists():
            multi_feature_maps, multi_support = relation_position_maps_for_group(
                group,
                multi_cache,
                args.grid,
                args.relation_dim,
                args.centroid_k,
                args.position_radius,
                args.local_relation_radius,
                "multi",
            )
        stability = geo_support_stability_for_group(group, single_cache, args.grid)

        for row in group:
            npz_path = resolve_output_path(row.get("npz_path", ""), args.single_input_dir)
            if not npz_path.exists():
                continue
            maps = load_npz_maps(npz_path)
            valid = maps["valid_mask"].astype(bool)
            gt = maps["gt_mask"].astype(np.uint8)
            label = safe_int(row.get("image_label"))
            variants: dict[str, np.ndarray] = {}
            add_base_variants(variants, maps, "single")

            mrow = multi_by_key.get(row_key(row))
            if mrow is not None:
                mpath = resolve_output_path(mrow.get("npz_path", ""), args.multi_input_dir)
                if mpath.exists():
                    mmaps = load_npz_maps(mpath)
                    add_base_variants(variants, mmaps, "multi")
            for layer_name, keyed_rows in layer_rows_by_key.items():
                lrow = keyed_rows.get(row_key(row))
                if lrow is None:
                    continue
                lpath = resolve_output_path(lrow.get("npz_path", ""), layer_dirs[layer_name])
                if lpath.exists():
                    lmaps = load_npz_maps(lpath)
                    add_base_variants(variants, lmaps, layer_name)

            fkey = "|".join(map(str, row_key(row)))
            variants.update(single_feature_maps.get(fkey, {}))
            variants.update(multi_feature_maps.get(fkey, {}))
            for key, support_values in {**single_support, **multi_support}.items():
                if key in variants:
                    variants[f"{key}_support_mad"] = support_calibrate(variants[key], support_values, "mad")
                    variants[f"{key}_support_meanstd"] = support_calibrate(variants[key], support_values, "meanstd")
                    variants[f"{key}_support_quantile"] = support_calibrate(variants[key], support_values, "quantile")

            if stability is not None and "single_geo_valid_confidence" in variants:
                variants["single_geo_support_stability_valid"] = (
                    variants["single_geo_valid_confidence"] * stability
                ).astype(np.float32)
                variants["single_geo_support_stability_refined"] = component_filter(
                    variants["single_geo_support_stability_valid"], valid
                )
            if (
                "multi_cross_raw" in variants
                and "multi_rgb_position_memory" in variants
                and "single_geo_component_refined" in variants
            ):
                variants["multi_cross_weak_decorrelation"] = weak_decorrelate_cross(
                    variants["multi_cross_raw"],
                    variants["multi_rgb_position_memory"],
                    variants["single_geo_component_refined"],
                    valid,
                    args.cross_decorrelation_beta,
                )

            final_maps = choose_final_maps(variants, valid, args)
            saved = save_enhanced_sample(args.output_dir, row, maps, variants, final_maps, args)

            record: dict[str, Any] = {
                "category": row.get("category", ""),
                "k_shot": safe_int(row.get("k_shot")),
                "repeat_idx": safe_int(row.get("repeat_idx")),
                "seed": safe_int(row.get("seed")),
                "defect_type": row.get("defect_type", ""),
                "sample_id": row.get("sample_id", ""),
                "image_label": label,
                "support_samples": row.get("support_samples", ""),
                "single_npz_path": str(npz_path),
                **saved,
                "H_rgb_source": str(final_maps["_rgb_source"]),
                "H_geo_source": str(final_maps["_geo_source"]),
                "H_cross_source": str(final_maps["_cross_source"]),
            }
            for variant, scores in sorted(variants.items()):
                if scores.shape != gt.shape:
                    continue
                metrics = evaluate_map(scores, gt, valid, label)
                for key, value in metrics.items():
                    record[f"{variant}_{key}"] = value
                map_store[variant]["scores"].append(scores.astype(np.float32))
                map_store[variant]["gt"].append(gt)
                map_store[variant]["valid"].append(valid)
            for branch, final_key in FINAL_VARIANTS.items():
                scores = final_maps[final_key]
                metrics = evaluate_map(scores, gt, valid, label)
                for key, value in metrics.items():
                    record[f"{final_key}_{key}"] = value
                map_store[final_key]["scores"].append(scores.astype(np.float32))
                map_store[final_key]["gt"].append(gt)
                map_store[final_key]["valid"].append(valid)
            all_records.append(record)
        print(f"[progress] enhanced groups {group_idx + 1}", flush=True)
    return all_records, map_store


def summarize_maps(records: list[dict[str, Any]], map_store: dict[str, dict[str, list[np.ndarray]]]) -> list[dict[str, Any]]:
    rows = []
    labels = np.asarray([safe_int(row.get("image_label")) for row in records], dtype=np.uint8)
    for variant, store in sorted(map_store.items()):
        if not store["scores"]:
            continue
        scores = np.stack(store["scores"]).astype(np.float32)
        gt = np.stack(store["gt"]).astype(np.uint8)
        valid = np.stack(store["valid"]).astype(bool)
        mask = valid.reshape(-1)
        image_scores = np.asarray(
            [aggregate_image_score(scores[i], valid[i], "valid_top5") for i in range(scores.shape[0])],
            dtype=np.float32,
        )
        branch = "final" if variant.startswith("H_") else ("rgb" if "_rgb_" in variant else "geo" if "_geo_" in variant else "cross")
        rows.append(
            {
                "scope": "overall",
                "branch": branch,
                "variant": variant,
                "n_samples": scores.shape[0],
                "image_auroc": safe_auroc(labels, image_scores),
                "pixel_auroc": safe_auroc(gt.reshape(-1)[mask], scores.reshape(-1)[mask]),
                "aupro": compute_aupro(gt, scores, valid),
                "top1_precision": finite_mean(
                    safe_float(row.get(f"{variant}_top1_precision")) for row in records if safe_int(row.get("image_label")) == 1
                ),
                "top5_precision": finite_mean(
                    safe_float(row.get(f"{variant}_top5_precision")) for row in records if safe_int(row.get("image_label")) == 1
                ),
                "top10_precision": finite_mean(
                    safe_float(row.get(f"{variant}_top10_precision")) for row in records if safe_int(row.get("image_label")) == 1
                ),
                "normal_false_response": finite_mean(
                    safe_float(row.get(f"{variant}_normal_false_response")) for row in records if safe_int(row.get("image_label")) == 0
                ),
                "reaches_pixel_085": int(safe_auroc(gt.reshape(-1)[mask], scores.reshape(-1)[mask]) >= 0.85),
            }
        )
        by_cat: dict[str, list[int]] = defaultdict(list)
        for idx, record in enumerate(records):
            by_cat[str(record.get("category"))].append(idx)
        for cat, idxs in sorted(by_cat.items()):
            cat_scores = scores[idxs]
            cat_gt = gt[idxs]
            cat_valid = valid[idxs]
            cat_mask = cat_valid.reshape(-1)
            cat_labels = labels[idxs]
            cat_image = np.asarray(
                [aggregate_image_score(cat_scores[i], cat_valid[i], "valid_top5") for i in range(cat_scores.shape[0])],
                dtype=np.float32,
            )
            rows.append(
                {
                    "scope": "category",
                    "category": cat,
                    "branch": branch,
                    "variant": variant,
                    "n_samples": len(idxs),
                    "image_auroc": safe_auroc(cat_labels, cat_image),
                    "pixel_auroc": safe_auroc(cat_gt.reshape(-1)[cat_mask], cat_scores.reshape(-1)[cat_mask]),
                    "aupro": compute_aupro(cat_gt, cat_scores, cat_valid),
                    "top1_precision": finite_mean(
                        safe_float(records[i].get(f"{variant}_top1_precision")) for i in idxs if safe_int(records[i].get("image_label")) == 1
                    ),
                    "top5_precision": finite_mean(
                        safe_float(records[i].get(f"{variant}_top5_precision")) for i in idxs if safe_int(records[i].get("image_label")) == 1
                    ),
                    "top10_precision": finite_mean(
                        safe_float(records[i].get(f"{variant}_top10_precision")) for i in idxs if safe_int(records[i].get("image_label")) == 1
                    ),
                    "normal_false_response": finite_mean(
                        safe_float(records[i].get(f"{variant}_normal_false_response")) for i in idxs if safe_int(records[i].get("image_label")) == 0
                    ),
                    "reaches_pixel_085": int(
                        safe_auroc(cat_gt.reshape(-1)[cat_mask], cat_scores.reshape(-1)[cat_mask]) >= 0.85
                    ),
                }
            )
    return rows


def final_decoupling(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    for record in records:
        npz_path = Path(str(record["enhanced_npz_path"]))
        with np.load(npz_path) as data:
            rgb = data["H_rgb"].astype(np.float32)
            geo = data["H_geo"].astype(np.float32)
            cross = data["H_cross"].astype(np.float32)
            valid = data["valid_mask"].astype(bool)
            gt = data["gt_mask"].astype(np.uint8)
        rows.append(
            {
                "category": record["category"],
                "k_shot": record["k_shot"],
                "repeat_idx": record["repeat_idx"],
                "defect_type": record["defect_type"],
                "sample_id": record["sample_id"],
                "image_label": record["image_label"],
                "rgb_geo_pearson": safe_corr(rgb, geo, valid),
                "rgb_cross_pearson": safe_corr(rgb, cross, valid),
                "geo_cross_pearson": safe_corr(geo, cross, valid),
                "rgb_geo_spearman": safe_corr(rgb, geo, valid, spearman=True),
                "rgb_cross_spearman": safe_corr(rgb, cross, valid, spearman=True),
                "geo_cross_spearman": safe_corr(geo, cross, valid, spearman=True),
                "rgb_geo_top5_overlap": topk_jaccard(rgb, geo, valid, 0.05),
                "rgb_cross_top5_overlap": topk_jaccard(rgb, cross, valid, 0.05),
                "geo_cross_top5_overlap": topk_jaccard(geo, cross, valid, 0.05),
                "cross_r2_linear_rgb_geo": linear_r2(cross, [rgb, geo], valid),
                "cross_r2_nonlinear_rgb_geo": linear_r2(cross, [rgb, geo, rgb * geo, np.abs(rgb - geo)], valid),
                "cross_unique_hit": int(
                    safe_int(record.get("image_label")) == 1
                    and gt_topk_precision(cross, gt, valid, 0.05)
                    > max(gt_topk_precision(rgb, gt, valid, 0.05), gt_topk_precision(geo, gt, valid, 0.05), 0.0)
                ),
                "leakage_ratio": float(topk_mask(cross, ~valid, 0.05).sum() / max(int(topk_mask(cross, None, 0.05).sum()), 1)),
            }
        )
    summary_fields = [
        "rgb_geo_pearson",
        "rgb_cross_pearson",
        "geo_cross_pearson",
        "rgb_geo_spearman",
        "rgb_cross_spearman",
        "geo_cross_spearman",
        "rgb_geo_top5_overlap",
        "rgb_cross_top5_overlap",
        "geo_cross_top5_overlap",
        "cross_r2_linear_rgb_geo",
        "cross_r2_nonlinear_rgb_geo",
        "cross_unique_hit",
        "leakage_ratio",
    ]
    summary = [{"scope": "overall", **{f"{field}_mean": finite_mean(safe_float(row.get(field)) for row in rows) for field in summary_fields}}]
    return rows, summary


def failure_analysis(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failures = []
    for row in metric_rows:
        if row.get("scope") != "category" or str(row.get("variant")) not in {"H_rgb", "H_geo", "H_cross"}:
            continue
        pixel = safe_float(row.get("pixel_auroc"))
        aupro = safe_float(row.get("aupro"))
        if pixel >= 0.85 and aupro >= 0.70:
            continue
        branch = str(row.get("variant")).replace("H_", "")
        reason = "feature/prototype still weak"
        if branch == "geo":
            reason = "3D local geometry is still class-dependent; check depth validity, point sparsity and boundary noise"
        elif branch == "cross":
            reason = "relation residual localizes but region continuity/AUPRO is still weak"
        elif branch == "rgb":
            reason = "normal texture/edge false positives remain after support matching"
        failures.append(
            {
                "category": row.get("category"),
                "branch": branch,
                "pixel_auroc": pixel,
                "aupro": aupro,
                "top5_precision": safe_float(row.get("top5_precision")),
                "normal_false_response": safe_float(row.get("normal_false_response")),
                "likely_bottleneck": reason,
                "next_minimal_change": "increase normal support or run per-layer DINOv2 search" if branch == "rgb" else "improve 3D descriptor quality" if branch == "geo" else "strengthen local relation prototype",
            }
        )
    return failures


def save_case_visuals(records: list[dict[str, Any]], output_dir: Path, limit_per_type: int = 6) -> list[dict[str, Any]]:
    counts: dict[str, int] = defaultdict(int)
    rows = []
    for record in records:
        if safe_int(record.get("image_label")) != 1:
            continue
        with np.load(Path(str(record["enhanced_npz_path"]))) as data:
            rgb = data["H_rgb"].astype(np.float32)
            geo = data["H_geo"].astype(np.float32)
            cross = data["H_cross"].astype(np.float32)
            valid = data["valid_mask"].astype(bool)
            gt = data["gt_mask"].astype(np.uint8)
            rgb_img = data["rgb_image"].astype(np.uint8)
            xyz = data["xyz_vis"].astype(np.float32)
        precisions = {
            "rgb": gt_topk_precision(rgb, gt, valid, 0.05),
            "geo": gt_topk_precision(geo, gt, valid, 0.05),
            "cross": gt_topk_precision(cross, gt, valid, 0.05),
        }
        winner = max(precisions, key=precisions.get)
        if counts[winner] >= limit_per_type:
            continue
        panels = [
            ("RGB", rgb_img, True),
            ("Depth", xyz, False),
            ("GT", gt, False),
            ("H_rgb", rgb, False),
            ("H_geo", geo, False),
            ("H_cross", cross, False),
        ]
        sheet = Image.new("RGB", (150 * len(panels), 190), color=(255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        draw.text((4, 4), f"{winner}-dominant {record['category']} {record['defect_type']} {record['sample_id']}", fill=(0, 0, 0))
        for idx, (label, arr, is_rgb) in enumerate(panels):
            img = Image.fromarray(arr.astype(np.uint8), mode="RGB") if is_rgb else Image.fromarray(normalize_to_uint8(arr), mode="L").convert("RGB")
            img = img.resize((150, 150), Image.Resampling.BICUBIC if is_rgb else Image.Resampling.NEAREST)
            x = idx * 150
            sheet.paste(img, (x, 28))
            draw.text((x + 4, 178), label, fill=(0, 0, 0))
        out = output_dir / "case_visualizations" / winner / f"{counts[winner]:02d}_{record['category']}_{record['defect_type']}_{record['sample_id']}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out)
        rows.append(
            {
                "case_type": f"{winner}_dominant",
                "category": record["category"],
                "defect_type": record["defect_type"],
                "sample_id": record["sample_id"],
                "visual_path": str(out),
            }
        )
        counts[winner] += 1
        if all(counts[b] >= limit_per_type for b in BRANCHES):
            break
    return rows


def write_report(
    args: argparse.Namespace,
    metric_rows: list[dict[str, Any]],
    decoupling_summary: list[dict[str, Any]],
    failures: list[dict[str, Any]],
) -> None:
    def f(value: Any) -> str:
        val = safe_float(value)
        return "nan" if not np.isfinite(val) else f"{val:.4f}"

    overall = [row for row in metric_rows if row.get("scope") == "overall"]
    finals = {row["variant"]: row for row in overall if row.get("variant") in {"H_rgb", "H_geo", "H_cross"}}
    best_by_branch: dict[str, dict[str, Any]] = {}
    for branch in BRANCHES:
        candidates = [row for row in overall if row.get("branch") == branch or str(row.get("variant")).startswith(f"H_{branch}")]
        if candidates:
            best_by_branch[branch] = max(candidates, key=lambda row: safe_float(row.get("pixel_auroc")))
    dec = decoupling_summary[0] if decoupling_summary else {}
    max_corr = max(
        safe_float(dec.get("rgb_geo_pearson_mean")),
        safe_float(dec.get("rgb_cross_pearson_mean")),
        safe_float(dec.get("geo_cross_pearson_mean")),
    )
    max_overlap = max(
        safe_float(dec.get("rgb_geo_top5_overlap_mean")),
        safe_float(dec.get("rgb_cross_top5_overlap_mean")),
        safe_float(dec.get("geo_cross_top5_overlap_mean")),
    )
    lines = [
        "# Enhanced Decoupled Residual Evidence Report",
        "",
        "## Final H Maps",
        "| Branch | Variant | Image AUROC | Pixel AUROC | AUPRO | Top5 precision | Reaches pixel 0.85 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in ("H_rgb", "H_geo", "H_cross"):
        row = finals.get(variant, {})
        lines.append(
            f"| {variant} | {row.get('variant','NA')} | {f(row.get('image_auroc'))} | {f(row.get('pixel_auroc'))} | "
            f"{f(row.get('aupro'))} | {f(row.get('top5_precision'))} | {row.get('reaches_pixel_085','')} |"
        )
    lines.extend(
        [
            "",
            "## Best Ablation By Branch",
            "| Branch | Best Variant | Pixel AUROC | AUPRO | Top5 precision |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for branch in BRANCHES:
        row = best_by_branch.get(branch, {})
        lines.append(
            f"| {branch} | {row.get('variant','NA')} | {f(row.get('pixel_auroc'))} | "
            f"{f(row.get('aupro'))} | {f(row.get('top5_precision'))} |"
        )
    lines.extend(
        [
            "",
            "## Decoupling",
            f"- Max Pearson correlation: {f(max_corr)}",
            f"- Max top5 overlap: {f(max_overlap)}",
            f"- Cross linear R2 from RGB+Geo: {f(dec.get('cross_r2_linear_rgb_geo_mean'))}",
            f"- Cross nonlinear R2 from RGB+Geo: {f(dec.get('cross_r2_nonlinear_rgb_geo_mean'))}",
            f"- Cross unique hit ratio: {f(dec.get('cross_unique_hit_mean'))}",
            f"- Leakage ratio: {f(dec.get('leakage_ratio_mean'))}",
            "",
            "## Failure Analysis",
        ]
    )
    if failures:
        for row in failures[:20]:
            lines.append(
                f"- {row['branch']} / {row['category']}: pixel={f(row['pixel_auroc'])}, AUPRO={f(row['aupro'])}. "
                f"Likely bottleneck: {row['likely_bottleneck']}."
            )
    else:
        lines.append("- No branch/category failure under the requested thresholds in this subset.")
    lines.extend(
        [
            "",
            "## Judgment",
        ]
    )
    final_pixels = [safe_float(finals.get(v, {}).get("pixel_auroc")) for v in ("H_rgb", "H_geo", "H_cross")]
    final_aupros = [safe_float(finals.get(v, {}).get("aupro")) for v in ("H_rgb", "H_geo", "H_cross")]
    if all(v >= 0.85 for v in final_pixels) and all(v >= 0.70 for v in final_aupros) and max_corr <= 0.45:
        lines.append("The current enhanced innovation-1 result satisfies the strong residual-evidence target on this subset.")
    elif max_corr <= 0.45 and safe_float(dec.get("cross_r2_linear_rgb_geo_mean")) <= 0.35:
        lines.append("The current enhanced innovation-1 result keeps functional decoupling, but at least one branch has not reached the 0.85/0.70 target yet.")
    else:
        lines.append("The current enhanced innovation-1 result still needs decoupling control or branch redesign.")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (args.output_dir / "enhanced_decoupled_residual_evidence_report.md").write_text("\n".join(lines), encoding="utf-8")
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run enhanced decoupled residual evidence ablation for innovation point 1.")
    parser.add_argument("--single_input_dir", type=Path, required=True)
    parser.add_argument("--multi_input_dir", type=Path, default=None)
    parser.add_argument("--single_feature_cache", type=Path, default=None)
    parser.add_argument("--multi_feature_cache", type=Path, default=None)
    parser.add_argument(
        "--layer_input_dirs",
        nargs="*",
        default=[],
        help="Optional per-layer result dirs as name=path, e.g. layer6=outputs/dinov2_layer6 layer9=outputs/dinov2_layer9.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--k_shots", nargs="+", type=int, default=[1])
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--relation_dim", type=int, default=32)
    parser.add_argument("--centroid_k", type=int, default=3)
    parser.add_argument("--position_radius", type=int, default=1)
    parser.add_argument("--local_relation_radius", type=int, default=1)
    parser.add_argument("--safe_rgb_alpha", type=float, default=0.2)
    parser.add_argument("--safe_rgb_tau", type=float, default=0.95)
    parser.add_argument("--cross_decorrelation_beta", type=float, default=0.10)
    parser.add_argument("--use_safe_rgb_ensemble", action="store_true")
    parser.add_argument("--prefer_original_rgb", action="store_true")
    parser.add_argument("--prefer_cross_relation", action="store_true")
    parser.add_argument("--groups_per_category_k", type=int, default=None)
    parser.add_argument("--max_groups", type=int, default=None)
    parser.add_argument("--save_heatmaps", action="store_true")
    return parser.parse_args(argv)


def parse_layer_input_dirs(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Layer input dir must be formatted as name=path, got {item!r}")
        name, raw_path = item.split("=", 1)
        safe_name = name.strip().replace("-", "_")
        if not safe_name:
            raise ValueError(f"Layer input dir name is empty in {item!r}")
        out[safe_name] = Path(raw_path)
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, map_store = collect_enhanced_records(args)
    metric_rows = summarize_maps(records, map_store)
    decoupling_rows, decoupling_summary = final_decoupling(records)
    failures = failure_analysis(metric_rows)
    case_rows = save_case_visuals(records, args.output_dir)
    write_csv(args.output_dir / "enhanced_sample_metrics.csv", records)
    write_csv(args.output_dir / "enhanced_ablation_metrics.csv", metric_rows)
    write_csv(args.output_dir / "enhanced_decoupling_metrics.csv", decoupling_rows)
    write_csv(args.output_dir / "enhanced_decoupling_summary.csv", decoupling_summary)
    write_csv(args.output_dir / "enhanced_failure_analysis.csv", failures)
    write_csv(args.output_dir / "enhanced_case_visualizations.csv", case_rows)
    write_report(args, metric_rows, decoupling_summary, failures)
    print(f"[done] wrote {args.output_dir / 'enhanced_ablation_metrics.csv'}")
    print(f"[done] wrote {args.output_dir / 'enhanced_decoupled_residual_evidence_report.md'}")


if __name__ == "__main__":
    main()
