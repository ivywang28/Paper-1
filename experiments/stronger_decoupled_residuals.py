from __future__ import annotations

"""
Stronger decoupled residual evidence modeling for innovation point 1.

This script strengthens and evaluates RGB, Geo and Cross residual maps without
performing image-level fusion, gating or routing. It reads outputs from
run_residual_disentanglement.py, reconstructs normal-support prototypes from
feature_cache when available, and writes branch-wise ablation metrics.

Example:
python experiments/stronger_decoupled_residuals.py \
  --input_dir outputs/residual_disentanglement_dinov2_surface_adapter_vfilter \
  --output_dir outputs/stronger_decoupled_residuals_dinov2_vfilter

Smoke example:
python experiments/stronger_decoupled_residuals.py \
  --input_dir outputs/residual_disentanglement_dinov2_surface_adapter_vfilter \
  --output_dir outputs/stronger_decoupled_residuals_smoke \
  --max_groups 2 --bootstrap_iters 100
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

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
    finite_std,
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
    surface_feature_stack,
    topk_mask,
    topk_compactness,
    write_csv,
)

BRANCHES = ("rgb", "geo", "cross")
PRIMARY_VARIANTS = {
    "rgb": "rgb_position_memory",
    "geo": "geo_multiscale_support_norm",
    "cross": "cross_relation_position",
}
MAP_VARIANT_SPECS = [
    ("rgb", "rgb_raw"),
    ("rgb", "rgb_support_norm"),
    ("rgb", "rgb_component_refined"),
    ("geo", "geo_baseline"),
    ("geo", "geo_multiscale"),
    ("geo", "geo_multiscale_support_norm"),
    ("geo", "geo_valid_suppression"),
    ("geo", "geo_surface_components"),
    ("geo", "geo_component_refined"),
    ("cross", "cross_raw"),
    ("cross", "cross_support_norm"),
    ("cross", "cross_component_refined"),
]
FEATURE_VARIANT_SPECS = [
    ("rgb", "rgb_position_memory"),
    ("rgb", "rgb_position_kcentroid"),
    ("cross", "cross_relation_position"),
]
ALL_VARIANT_SPECS = MAP_VARIANT_SPECS + FEATURE_VARIANT_SPECS


def rankdata(values: np.ndarray) -> np.ndarray:
    vals = values.astype(np.float64)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(vals.size, dtype=np.float64)
    ranks[order] = np.arange(vals.size, dtype=np.float64)
    return ranks


def safe_corr(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None, spearman: bool = False) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if valid is not None:
        mask &= valid.astype(bool)
    av = a[mask].astype(np.float64).reshape(-1)
    bv = b[mask].astype(np.float64).reshape(-1)
    if av.size < 2:
        return float("nan")
    if spearman:
        av = rankdata(av)
        bv = rankdata(bv)
    if float(av.std()) <= 1e-12 or float(bv.std()) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(av, bv)[0, 1])


def linear_r2(target: np.ndarray, predictors: list[np.ndarray], valid: np.ndarray | None = None) -> float:
    mask = np.isfinite(target)
    for pred in predictors:
        mask &= np.isfinite(pred)
    if valid is not None:
        mask &= valid.astype(bool)
    y = target[mask].astype(np.float64).reshape(-1)
    if y.size < len(predictors) + 2 or float(y.std()) <= 1e-12:
        return float("nan")
    x = np.stack([pred[mask].astype(np.float64).reshape(-1) for pred in predictors], axis=1)
    x = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - float(y.mean())) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def topk_jaccard(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None, ratio: float = 0.05) -> float:
    ma = topk_mask(a, valid, ratio)
    mb = topk_mask(b, valid, ratio)
    union = int((ma | mb).sum())
    if union == 0:
        return float("nan")
    return float((ma & mb).sum() / union)


def component_filter(values: np.ndarray, valid: np.ndarray, topk_ratio: float = 0.05, min_area: int = 2) -> np.ndarray:
    top = topk_mask(values, valid, topk_ratio)
    # Small 16x16 maps: remove isolated top-response singletons, keep all other values.
    keep = np.zeros(top.shape, dtype=bool)
    seen = np.zeros(top.shape, dtype=bool)
    h, w = top.shape
    for y in range(h):
        for x in range(w):
            if not top[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            coords: list[tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                coords.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and top[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(coords) >= min_area:
                yy, xx = zip(*coords)
                keep[np.asarray(yy), np.asarray(xx)] = True
    out = values.astype(np.float32).copy()
    out[top & ~keep] *= 0.25
    return out


def confidence_from_surface(maps: dict[str, np.ndarray]) -> np.ndarray:
    valid = maps["valid_mask"].astype(bool)
    boundary = np.clip(maps.get("boundary_distance_map", np.ones(valid.shape)).astype(np.float32), 0.0, 1.0)
    sparsity = np.clip(maps.get("point_sparsity_map", np.zeros(valid.shape)).astype(np.float32), 0.0, 1.0)
    conf = valid.astype(np.float32) * (0.35 + 0.65 * boundary) * (1.0 - 0.70 * sparsity)
    return np.clip(conf, 0.0, 1.0).astype(np.float32)


def build_map_variants(maps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    valid = maps["valid_mask"].astype(bool)
    geo = build_geo_variants(maps)
    surface = surface_feature_stack(maps)
    surface_components = positive_robust_z(
        0.22 * surface[..., 0]
        + 0.22 * surface[..., 1]
        + 0.18 * surface[..., 2]
        + 0.18 * surface[..., 3]
        + 0.20 * surface[..., 5],
        valid,
    )
    geo_conf = confidence_from_surface(maps)
    rgb_norm = support_like_normalize(maps["R_rgb"], valid)
    cross_norm = support_like_normalize(maps["R_cross"], valid)
    geo_ms = geo["multiscale_surface_geo"]
    geo_ms_norm = geo["multiscale_support_norm_geo"]
    return {
        "rgb_raw": maps["R_rgb"].astype(np.float32),
        "rgb_support_norm": rgb_norm,
        "rgb_component_refined": component_filter(rgb_norm, valid),
        "geo_baseline": maps["R_geo"].astype(np.float32),
        "geo_multiscale": geo_ms,
        "geo_multiscale_support_norm": geo_ms_norm,
        "geo_valid_suppression": (geo_ms_norm * geo_conf).astype(np.float32),
        "geo_surface_components": surface_components,
        "geo_component_refined": component_filter(geo_ms_norm * geo_conf, valid),
        "cross_raw": maps["R_cross"].astype(np.float32),
        "cross_support_norm": cross_norm,
        "cross_component_refined": component_filter(cross_norm, valid),
    }


def feature_cache_glob(cache_dir: Path, category: str, split: str, defect_type: str, sample_id: str) -> Path | None:
    pattern = f"{category}_{split}_{defect_type}_{sample_id}_*.npz"
    matches = sorted(cache_dir.glob(pattern))
    return matches[0] if matches else None


def load_feature_payload(cache_dir: Path, category: str, split: str, defect_type: str, sample_id: str) -> dict[str, np.ndarray] | None:
    path = feature_cache_glob(cache_dir, category, split, defect_type, sample_id)
    if path is None:
        return None
    with np.load(path) as data:
        return {key: data[key].astype(np.float32) for key in ("rgb_feat", "geo_feat", "patch_gt") if key in data.files}


def standardize_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = values.mean(axis=0, keepdims=True).astype(np.float32)
    std = values.std(axis=0, keepdims=True).astype(np.float32)
    return mean, np.maximum(std, 1e-6)


def position_memory_distance(support: np.ndarray, query: np.ndarray, grid: int, mode: str = "memory", k: int = 3) -> np.ndarray:
    n_support, patches, dim = support.shape
    out = np.zeros((patches,), dtype=np.float32)
    for pos in range(patches):
        ref = support[:, pos, :]
        q = query[pos : pos + 1, :]
        if mode == "mean":
            centroids = ref.mean(axis=0, keepdims=True)
        elif mode == "kcentroid" and n_support > k:
            centroids = tiny_kcentroids(ref, k)
        else:
            centroids = ref
        diff = centroids - q
        out[pos] = float(np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0)).min())
    return out.reshape(grid, grid)


def tiny_kcentroids(values: np.ndarray, k: int) -> np.ndarray:
    if values.shape[0] <= k:
        return values.astype(np.float32)
    centroids = [values[0]]
    for _ in range(1, k):
        dist = np.min(
            np.stack([np.sum((values - c[None, :]) ** 2, axis=1) for c in centroids], axis=0),
            axis=0,
        )
        centroids.append(values[int(np.argmax(dist))])
    cent = np.stack(centroids, axis=0).astype(np.float32)
    for _ in range(4):
        dist = np.stack([np.sum((values - c[None, :]) ** 2, axis=1) for c in cent], axis=1)
        labels = np.argmin(dist, axis=1)
        for idx in range(cent.shape[0]):
            if np.any(labels == idx):
                cent[idx] = values[labels == idx].mean(axis=0)
    return cent


def fit_relation_projection(support_rgb: np.ndarray, support_geo: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rgb_flat = support_rgb.reshape(-1, support_rgb.shape[-1])
    geo_flat = support_geo.reshape(-1, support_geo.shape[-1])
    rgb_mean, rgb_std = standardize_fit(rgb_flat)
    geo_mean, geo_std = standardize_fit(geo_flat)
    rgb_z = (rgb_flat - rgb_mean) / rgb_std
    geo_z = (geo_flat - geo_mean) / geo_std
    cross = (rgb_z.T @ geo_z) / max(rgb_z.shape[0] - 1, 1)
    try:
        u, _s, vt = np.linalg.svd(cross, full_matrices=False)
    except np.linalg.LinAlgError:
        u = np.eye(rgb_z.shape[1], min(dim, rgb_z.shape[1], geo_z.shape[1]), dtype=np.float32)
        vt = np.eye(min(dim, rgb_z.shape[1], geo_z.shape[1]), geo_z.shape[1], dtype=np.float32)
    out_dim = max(1, min(dim, u.shape[1], vt.shape[0]))
    return (
        u[:, :out_dim].astype(np.float32),
        vt.T[:, :out_dim].astype(np.float32),
        np.concatenate([rgb_mean, rgb_std], axis=0).astype(np.float32),
        np.concatenate([geo_mean, geo_std], axis=0).astype(np.float32),
    )


def relation_features(rgb: np.ndarray, geo: np.ndarray, rgb_basis: np.ndarray, geo_basis: np.ndarray, rgb_stats: np.ndarray, geo_stats: np.ndarray) -> np.ndarray:
    rgb_mean, rgb_std = rgb_stats[:1], rgb_stats[1:]
    geo_mean, geo_std = geo_stats[:1], geo_stats[1:]
    rgb_proj = ((rgb - rgb_mean) / rgb_std) @ rgb_basis
    geo_proj = ((geo - geo_mean) / geo_std) @ geo_basis
    rgb_norm = rgb_proj / np.maximum(np.linalg.norm(rgb_proj, axis=1, keepdims=True), 1e-6)
    geo_norm = geo_proj / np.maximum(np.linalg.norm(geo_proj, axis=1, keepdims=True), 1e-6)
    cos = np.sum(rgb_norm * geo_norm, axis=1, keepdims=True)
    return np.concatenate([np.abs(rgb_proj - geo_proj), rgb_proj * geo_proj, cos], axis=1).astype(np.float32)


def feature_variants_for_group(
    group_rows: list[dict[str, str]],
    cache_dir: Path,
    grid: int,
    relation_dim: int,
    centroid_k: int,
) -> dict[str, dict[str, np.ndarray]]:
    first = group_rows[0]
    category = first["category"]
    support_ids = str(first.get("support_samples", "")).split(";")
    support_payloads = [
        load_feature_payload(cache_dir, category, "train", "good", sid)
        for sid in support_ids
        if sid
    ]
    support_payloads = [p for p in support_payloads if p is not None and "rgb_feat" in p and "geo_feat" in p]
    if not support_payloads:
        return {}
    support_rgb = np.stack([p["rgb_feat"] for p in support_payloads], axis=0)
    support_geo = np.stack([p["geo_feat"] for p in support_payloads], axis=0)
    rgb_mean, rgb_std = standardize_fit(support_rgb.reshape(-1, support_rgb.shape[-1]))
    support_rgb_z = ((support_rgb.reshape(-1, support_rgb.shape[-1]) - rgb_mean) / rgb_std).reshape(support_rgb.shape)
    rgb_basis, geo_basis, rgb_stats, geo_stats = fit_relation_projection(support_rgb, support_geo, relation_dim)
    support_relation = np.stack(
        [
            relation_features(support_rgb[i], support_geo[i], rgb_basis, geo_basis, rgb_stats, geo_stats)
            for i in range(support_rgb.shape[0])
        ],
        axis=0,
    )
    out: dict[str, dict[str, np.ndarray]] = {}
    for row in group_rows:
        payload = load_feature_payload(cache_dir, category, "test", row["defect_type"], row["sample_id"])
        if payload is None or "rgb_feat" not in payload or "geo_feat" not in payload:
            continue
        query_rgb = ((payload["rgb_feat"] - rgb_mean) / rgb_std).astype(np.float32)
        query_rel = relation_features(payload["rgb_feat"], payload["geo_feat"], rgb_basis, geo_basis, rgb_stats, geo_stats)
        key = f"{category}|{row['k_shot']}|{row['repeat_idx']}|{row['defect_type']}|{row['sample_id']}"
        out[key] = {
            "rgb_position_memory": position_memory_distance(support_rgb_z, query_rgb, grid, mode="memory"),
            "rgb_position_kcentroid": position_memory_distance(support_rgb_z, query_rgb, grid, mode="kcentroid", k=centroid_k),
            "cross_relation_position": position_memory_distance(support_relation, query_rel, grid, mode="memory"),
        }
    return out


def group_rows(
    rows: list[dict[str, str]],
    k_shots: set[int],
    max_groups: int | None,
    groups_per_category: int | None,
    groups_per_category_k: int | None,
) -> list[list[dict[str, str]]]:
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        k = safe_int(row.get("k_shot"))
        if k_shots and k not in k_shots:
            continue
        grouped[(row.get("category", ""), k, safe_int(row.get("repeat_idx")))].append(row)
    sorted_items = sorted(grouped.items(), key=lambda item: str(item[0]))
    if groups_per_category_k is not None:
        counts_ck: dict[tuple[str, int], int] = defaultdict(int)
        groups = []
        for (category, k, _repeat), parts in sorted_items:
            if counts_ck[(category, k)] >= groups_per_category_k:
                continue
            groups.append(parts)
            counts_ck[(category, k)] += 1
    elif groups_per_category is not None:
        counts: dict[str, int] = defaultdict(int)
        groups = []
        for (category, _k, _repeat), parts in sorted_items:
            if counts[category] >= groups_per_category:
                continue
            groups.append(parts)
            counts[category] += 1
    else:
        groups = [parts for _key, parts in sorted_items]
    return groups[:max_groups] if max_groups is not None else groups


def collect_records(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[np.ndarray]]]]:
    manifest = read_csv(args.input_dir / "residual_samples.csv")
    cache_dir = args.feature_cache or (args.input_dir / "feature_cache")
    records: list[dict[str, Any]] = []
    map_store = {variant: {"scores": [], "gt": [], "valid": []} for _branch, variant in ALL_VARIANT_SPECS}
    for group_idx, group in enumerate(
        group_rows(manifest, set(args.k_shots), args.max_groups, args.groups_per_category, args.groups_per_category_k)
    ):
        feature_maps = feature_variants_for_group(group, cache_dir, args.grid, args.relation_dim, args.centroid_k)
        for row in group:
            npz_path = resolve_output_path(row.get("npz_path", ""), args.input_dir)
            if not npz_path.exists():
                continue
            maps = load_npz_maps(npz_path)
            valid = maps["valid_mask"].astype(bool)
            gt = maps["gt_mask"].astype(np.uint8)
            variants = build_map_variants(maps)
            feature_key = f"{row['category']}|{row['k_shot']}|{row['repeat_idx']}|{row['defect_type']}|{row['sample_id']}"
            variants.update(feature_maps.get(feature_key, {}))
            record: dict[str, Any] = {
                "category": row.get("category", ""),
                "k_shot": safe_int(row.get("k_shot")),
                "repeat_idx": safe_int(row.get("repeat_idx")),
                "seed": safe_int(row.get("seed")),
                "defect_type": row.get("defect_type", ""),
                "sample_id": row.get("sample_id", ""),
                "image_label": safe_int(row.get("image_label")),
                "npz_path": str(npz_path),
                "support_samples": row.get("support_samples", ""),
                "available_feature_variants": ";".join(sorted(set(variants) & {v for _b, v in FEATURE_VARIANT_SPECS})),
            }
            for branch, variant in ALL_VARIANT_SPECS:
                if variant not in variants:
                    continue
                scores = variants[variant].astype(np.float32)
                record[f"{variant}_top1_precision"] = gt_topk_precision(scores, gt, valid, 0.01)
                record[f"{variant}_top5_precision"] = gt_topk_precision(scores, gt, valid, 0.05)
                record[f"{variant}_top10_precision"] = gt_topk_precision(scores, gt, valid, 0.10)
                record[f"{variant}_pixel_auroc_sample"] = pixel_auroc(scores, gt, valid)
                record[f"{variant}_normal_fp_area"] = float(topk_mask(scores, valid, 0.05).sum() / max(int(valid.sum()), 1)) if record["image_label"] == 0 else 0.0
                record[f"{variant}_valid_top5_score"] = aggregate_image_score(scores, valid, "valid_top5")
                record[f"{variant}_compactness"] = topk_compactness(scores, valid, 0.05)
                map_store[variant]["scores"].append(scores)
                map_store[variant]["gt"].append(gt)
                map_store[variant]["valid"].append(valid)
            # Primary maps for decoupling diagnostics.
            for branch, variant in PRIMARY_VARIANTS.items():
                if variant in variants:
                    record[f"primary_{branch}_variant"] = variant
                    record[f"primary_{branch}_map_index"] = len(map_store[variant]["scores"]) - 1
            records.append(record)
        print(f"[progress] groups {group_idx + 1}", flush=True)
    return records, map_store


def summarize_variant_metrics(records: list[dict[str, Any]], map_store: dict[str, dict[str, list[np.ndarray]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    overall_pixel: dict[str, dict[str, float]] = {}
    for _branch, variant in ALL_VARIANT_SPECS:
        store = map_store.get(variant, {})
        if not store or not store.get("scores"):
            continue
        scores = np.stack(store["scores"], axis=0).astype(np.float32)
        gt = np.stack(store["gt"], axis=0).astype(np.uint8)
        valid = np.stack(store["valid"], axis=0).astype(bool)
        mask = valid.reshape(-1)
        overall_pixel[variant] = {
            "pixel_auroc": safe_auroc(gt.reshape(-1)[mask], scores.reshape(-1)[mask]),
            "aupro": compute_aupro(gt, scores, valid),
        }
    scopes = ("overall", "category", "k_shot", "category_k_shot")
    for scope in scopes:
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            if scope == "overall":
                key = ("OVERALL", "ALL")
            elif scope == "category":
                key = (record["category"], "ALL")
            elif scope == "k_shot":
                key = ("ALL", record["k_shot"])
            else:
                key = (record["category"], record["k_shot"])
            grouped[key].append(record)
        for key, parts in sorted(grouped.items(), key=lambda item: str(item[0])):
            for branch, variant in ALL_VARIANT_SPECS:
                available = [row for row in parts if f"{variant}_top5_precision" in row]
                if not available:
                    continue
                pixel = overall_pixel.get(variant, {}).get("pixel_auroc", float("nan")) if scope == "overall" else float("nan")
                aupro = overall_pixel.get(variant, {}).get("aupro", float("nan")) if scope == "overall" else float("nan")
                rows.append(
                    {
                        "scope": scope,
                        "category": key[0],
                        "k_shot": key[1],
                        "branch": branch,
                        "variant": variant,
                        "n_samples": len(available),
                        "pixel_auroc": pixel,
                        "aupro": aupro,
                        "sample_pixel_auroc_mean": finite_mean(safe_float(row.get(f"{variant}_pixel_auroc_sample")) for row in available if safe_int(row.get("image_label")) == 1),
                        "gt_top1_precision": finite_mean(safe_float(row.get(f"{variant}_top1_precision")) for row in available if safe_int(row.get("image_label")) == 1),
                        "gt_top5_precision": finite_mean(safe_float(row.get(f"{variant}_top5_precision")) for row in available if safe_int(row.get("image_label")) == 1),
                        "gt_top10_precision": finite_mean(safe_float(row.get(f"{variant}_top10_precision")) for row in available if safe_int(row.get("image_label")) == 1),
                        "normal_fp_area": finite_mean(safe_float(row.get(f"{variant}_normal_fp_area")) for row in available if safe_int(row.get("image_label")) == 0),
                        "valid_top5_score_mean": finite_mean(safe_float(row.get(f"{variant}_valid_top5_score")) for row in available),
                        "support_seed_score_std": finite_std(safe_float(row.get(f"{variant}_valid_top5_score")) for row in available),
                    }
                )
    return rows


def summarize_decoupling(records: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    max_records = records[: args.max_decoupling_samples] if args.max_decoupling_samples else records
    for row in max_records:
        maps = load_npz_maps(Path(str(row["npz_path"])))
        variants = build_map_variants(maps)
        if not all(v in variants for v in ("rgb_component_refined", "geo_multiscale_support_norm", "cross_component_refined")):
            continue
        valid = maps["valid_mask"].astype(bool)
        rgb = variants["rgb_component_refined"]
        geo = variants["geo_multiscale_support_norm"]
        cross = variants["cross_component_refined"]
        rows.append(
            {
                "category": row["category"],
                "k_shot": row["k_shot"],
                "repeat_idx": row["repeat_idx"],
                "defect_type": row["defect_type"],
                "sample_id": row["sample_id"],
                "rgb_geo_pearson": safe_corr(rgb, geo, valid),
                "rgb_cross_pearson": safe_corr(rgb, cross, valid),
                "geo_cross_pearson": safe_corr(geo, cross, valid),
                "rgb_geo_spearman": safe_corr(rgb, geo, valid, spearman=True),
                "rgb_cross_spearman": safe_corr(rgb, cross, valid, spearman=True),
                "geo_cross_spearman": safe_corr(geo, cross, valid, spearman=True),
                "rgb_geo_jaccard": topk_jaccard(rgb, geo, valid),
                "rgb_cross_jaccard": topk_jaccard(rgb, cross, valid),
                "geo_cross_jaccard": topk_jaccard(geo, cross, valid),
                "cross_r2_from_rgb": linear_r2(cross, [rgb], valid),
                "cross_r2_from_geo": linear_r2(cross, [geo], valid),
                "cross_r2_from_rgb_geo": linear_r2(cross, [rgb, geo], valid),
            }
        )
    return rows


def aggregate_decoupling(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "rgb_geo_pearson",
        "rgb_cross_pearson",
        "geo_cross_pearson",
        "rgb_geo_spearman",
        "rgb_cross_spearman",
        "geo_cross_spearman",
        "rgb_geo_jaccard",
        "rgb_cross_jaccard",
        "geo_cross_jaccard",
        "cross_r2_from_rgb",
        "cross_r2_from_geo",
        "cross_r2_from_rgb_geo",
    ]
    out = [{"scope": "overall", **{f"{field}_mean": finite_mean(safe_float(row.get(field)) for row in rows) for field in fields}}]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cat[str(row.get("category"))].append(row)
    for cat, parts in sorted(by_cat.items()):
        out.append({"scope": "category", "category": cat, **{f"{field}_mean": finite_mean(safe_float(row.get(field)) for row in parts) for field in fields}})
    return out


def save_case_visuals(records: list[dict[str, Any]], output_dir: Path, limit: int = 8) -> list[dict[str, Any]]:
    candidates = []
    for row in records:
        if safe_int(row.get("image_label")) != 1:
            continue
        rgb = safe_float(row.get("rgb_component_refined_top5_precision"))
        geo = safe_float(row.get("geo_multiscale_support_norm_top5_precision"))
        cross = safe_float(row.get("cross_component_refined_top5_precision"))
        vals = {"rgb": rgb, "geo": geo, "cross": cross}
        winner = max(vals, key=vals.get)
        margin = vals[winner] - sorted(vals.values())[-2]
        if np.isfinite(margin) and margin >= 0:
            candidates.append((margin, winner, row))
    candidates.sort(key=lambda item: item[0], reverse=True)
    out_rows = []
    counts: dict[str, int] = defaultdict(int)
    for _margin, winner, row in candidates:
        if counts[winner] >= limit:
            continue
        maps = load_npz_maps(Path(str(row["npz_path"])))
        variants = build_map_variants(maps)
        panels = [
            ("RGB", maps["rgb_image"], True),
            ("Depth", maps["xyz_vis"], False),
            ("GT", maps["gt_mask"], False),
            ("R_rgb+", variants["rgb_component_refined"], False),
            ("R_geo+", variants["geo_multiscale_support_norm"], False),
            ("R_cross+", variants["cross_component_refined"], False),
        ]
        width = 150 * len(panels)
        sheet = Image.new("RGB", (width, 190), color=(255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        title = f"{winner}-dominant {row['category']} {row['defect_type']} {row['sample_id']}"
        draw.text((4, 4), title[:180], fill=(0, 0, 0))
        for idx, (label, arr, rgb_mode) in enumerate(panels):
            if rgb_mode:
                img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
            else:
                img = Image.fromarray(normalize_to_uint8(arr), mode="L").convert("RGB")
            img = img.resize((150, 150), Image.Resampling.NEAREST if not rgb_mode else Image.Resampling.BICUBIC)
            x = idx * 150
            sheet.paste(img, (x, 28))
            draw.text((x + 4, 178), label, fill=(0, 0, 0))
        out_path = output_dir / "case_visualizations" / winner / f"{counts[winner]:02d}_{row['category']}_{row['defect_type']}_{row['sample_id']}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path)
        out_rows.append({"case_type": f"{winner}_dominant", "category": row["category"], "defect_type": row["defect_type"], "sample_id": row["sample_id"], "visual_path": str(out_path)})
        counts[winner] += 1
        if all(counts[b] >= limit for b in BRANCHES):
            break
    return out_rows


def write_report(output_dir: Path, metric_rows: list[dict[str, Any]], decoupling_summary: list[dict[str, Any]], case_rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    def f(value: Any) -> str:
        val = safe_float(value)
        return "nan" if not np.isfinite(val) else f"{val:.4f}"

    overall = [row for row in metric_rows if row.get("scope") == "overall"]
    by_branch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in overall:
        by_branch[str(row.get("branch"))].append(row)
    best = {
        branch: max(rows, key=lambda row: safe_float(row.get("pixel_auroc")) if np.isfinite(safe_float(row.get("pixel_auroc"))) else safe_float(row.get("sample_pixel_auroc_mean")))
        for branch, rows in by_branch.items()
    }
    dec = decoupling_summary[0] if decoupling_summary else {}
    lines = [
        "# Stronger Decoupled Residual Evidence Report",
        "",
        "## Branch Effectiveness",
    ]
    for branch in BRANCHES:
        row = best.get(branch, {})
        lines.append(
            f"- {branch}: best={row.get('variant','NA')}, pixel AUROC={f(row.get('pixel_auroc'))}, "
            f"AUPRO={f(row.get('aupro'))}, GT top5={f(row.get('gt_top5_precision'))}, "
            f"normal FP area={f(row.get('normal_fp_area'))}"
        )
    lines.extend(
        [
            "",
            "## Decoupling",
            f"- max Pearson among primary maps={f(max(safe_float(dec.get('rgb_geo_pearson_mean')), safe_float(dec.get('rgb_cross_pearson_mean')), safe_float(dec.get('geo_cross_pearson_mean'))))}",
            f"- max Jaccard among primary maps={f(max(safe_float(dec.get('rgb_geo_jaccard_mean')), safe_float(dec.get('rgb_cross_jaccard_mean')), safe_float(dec.get('geo_cross_jaccard_mean'))))}",
            f"- Cross R2 from RGB+Geo={f(dec.get('cross_r2_from_rgb_geo_mean'))}",
            "",
            "## Notes",
            "- This run does not perform image-level fusion, gating or routing.",
            "- Feature-cache RGB variants use existing single-layer DINOv2 features. Multi-layer DINOv2 requires re-extracting hidden-state caches and is reported as not executed here.",
            "- All saved-map metrics are computed without using test labels for fitting; GT is used only for evaluation.",
            "",
            "## Diagnostic Table",
            "| Branch | Best Variant | Pixel AUROC | AUPRO | GT top5 | Unique/FP proxy |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for branch in BRANCHES:
        row = best.get(branch, {})
        lines.append(
            f"| {branch} | {row.get('variant','NA')} | {f(row.get('pixel_auroc'))} | {f(row.get('aupro'))} | "
            f"{f(row.get('gt_top5_precision'))} | {f(row.get('normal_fp_area'))} |"
        )
    lines.extend(
        [
            "",
            "## Conclusion",
        ]
    )
    cross_r2 = safe_float(dec.get("cross_r2_from_rgb_geo_mean"))
    max_corr = max(safe_float(dec.get("rgb_geo_pearson_mean")), safe_float(dec.get("rgb_cross_pearson_mean")), safe_float(dec.get("geo_cross_pearson_mean")))
    if safe_float(best.get("geo", {}).get("pixel_auroc")) >= 0.75 and cross_r2 <= 0.35 and max_corr <= 0.45:
        lines.append("Enhanced innovation point 1 is moving toward strong but different: Geo localization improves while Cross remains not easily substitutable.")
    else:
        lines.append("Enhanced innovation point 1 is not yet fully strong but different; inspect failure analysis and missing multi-layer RGB extraction.")
    config = {
        "input_dir": str(args.input_dir),
        "k_shots": args.k_shots,
        "max_groups": args.max_groups,
        "relation_dim": args.relation_dim,
        "centroid_k": args.centroid_k,
    }
    (output_dir / "stronger_decoupled_residuals_report.md").write_text("\n".join(lines), encoding="utf-8")
    (output_dir / "stronger_decoupled_residuals_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate stronger decoupled residual evidence without fusion.")
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--k_shots", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--relation_dim", type=int, default=32)
    parser.add_argument("--centroid_k", type=int, default=3)
    parser.add_argument("--max_groups", type=int, default=None)
    parser.add_argument("--groups_per_category", type=int, default=None)
    parser.add_argument("--groups_per_category_k", type=int, default=None)
    parser.add_argument("--max_decoupling_samples", type=int, default=2000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, map_store = collect_records(args)
    metric_rows = summarize_variant_metrics(records, map_store)
    decoupling_rows = summarize_decoupling(records, args)
    decoupling_summary = aggregate_decoupling(decoupling_rows)
    case_rows = save_case_visuals(records, args.output_dir, limit=6)
    public_records = [{k: v for k, v in row.items() if not k.startswith("_")} for row in records]
    write_csv(args.output_dir / "stronger_residual_per_sample.csv", public_records)
    write_csv(args.output_dir / "stronger_residual_branch_metrics.csv", metric_rows)
    write_csv(args.output_dir / "stronger_residual_decoupling_per_sample.csv", decoupling_rows)
    write_csv(args.output_dir / "stronger_residual_decoupling_summary.csv", decoupling_summary)
    write_csv(args.output_dir / "stronger_residual_case_visualizations.csv", case_rows)
    write_report(args.output_dir, metric_rows, decoupling_summary, case_rows, args)
    print(f"[done] wrote {args.output_dir / 'stronger_decoupled_residuals_report.md'}")
    print(f"[done] wrote {args.output_dir / 'stronger_residual_branch_metrics.csv'}")


if __name__ == "__main__":
    main()
