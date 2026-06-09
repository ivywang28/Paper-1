from __future__ import annotations

"""
Workflow 3: Cross relation-only decoupling and AUPRO diagnostic.

Purpose:
Evaluate Cross-modal correspondence residual variants without changing RGB,
Geo, image-level fusion, gating, router logic, or innovation point 2. The script
reads saved residual maps and feature caches, rebuilds relation-only Cross maps,
adds Cross-only refinements, and reports decoupling/R2 diagnostics.

Example:
python experiments/run_cross_relation_decoupling_workflow3.py \
  --single_input_dir outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe \
  --multi_input_dir outputs/residual_disentanglement_dinov2_multilayer_surface_adapter_vfilter_probe \
  --enhanced_input_dir outputs/enhanced_decoupled_residual_evidence_probe \
  --perturbation_dir outputs/residual_perturbation_probe_dinov2_vfilter_pure_cross \
  --output_dir outputs/cross_relation_decoupling_workflow3_probe \
  --k_shots 1 --save_heatmaps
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

from enhanced_decoupled_residual_evidence import (  # noqa: E402
    load_feature_payload,
    patch_neighbors,
    row_key,
    support_calibrate,
    weak_decorrelate_cross,
)
from run_geo_regression_diagnostic import BASELINE_NAME, enhanced_rows_by_key, load_enhanced_geo, selected_rows  # noqa: E402
from run_residual_disentanglement import compute_aupro, normalize_to_uint8  # noqa: E402
from run_targeted_geo_reconstruction import (  # noqa: E402
    aggregate_image_score,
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
    topk_jaccard,
)


RELATION_VARIANTS = (
    "C0_cross_baseline",
    "C1_multi_layer_concat_cross",
    "C2_relation_only_l2",
    "C3_relation_only_cosine",
    "C4_relation_only_memory",
    "C5_relation_only_position_aware",
)
LOCAL_VARIANTS = (
    "L0_patch_relation_only",
    "L1_radius1_mean_relation",
    "L2_radius1_weighted_relation",
    "L3_radius2_mean_relation",
    "L4_radius2_weighted_relation",
    "L5_center_plus_radius1_relation",
)
REFINE_VARIANTS = (
    "X0_raw_H_cross",
    "X1_support_like_z_cross",
    "X2_mad_z_cross",
    "X3_component_refined_cross",
    "X4_soft_component_refined_cross",
    "X5_local_relation_component_refined",
)
DECORR_VARIANTS = (
    "D0_decorrelation_lambda_0",
    "D1_decorrelation_lambda_0_001",
    "D2_decorrelation_lambda_0_005",
    "D3_decorrelation_lambda_0_01",
)
ALL_VARIANTS = (*RELATION_VARIANTS, *LOCAL_VARIANTS, *REFINE_VARIANTS, *DECORR_VARIANTS)
WEAK_CATEGORIES = ("foam", "tire", "peach", "carrot", "cookie", "bagel", "dowel", "potato")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Workflow 3 Cross relation decoupling diagnostics.")
    parser.add_argument(
        "--single_input_dir",
        type=Path,
        default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"),
    )
    parser.add_argument(
        "--multi_input_dir",
        type=Path,
        default=Path("outputs/residual_disentanglement_dinov2_multilayer_surface_adapter_vfilter_probe"),
    )
    parser.add_argument("--enhanced_input_dir", type=Path, default=Path("outputs/enhanced_decoupled_residual_evidence_probe"))
    parser.add_argument("--perturbation_dir", type=Path, default=Path("outputs/residual_perturbation_probe_dinov2_vfilter_pure_cross"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/cross_relation_decoupling_workflow3_probe"))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--relation_dim", type=int, default=32)
    parser.add_argument("--position_radius", type=int, default=1)
    parser.add_argument("--max_visuals_per_variant", type=int, default=2)
    parser.add_argument("--save_heatmaps", action="store_true")
    return parser.parse_args(argv)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def group_rows(rows: list[dict[str, str]]) -> dict[tuple[str, int, int], list[dict[str, str]]]:
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("category", ""), safe_int(row.get("k_shot")), safe_int(row.get("repeat_idx")))].append(row)
    return grouped


def load_enhanced_maps(row: dict[str, str], enhanced_input_dir: Path) -> tuple[dict[str, np.ndarray] | None, dict[str, str]]:
    path = resolve_output_path(row.get("enhanced_npz_path", ""), enhanced_input_dir)
    if not path.exists():
        return None, {}
    with np.load(path) as data:
        maps = {
            "H_rgb": data["H_rgb"].astype(np.float32),
            "H_geo": data["H_geo"].astype(np.float32),
            "H_cross": data["H_cross"].astype(np.float32),
            "gt_mask": data["gt_mask"].astype(np.uint8),
            "valid_mask": data["valid_mask"].astype(bool),
            "rgb_image": data["rgb_image"].astype(np.uint8),
            "xyz_vis": data["xyz_vis"].astype(np.float32),
        }
        sources = {
            "rgb_source": str(data["rgb_source"]) if "rgb_source" in data.files else "",
            "geo_source": str(data["geo_source"]) if "geo_source" in data.files else "",
            "cross_source": str(data["cross_source"]) if "cross_source" in data.files else "",
            "enhanced_npz_path": str(path),
        }
    return maps, sources


def relation_pool(features: np.ndarray, grid: int, radius: int, mode: str) -> np.ndarray:
    if radius <= 0:
        return features.astype(np.float32)
    out = np.zeros_like(features, dtype=np.float32)
    yy, xx = np.indices((2 * radius + 1, 2 * radius + 1))
    dy = yy - radius
    dx = xx - radius
    weights = np.exp(-(dx * dx + dy * dy) / max(float(radius), 1.0)).astype(np.float32)
    for pos in range(grid * grid):
        y, x = divmod(pos, grid)
        vals = []
        ws = []
        for ny in range(max(0, y - radius), min(grid, y + radius + 1)):
            for nx in range(max(0, x - radius), min(grid, x + radius + 1)):
                vals.append(features[ny * grid + nx])
                ws.append(weights[ny - y + radius, nx - x + radius])
        arr = np.stack(vals).astype(np.float32)
        if mode == "max":
            out[pos] = arr.max(axis=0)
        elif mode == "weighted":
            w = np.asarray(ws, dtype=np.float32)
            out[pos] = (arr * (w / max(float(w.sum()), 1e-6))[:, None]).sum(axis=0)
        else:
            out[pos] = arr.mean(axis=0)
    return out


def l2_to_position_mean(support: np.ndarray, query: np.ndarray) -> np.ndarray:
    proto = support.mean(axis=0)
    diff = query - proto
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0)).astype(np.float32)


def cosine_to_position_mean(support: np.ndarray, query: np.ndarray) -> np.ndarray:
    proto = support.mean(axis=0)
    q = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-6)
    p = proto / np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-6)
    return (1.0 - np.sum(q * p, axis=1)).astype(np.float32)


def global_memory_l2(support: np.ndarray, query: np.ndarray) -> np.ndarray:
    ref = support.reshape(-1, support.shape[-1]).astype(np.float32)
    out = np.zeros((query.shape[0],), dtype=np.float32)
    for start in range(0, query.shape[0], 64):
        q = query[start : start + 64].astype(np.float32)
        diff = q[:, None, :] - ref[None, :, :]
        out[start : start + q.shape[0]] = np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0)).min(axis=1)
    return out


def position_memory_l2(support: np.ndarray, query: np.ndarray, grid: int, radius: int) -> np.ndarray:
    out = np.zeros((grid * grid,), dtype=np.float32)
    for pos in range(grid * grid):
        refs = support[:, patch_neighbors(pos, grid, radius), :].reshape(-1, support.shape[-1])
        q = query[pos : pos + 1]
        diff = refs - q
        out[pos] = np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0)).min()
    return out


def soft_component_refine(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    hard = component_filter(values, valid, topk_ratio=0.05, min_area=2)
    return (0.65 * values.astype(np.float32) + 0.35 * hard.astype(np.float32)).astype(np.float32)


def leakage_ratio(values: np.ndarray, valid: np.ndarray) -> float:
    denom = int(topk_mask(values, None, 0.05).sum())
    if denom == 0:
        return float("nan")
    # Match the existing decoupling report convention.
    return float(topk_mask(values, ~valid.astype(bool), 0.05).sum() / denom)


def build_relation_group_maps(
    group: list[dict[str, str]],
    cache_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str]]:
    first = group[0]
    category = first.get("category", "")
    support_ids = [sid for sid in str(first.get("support_samples", "")).split(";") if sid]
    payloads = [load_feature_payload(cache_dir, category, "train", "good", sid) for sid in support_ids]
    payloads = [p for p in payloads if p is not None and "rgb_feat" in p and "geo_feat" in p]
    if not payloads:
        return {}, {"relation_status": "missing_support_payloads"}
    support_rgb = np.stack([p["rgb_feat"] for p in payloads], axis=0).astype(np.float32)
    support_geo = np.stack([p["geo_feat"] for p in payloads], axis=0).astype(np.float32)
    rgb_basis, geo_basis, rgb_stats, geo_stats = fit_relation_projection(support_rgb, support_geo, args.relation_dim)

    support_rel = np.stack(
        [relation_features(support_rgb[i], support_geo[i], rgb_basis, geo_basis, rgb_stats, geo_stats) for i in range(support_rgb.shape[0])],
        axis=0,
    )

    pooled_support: dict[str, np.ndarray] = {
        "r1_mean": np.stack(
            [
                relation_features(
                    relation_pool(support_rgb[i], args.grid, 1, "mean"),
                    relation_pool(support_geo[i], args.grid, 1, "mean"),
                    rgb_basis,
                    geo_basis,
                    rgb_stats,
                    geo_stats,
                )
                for i in range(support_rgb.shape[0])
            ],
            axis=0,
        ),
        "r1_weighted": np.stack(
            [
                relation_features(
                    relation_pool(support_rgb[i], args.grid, 1, "weighted"),
                    relation_pool(support_geo[i], args.grid, 1, "weighted"),
                    rgb_basis,
                    geo_basis,
                    rgb_stats,
                    geo_stats,
                )
                for i in range(support_rgb.shape[0])
            ],
            axis=0,
        ),
        "r2_mean": np.stack(
            [
                relation_features(
                    relation_pool(support_rgb[i], args.grid, 2, "mean"),
                    relation_pool(support_geo[i], args.grid, 2, "mean"),
                    rgb_basis,
                    geo_basis,
                    rgb_stats,
                    geo_stats,
                )
                for i in range(support_rgb.shape[0])
            ],
            axis=0,
        ),
        "r2_weighted": np.stack(
            [
                relation_features(
                    relation_pool(support_rgb[i], args.grid, 2, "weighted"),
                    relation_pool(support_geo[i], args.grid, 2, "weighted"),
                    rgb_basis,
                    geo_basis,
                    rgb_stats,
                    geo_stats,
                )
                for i in range(support_rgb.shape[0])
            ],
            axis=0,
        ),
    }
    pooled_support["center_plus_r1"] = np.concatenate([support_rel, np.abs(support_rel - pooled_support["r1_mean"])], axis=2)

    out: dict[str, dict[str, np.ndarray]] = {}
    for row in group:
        payload = load_feature_payload(cache_dir, category, "test", row.get("defect_type", ""), row.get("sample_id", ""))
        if payload is None or "rgb_feat" not in payload or "geo_feat" not in payload:
            continue
        rgb = payload["rgb_feat"].astype(np.float32)
        geo = payload["geo_feat"].astype(np.float32)
        rel = relation_features(rgb, geo, rgb_basis, geo_basis, rgb_stats, geo_stats)
        rel_r1_mean = relation_features(
            relation_pool(rgb, args.grid, 1, "mean"), relation_pool(geo, args.grid, 1, "mean"), rgb_basis, geo_basis, rgb_stats, geo_stats
        )
        rel_r1_weighted = relation_features(
            relation_pool(rgb, args.grid, 1, "weighted"),
            relation_pool(geo, args.grid, 1, "weighted"),
            rgb_basis,
            geo_basis,
            rgb_stats,
            geo_stats,
        )
        rel_r2_mean = relation_features(
            relation_pool(rgb, args.grid, 2, "mean"), relation_pool(geo, args.grid, 2, "mean"), rgb_basis, geo_basis, rgb_stats, geo_stats
        )
        rel_r2_weighted = relation_features(
            relation_pool(rgb, args.grid, 2, "weighted"),
            relation_pool(geo, args.grid, 2, "weighted"),
            rgb_basis,
            geo_basis,
            rgb_stats,
            geo_stats,
        )
        center_plus = np.concatenate([rel, np.abs(rel - rel_r1_mean)], axis=1)
        key = "|".join(map(str, row_key(row)))
        out[key] = {
            "C2_relation_only_l2": l2_to_position_mean(support_rel, rel).reshape(args.grid, args.grid),
            "C3_relation_only_cosine": cosine_to_position_mean(support_rel, rel).reshape(args.grid, args.grid),
            "C4_relation_only_memory": global_memory_l2(support_rel, rel).reshape(args.grid, args.grid),
            "C5_relation_only_position_aware": position_memory_l2(support_rel, rel, args.grid, args.position_radius).reshape(args.grid, args.grid),
            "L0_patch_relation_only": position_memory_l2(support_rel, rel, args.grid, 0).reshape(args.grid, args.grid),
            "L1_radius1_mean_relation": position_memory_l2(pooled_support["r1_mean"], rel_r1_mean, args.grid, 1).reshape(args.grid, args.grid),
            "L2_radius1_weighted_relation": position_memory_l2(pooled_support["r1_weighted"], rel_r1_weighted, args.grid, 1).reshape(args.grid, args.grid),
            "L3_radius2_mean_relation": position_memory_l2(pooled_support["r2_mean"], rel_r2_mean, args.grid, 1).reshape(args.grid, args.grid),
            "L4_radius2_weighted_relation": position_memory_l2(pooled_support["r2_weighted"], rel_r2_weighted, args.grid, 1).reshape(args.grid, args.grid),
            "L5_center_plus_radius1_relation": position_memory_l2(pooled_support["center_plus_r1"], center_plus, args.grid, 1).reshape(
                args.grid, args.grid
            ),
        }
    return out, {"relation_status": "ok", "support_count": str(len(payloads))}


def metric_for_map(cross: np.ndarray, rgb: np.ndarray, geo: np.ndarray, gt: np.ndarray, valid: np.ndarray, label: int) -> dict[str, float]:
    return {
        "image_score_valid_top5": aggregate_image_score(cross, valid, "valid_top5"),
        "image_score_mean": aggregate_image_score(cross, valid, "mean"),
        "sample_pixel_auroc": pixel_auroc(cross, gt, valid),
        "top1_precision": gt_topk_precision(cross, gt, valid, 0.01) if label == 1 else float("nan"),
        "top5_precision": gt_topk_precision(cross, gt, valid, 0.05) if label == 1 else float("nan"),
        "top10_precision": gt_topk_precision(cross, gt, valid, 0.10) if label == 1 else float("nan"),
        "normal_false_response": aggregate_image_score(cross, valid, "valid_top5") if label == 0 else float("nan"),
        "normal_high_response_area": float((topk_mask(cross, valid, 0.05) & (cross > np.nanmean(cross[valid]))).sum() / max(int(valid.sum()), 1))
        if label == 0 and valid.any()
        else float("nan"),
        "rgb_cross_pearson": safe_corr(rgb, cross, valid),
        "geo_cross_pearson": safe_corr(geo, cross, valid),
        "rgb_cross_spearman": safe_corr(rgb, cross, valid, spearman=True),
        "geo_cross_spearman": safe_corr(geo, cross, valid, spearman=True),
        "rgb_cross_top5_overlap": topk_jaccard(rgb, cross, valid, 0.05),
        "geo_cross_top5_overlap": topk_jaccard(geo, cross, valid, 0.05),
        "cross_r2_linear_rgb_geo": linear_r2(cross, [rgb, geo], valid),
        "cross_r2_nonlinear_rgb_geo": linear_r2(cross, [rgb, geo, rgb * geo, np.abs(rgb - geo)], valid),
        "max_abs_corr_rgb_geo": max(abs(safe_float(safe_corr(rgb, cross, valid))), abs(safe_float(safe_corr(geo, cross, valid)))),
        "max_top5_overlap_rgb_geo": max(safe_float(topk_jaccard(rgb, cross, valid, 0.05)), safe_float(topk_jaccard(geo, cross, valid, 0.05))),
        "leakage_ratio": leakage_ratio(cross, valid),
        "cross_unique_hit": int(
            label == 1
            and gt_topk_precision(cross, gt, valid, 0.05) > max(gt_topk_precision(rgb, gt, valid, 0.05), gt_topk_precision(geo, gt, valid, 0.05), 0.0)
        ),
    }


def save_sample_npz(sample_dir: Path, maps: dict[str, np.ndarray], variants: dict[str, np.ndarray]) -> Path:
    sample_dir.mkdir(parents=True, exist_ok=True)
    path = sample_dir / "workflow3_cross_maps.npz"
    np.savez_compressed(
        path,
        **{key: value.astype(np.float32) for key, value in variants.items()},
        H_rgb=maps["H_rgb"].astype(np.float32),
        H_geo=maps["H_geo"].astype(np.float32),
        H_cross=maps["H_cross"].astype(np.float32),
        gt_mask=maps["gt_mask"].astype(np.uint8),
        valid_mask=maps["valid_mask"].astype(bool),
        rgb_image=maps["rgb_image"].astype(np.uint8),
        xyz_vis=maps["xyz_vis"].astype(np.float32),
    )
    return path


def build_refinement_variants(base: np.ndarray, local: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    support_z = support_like_normalize(base, valid)
    mad_z = positive_robust_z(base, valid)
    return {
        "X0_raw_H_cross": base.astype(np.float32),
        "X1_support_like_z_cross": support_z,
        "X2_mad_z_cross": mad_z,
        "X3_component_refined_cross": component_filter(mad_z, valid),
        "X4_soft_component_refined_cross": soft_component_refine(mad_z, valid),
        "X5_local_relation_component_refined": component_filter(support_like_normalize(local, valid), valid),
    }


def build_decorrelation_variants(base: np.ndarray, rgb: np.ndarray, geo: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "D0_decorrelation_lambda_0": base.astype(np.float32),
        "D1_decorrelation_lambda_0_001": weak_decorrelate_cross(base, rgb, geo, valid, 0.001),
        "D2_decorrelation_lambda_0_005": weak_decorrelate_cross(base, rgb, geo, valid, 0.005),
        "D3_decorrelation_lambda_0_01": weak_decorrelate_cross(base, rgb, geo, valid, 0.01),
    }


def collect_records(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[np.ndarray]]], list[dict[str, Any]]]:
    single_rows = selected_rows(read_csv(args.single_input_dir / "residual_samples.csv"), set(args.k_shots), args.max_samples)
    multi_rows = read_csv(args.multi_input_dir / "residual_samples.csv") if args.multi_input_dir.exists() else []
    multi_by_key = {row_key(row): row for row in multi_rows}
    enhanced_by_key = enhanced_rows_by_key(args.enhanced_input_dir)
    grouped = group_rows(single_rows)
    multi_cache = args.multi_input_dir / "feature_cache"
    records: list[dict[str, Any]] = []
    map_store: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: {"scores": [], "gt": [], "valid": []})
    baseline_rows: list[dict[str, Any]] = []

    for group_idx, ((_category, _k, _repeat), group) in enumerate(sorted(grouped.items(), key=lambda item: str(item[0]))):
        relation_maps_by_key, relation_status = build_relation_group_maps(group, multi_cache, args)
        for row in group:
            e_row = enhanced_by_key.get(row_key(row))
            if not e_row:
                continue
            frozen_maps, sources = load_enhanced_maps(e_row, args.enhanced_input_dir)
            if frozen_maps is None:
                continue
            valid = frozen_maps["valid_mask"].astype(bool)
            gt = frozen_maps["gt_mask"].astype(np.uint8)
            label = safe_int(row.get("image_label"))
            variants: dict[str, np.ndarray] = {"C0_cross_baseline": frozen_maps["H_cross"].astype(np.float32)}
            mrow = multi_by_key.get(row_key(row))
            if mrow is not None:
                mpath = resolve_output_path(mrow.get("npz_path", ""), args.multi_input_dir)
                if mpath.exists():
                    mmaps = load_npz_maps(mpath)
                    variants["C1_multi_layer_concat_cross"] = mmaps["R_cross"].astype(np.float32)
            if "C1_multi_layer_concat_cross" not in variants:
                variants["C1_multi_layer_concat_cross"] = variants["C0_cross_baseline"]
            variants.update(relation_maps_by_key.get("|".join(map(str, row_key(row))), {}))
            if "L1_radius1_mean_relation" in variants:
                variants.update(build_refinement_variants(variants["C0_cross_baseline"], variants["L1_radius1_mean_relation"], valid))
            variants.update(build_decorrelation_variants(variants["C1_multi_layer_concat_cross"], frozen_maps["H_rgb"], frozen_maps["H_geo"], valid))

            # Ensure all declared variants exist; missing feature-cache variants fall back to baseline and are marked by source.
            for name in ALL_VARIANTS:
                variants.setdefault(name, variants["C0_cross_baseline"])
            sample_dir = (
                args.output_dir
                / "samples"
                / row.get("category", "")
                / f"k{row.get('k_shot')}"
                / f"repeat_{row.get('repeat_idx')}"
                / f"{row.get('defect_type')}_{row.get('sample_id')}"
            )
            sample_npz = save_sample_npz(sample_dir, frozen_maps, variants)
            for variant, cross in variants.items():
                metrics = metric_for_map(cross, frozen_maps["H_rgb"], frozen_maps["H_geo"], gt, valid, label)
                record = {
                    "category": row.get("category", ""),
                    "k_shot": safe_int(row.get("k_shot")),
                    "repeat_idx": safe_int(row.get("repeat_idx")),
                    "seed": safe_int(row.get("seed")),
                    "defect_type": row.get("defect_type", ""),
                    "sample_id": row.get("sample_id", ""),
                    "image_label": label,
                    "variant": variant,
                    "variant_group": variant_group(variant),
                    "workflow3_npz_path": str(sample_npz),
                    **sources,
                    **relation_status,
                    **metrics,
                }
                records.append(record)
                map_store[variant]["scores"].append(cross.astype(np.float32))
                map_store[variant]["gt"].append(gt)
                map_store[variant]["valid"].append(valid)
            if label in (0, 1):
                baseline_rows.extend(
                    [
                        {
                            "branch": "H_rgb",
                            "category": row.get("category", ""),
                            "image_label": label,
                            "score": aggregate_image_score(frozen_maps["H_rgb"], valid, "valid_top5"),
                            "map": frozen_maps["H_rgb"],
                            "gt": gt,
                            "valid": valid,
                        },
                        {
                            "branch": "H_geo",
                            "category": row.get("category", ""),
                            "image_label": label,
                            "score": aggregate_image_score(frozen_maps["H_geo"], valid, "valid_top5"),
                            "map": frozen_maps["H_geo"],
                            "gt": gt,
                            "valid": valid,
                        },
                        {
                            "branch": "H_cross",
                            "category": row.get("category", ""),
                            "image_label": label,
                            "score": aggregate_image_score(frozen_maps["H_cross"], valid, "valid_top5"),
                            "map": frozen_maps["H_cross"],
                            "gt": gt,
                            "valid": valid,
                        },
                    ]
                )
        print(f"[progress] workflow3 Cross group {group_idx + 1}/{len(grouped)}", flush=True)
    return records, map_store, baseline_rows


def variant_group(variant: str) -> str:
    if variant.startswith("C"):
        return "relation_only"
    if variant.startswith("L"):
        return "local_relation"
    if variant.startswith("X"):
        return "cross_refinement"
    if variant.startswith("D"):
        return "r2_control"
    return "unknown"


def summarize_cross(records: list[dict[str, Any]], map_store: dict[str, dict[str, list[np.ndarray]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for scope in ("overall", "category", "k_shot", "category_k_shot"):
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            if scope == "overall":
                key = ("OVERALL",)
            elif scope == "category":
                key = (record["category"],)
            elif scope == "k_shot":
                key = (record["k_shot"],)
            else:
                key = (record["category"], record["k_shot"])
            grouped[key].append(record)
        for key, parts in sorted(grouped.items(), key=lambda item: str(item[0])):
            by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for part in parts:
                by_variant[str(part["variant"])].append(part)
            for variant in ALL_VARIANTS:
                vparts = by_variant.get(variant, [])
                if not vparts:
                    continue
                scores = np.stack(map_store[variant]["scores"] if scope == "overall" else [load_variant_map(p, variant) for p in vparts])
                gt = np.stack(map_store[variant]["gt"] if scope == "overall" else [load_variant_gt(p) for p in vparts])
                valid = np.stack(map_store[variant]["valid"] if scope == "overall" else [load_variant_valid(p) for p in vparts])
                mask = valid.reshape(-1)
                labels = [safe_int(part.get("image_label")) for part in vparts]
                image_scores = [safe_float(part.get("image_score_valid_top5")) for part in vparts]
                row = {
                    "scope": scope,
                    "variant": variant,
                    "variant_group": variant_group(variant),
                    "n_samples": len(vparts),
                    "image_auroc": safe_auroc(labels, image_scores),
                    "pixel_auroc": safe_auroc(gt.reshape(-1)[mask], scores.reshape(-1)[mask]),
                    "aupro": compute_aupro(gt, scores, valid),
                    "top1_precision": finite_mean(safe_float(part.get("top1_precision")) for part in vparts if safe_int(part.get("image_label")) == 1),
                    "top5_precision": finite_mean(safe_float(part.get("top5_precision")) for part in vparts if safe_int(part.get("image_label")) == 1),
                    "top10_precision": finite_mean(safe_float(part.get("top10_precision")) for part in vparts if safe_int(part.get("image_label")) == 1),
                    "normal_false_response": finite_mean(
                        safe_float(part.get("normal_false_response")) for part in vparts if safe_int(part.get("image_label")) == 0
                    ),
                    "normal_high_response_area": finite_mean(
                        safe_float(part.get("normal_high_response_area")) for part in vparts if safe_int(part.get("image_label")) == 0
                    ),
                    "cross_unique_hit_ratio": finite_mean(safe_float(part.get("cross_unique_hit")) for part in vparts),
                    "cross_r2_linear_rgb_geo": finite_mean(safe_float(part.get("cross_r2_linear_rgb_geo")) for part in vparts),
                    "cross_r2_nonlinear_rgb_geo": finite_mean(safe_float(part.get("cross_r2_nonlinear_rgb_geo")) for part in vparts),
                    "rgb_cross_pearson": finite_mean(safe_float(part.get("rgb_cross_pearson")) for part in vparts),
                    "geo_cross_pearson": finite_mean(safe_float(part.get("geo_cross_pearson")) for part in vparts),
                    "rgb_cross_spearman": finite_mean(safe_float(part.get("rgb_cross_spearman")) for part in vparts),
                    "geo_cross_spearman": finite_mean(safe_float(part.get("geo_cross_spearman")) for part in vparts),
                    "rgb_cross_top5_overlap": finite_mean(safe_float(part.get("rgb_cross_top5_overlap")) for part in vparts),
                    "geo_cross_top5_overlap": finite_mean(safe_float(part.get("geo_cross_top5_overlap")) for part in vparts),
                    "leakage_ratio": finite_mean(safe_float(part.get("leakage_ratio")) for part in vparts),
                }
                row["max_abs_corr_rgb_geo"] = max(abs(safe_float(row["rgb_cross_pearson"])), abs(safe_float(row["geo_cross_pearson"])))
                row["max_top5_overlap_rgb_geo"] = max(
                    safe_float(row["rgb_cross_top5_overlap"]), safe_float(row["geo_cross_top5_overlap"])
                )
                if scope in {"category", "category_k_shot"}:
                    row["category"] = key[0]
                if scope in {"k_shot", "category_k_shot"}:
                    row["k_shot"] = key[-1]
                out.append(row)
    return out


def load_variant_map(record: dict[str, Any], variant: str) -> np.ndarray:
    with np.load(Path(str(record["workflow3_npz_path"]))) as data:
        return data[variant].astype(np.float32)


def load_variant_gt(record: dict[str, Any]) -> np.ndarray:
    with np.load(Path(str(record["workflow3_npz_path"]))) as data:
        return data["gt_mask"].astype(np.uint8)


def load_variant_valid(record: dict[str, Any]) -> np.ndarray:
    with np.load(Path(str(record["workflow3_npz_path"]))) as data:
        return data["valid_mask"].astype(bool)


def summarize_baseline(baseline_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    by_branch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in baseline_rows:
        by_branch[row["branch"]].append(row)
    for branch, rows in sorted(by_branch.items()):
        labels = [safe_int(row["image_label"]) for row in rows]
        scores = [safe_float(row["score"]) for row in rows]
        maps = np.stack([row["map"] for row in rows]).astype(np.float32)
        gt = np.stack([row["gt"] for row in rows]).astype(np.uint8)
        valid = np.stack([row["valid"] for row in rows]).astype(bool)
        mask = valid.reshape(-1)
        out.append(
            {
                "branch": branch,
                "n_samples": len(rows),
                "image_auroc": safe_auroc(labels, scores),
                "pixel_auroc": safe_auroc(gt.reshape(-1)[mask], maps.reshape(-1)[mask]),
                "aupro": compute_aupro(gt, maps, valid),
                "top5_precision": finite_mean(
                    gt_topk_precision(row["map"], row["gt"], row["valid"], 0.05) for row in rows if safe_int(row["image_label"]) == 1
                ),
            }
        )
    return out


def per_class_best(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        if row.get("scope") == "category":
            by_cat[str(row.get("category"))].append(row)
    out = []
    for cat, rows in sorted(by_cat.items()):
        best = max(rows, key=lambda row: (safe_float(row.get("aupro")), safe_float(row.get("pixel_auroc"))))
        base = next((row for row in rows if row.get("variant") == "C0_cross_baseline"), {})
        out.append(
            {
                "category": cat,
                "baseline_pixel_auroc": safe_float(base.get("pixel_auroc")),
                "baseline_aupro": safe_float(base.get("aupro")),
                "baseline_top5_precision": safe_float(base.get("top5_precision")),
                "best_variant": best.get("variant", ""),
                "best_pixel_auroc": safe_float(best.get("pixel_auroc")),
                "best_aupro": safe_float(best.get("aupro")),
                "best_top5_precision": safe_float(best.get("top5_precision")),
                "delta_pixel_auroc": safe_float(best.get("pixel_auroc")) - safe_float(base.get("pixel_auroc")),
                "delta_aupro": safe_float(best.get("aupro")) - safe_float(base.get("aupro")),
                "region_continuity_issue": int(safe_float(base.get("pixel_auroc")) >= 0.80 and safe_float(base.get("aupro")) < 0.62),
            }
        )
    return out


def load_perturbation_matrix(perturbation_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cross_path = perturbation_dir / "feature_cross_only_summary.csv"
    if cross_path.exists():
        for row in read_csv(cross_path):
            rows.append({"source": "existing_feature_cross_only_probe", **row})
    family_path = perturbation_dir / "perturbation_response_summary.csv"
    if family_path.exists():
        for row in read_csv(family_path):
            if row.get("scope") == "family":
                rows.append({"source": "existing_controlled_probe", **row})
    return rows


def save_case_visuals(records: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if not args.save_heatmaps:
        return []
    saved = []
    for variant in ALL_VARIANTS:
        parts = [r for r in records if r["variant"] == variant]
        anomaly = [r for r in parts if safe_int(r.get("image_label")) == 1]
        normal = [r for r in parts if safe_int(r.get("image_label")) == 0]
        candidates = []
        candidates.extend(sorted(anomaly, key=lambda r: safe_float(r.get("top5_precision")), reverse=True)[: args.max_visuals_per_variant])
        candidates.extend(sorted(anomaly, key=lambda r: safe_float(r.get("sample_pixel_auroc")))[: args.max_visuals_per_variant])
        candidates.extend(sorted(normal, key=lambda r: safe_float(r.get("normal_false_response")), reverse=True)[: args.max_visuals_per_variant])
        seen: set[tuple[str, str, str, str]] = set()
        for rec in candidates:
            key = (rec["category"], rec["defect_type"], rec["sample_id"], variant)
            if key in seen:
                continue
            seen.add(key)
            with np.load(Path(str(rec["workflow3_npz_path"]))) as data:
                rgb = data["rgb_image"].astype(np.uint8)
                xyz = data["xyz_vis"].astype(np.float32)
                gt = data["gt_mask"].astype(np.uint8)
                valid = data["valid_mask"].astype(bool)
                base = data["C0_cross_baseline"].astype(np.float32)
                target = data[variant].astype(np.float32)
                top = topk_mask(target, valid, 0.05).astype(np.uint8)
            out = (
                args.output_dir
                / "case_visualizations"
                / variant
                / f"{rec['category']}_{rec['defect_type']}_{rec['sample_id']}_label{rec['image_label']}.png"
            )
            draw_panel([("RGB", rgb), ("Depth", xyz), ("GT", gt), ("Valid", valid.astype(np.uint8)), ("Baseline", base), ("Variant", target), ("Top5", top)], out)
            saved.append({"variant": variant, "category": rec["category"], "defect_type": rec["defect_type"], "sample_id": rec["sample_id"], "path": str(out)})
    return saved


def draw_panel(images: list[tuple[str, np.ndarray]], out_path: Path, cell: int = 180) -> None:
    font_h = 22
    canvas = Image.new("RGB", (len(images) * cell, cell + font_h), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (title, arr) in enumerate(images):
        if arr.ndim == 3:
            img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        else:
            img = Image.fromarray(normalize_to_uint8(arr), mode="L").convert("RGB")
        img = img.resize((cell, cell), Image.Resampling.NEAREST)
        canvas.paste(img, (idx * cell, font_h))
        draw.text((idx * cell + 4, 4), title, fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def fmt(value: Any, digits: int = 4) -> str:
    value = safe_float(value)
    if not np.isfinite(value):
        return "nan"
    return f"{value:.{digits}f}"


def table_lines(rows: list[dict[str, Any]], columns: list[str]) -> list[str]:
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        values = []
        for col in columns:
            value = row.get(col, "")
            values.append(fmt(value) if isinstance(value, (float, np.floating)) else str(value))
        lines.append("|" + "|".join(values) + "|")
    return lines


def make_report(
    args: argparse.Namespace,
    baseline_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    per_class_rows: list[dict[str, Any]],
    perturb_rows: list[dict[str, Any]],
    visual_rows: list[dict[str, Any]],
) -> str:
    overall = [row for row in summary_rows if row.get("scope") == "overall"]
    relation = [row for row in overall if row.get("variant_group") == "relation_only"]
    local = [row for row in overall if row.get("variant_group") == "local_relation"]
    refine = [row for row in overall if row.get("variant_group") == "cross_refinement"]
    decor = [row for row in overall if row.get("variant_group") == "r2_control"]
    best = max(overall, key=lambda row: (safe_float(row.get("aupro")), safe_float(row.get("pixel_auroc")))) if overall else {}
    final_pixel_ok = safe_float(best.get("pixel_auroc")) >= 0.85
    final_aupro_ok = safe_float(best.get("aupro")) >= 0.62
    final_r2_ok = safe_float(best.get("cross_r2_linear_rgb_geo")) <= 0.35 and safe_float(best.get("cross_r2_nonlinear_rgb_geo")) <= 0.35
    final_leak_ok = safe_float(best.get("leakage_ratio")) <= 0.05
    weak = [row for row in per_class_rows if str(row.get("category")) in WEAK_CATEGORIES]
    lines = [
        "# Workflow 3 Cross Relation Decoupling Report",
        "",
        "## Scope",
        "",
        f"- Frozen baseline: `{BASELINE_NAME}`.",
        "- This run only changes Cross residual candidates. RGB and Geo branch maps are loaded frozen from enhanced outputs.",
        "- No image-level fusion, gating, router, or innovation point 2 was added.",
        "",
        "## Table 1: Baseline Reproduction",
        "",
        *table_lines(baseline_rows, ["branch", "n_samples", "image_auroc", "pixel_auroc", "aupro", "top5_precision"]),
        "",
        "## Table 2: Relation-Only Cross Ablation",
        "",
        *table_lines(
            relation,
            [
                "variant",
                "pixel_auroc",
                "aupro",
                "top5_precision",
                "cross_unique_hit_ratio",
                "cross_r2_linear_rgb_geo",
                "cross_r2_nonlinear_rgb_geo",
                "max_abs_corr_rgb_geo",
                "leakage_ratio",
            ],
        ),
        "",
        "## Table 3: Local Neighborhood Relation Ablation",
        "",
        *table_lines(local, ["variant", "pixel_auroc", "aupro", "top5_precision", "normal_false_response", "max_abs_corr_rgb_geo", "leakage_ratio"]),
        "",
        "## Table 4: Cross-Only Refinement Ablation",
        "",
        *table_lines(refine, ["variant", "pixel_auroc", "aupro", "top5_precision", "normal_high_response_area", "max_abs_corr_rgb_geo"]),
        "",
        "## Table 5: R2 Control Ablation",
        "",
        *table_lines(decor, ["variant", "pixel_auroc", "aupro", "cross_r2_linear_rgb_geo", "cross_r2_nonlinear_rgb_geo", "max_abs_corr_rgb_geo"]),
        "",
        "## Table 6: Final H_cross Selection",
        "",
        *table_lines(
            [
                {
                    "final_variant": best.get("variant", ""),
                    "pixel_auroc": safe_float(best.get("pixel_auroc")),
                    "aupro": safe_float(best.get("aupro")),
                    "top5_precision": safe_float(best.get("top5_precision")),
                    "r2_linear": safe_float(best.get("cross_r2_linear_rgb_geo")),
                    "r2_nonlinear": safe_float(best.get("cross_r2_nonlinear_rgb_geo")),
                    "leakage_ratio": safe_float(best.get("leakage_ratio")),
                    "pixel_ge_085": int(final_pixel_ok),
                    "aupro_ge_062": int(final_aupro_ok),
                    "r2_le_035": int(final_r2_ok),
                    "leakage_le_005": int(final_leak_ok),
                }
            ],
            [
                "final_variant",
                "pixel_auroc",
                "aupro",
                "top5_precision",
                "r2_linear",
                "r2_nonlinear",
                "leakage_ratio",
                "pixel_ge_085",
                "aupro_ge_062",
                "r2_le_035",
                "leakage_le_005",
            ],
        ),
        "",
        "## Per-Class Cross Diagnostic",
        "",
        *table_lines(
            weak,
            ["category", "baseline_pixel_auroc", "baseline_aupro", "best_variant", "best_pixel_auroc", "best_aupro", "best_top5_precision", "delta_aupro"],
        ),
        "",
        "## Perturbation Matrix",
        "",
        "- Perturbation rows are copied from the existing controlled/pure-cross probe for the frozen baseline; new relation variants were not re-perturbed in this lightweight Workflow 3 run.",
        *table_lines(perturb_rows, list(perturb_rows[0].keys()) if perturb_rows else ["source"]),
        "",
        "## Judgment",
        "",
        f"- Best Cross candidate: `{best.get('variant', '')}`.",
        f"- Target pixel >= 0.85: {'met' if final_pixel_ok else 'not met'}; AUPRO >= 0.62: {'met' if final_aupro_ok else 'not met'}; R2 <= 0.35: {'met' if final_r2_ok else 'not met'}.",
        "- If relation-only lowers R2 but damages pixel/AUPRO, keep it as decoupling diagnostic rather than final H_cross.",
        "- If local relation improves AUPRO but R2 remains high, the bottleneck is relation redundancy rather than region continuity alone.",
        "- If no candidate satisfies all targets, do not enter RGB refinement yet; redesign Cross relation representation or train a support-only relation projector.",
        "",
        "## Saved Artifacts",
        "",
        "- `workflow3_cross_summary.csv`: overall, category and k-shot Cross metrics.",
        "- `workflow3_cross_per_class.csv`: per-class best Cross variant.",
        "- `workflow3_cross_r2_analysis.csv`: R2/correlation-focused table.",
        "- `workflow3_cross_perturbation_matrix.csv`: copied controlled perturbation matrix.",
        f"- Case visualizations saved: {len(visual_rows)} PNG files.",
    ]
    return "\n".join(lines) + "\n"


def write_run_config(args: argparse.Namespace) -> Path:
    path = args.output_dir / "workflow3_run_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "workflow": "Workflow 3: Cross relation-only decoupling",
                "frozen_baseline": BASELINE_NAME,
                "single_input_dir": str(args.single_input_dir),
                "multi_input_dir": str(args.multi_input_dir),
                "enhanced_input_dir": str(args.enhanced_input_dir),
                "perturbation_dir": str(args.perturbation_dir),
                "k_shots": args.k_shots,
                "relation_dim": args.relation_dim,
                "position_radius": args.position_radius,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_run_config(args)
    records, map_store, baseline_samples = collect_records(args)
    summary_rows = summarize_cross(records, map_store)
    baseline_rows = summarize_baseline(baseline_samples)
    per_class_rows = per_class_best(summary_rows)
    perturb_rows = load_perturbation_matrix(args.perturbation_dir)
    visual_rows = save_case_visuals(records, args)
    r2_rows = [
        {
            "variant": row.get("variant"),
            "variant_group": row.get("variant_group"),
            "cross_r2_linear_rgb_geo": row.get("cross_r2_linear_rgb_geo"),
            "cross_r2_nonlinear_rgb_geo": row.get("cross_r2_nonlinear_rgb_geo"),
            "max_abs_corr_rgb_geo": row.get("max_abs_corr_rgb_geo"),
            "max_top5_overlap_rgb_geo": row.get("max_top5_overlap_rgb_geo"),
            "leakage_ratio": row.get("leakage_ratio"),
        }
        for row in summary_rows
        if row.get("scope") == "overall"
    ]

    write_csv(args.output_dir / "workflow3_cross_sample_metrics.csv", records)
    write_csv(args.output_dir / "workflow3_cross_summary.csv", summary_rows)
    write_csv(args.output_dir / "workflow3_cross_per_class.csv", per_class_rows)
    write_csv(args.output_dir / "workflow3_cross_r2_analysis.csv", r2_rows)
    write_csv(args.output_dir / "workflow3_cross_perturbation_matrix.csv", perturb_rows)
    write_csv(args.output_dir / "workflow3_cross_case_visualizations.csv", visual_rows)
    report = make_report(args, baseline_rows, summary_rows, per_class_rows, perturb_rows, visual_rows)
    report_path = args.output_dir / "workflow3_cross_relation_decoupling_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"[done] wrote {report_path}")
    print(f"[done] wrote {config_path}")


if __name__ == "__main__":
    main()
