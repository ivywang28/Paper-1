from __future__ import annotations

"""
Workflow 2: targeted Geo representation reconstruction for innovation point 1.

Purpose:
Diagnose and improve Geo residual maps only. This script keeps RGB/Cross frozen
and does not implement image-level fusion, gating, router logic, or innovation
point 2. It evaluates local 3D surface components, soft valid confidence,
capped support stability, and fixed component ensembles on saved residual maps.

Example:
python experiments/run_geo_targeted_reconstruction_workflow2.py \
  --single_input_dir outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe \
  --enhanced_input_dir outputs/enhanced_decoupled_residual_evidence_probe \
  --workflow1_dir outputs/geo_regression_diagnostic_probe \
  --output_dir outputs/geo_targeted_reconstruction_workflow2_probe \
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

from enhanced_decoupled_residual_evidence import geo_support_stability_for_group, row_key  # noqa: E402
from run_geo_regression_diagnostic import (  # noqa: E402
    BASELINE_NAME,
    FOCUS_CATEGORIES,
    enhanced_rows_by_key,
    high_response_area,
    load_enhanced_geo,
    selected_rows,
    surface_diagnostics,
)
from run_residual_disentanglement import compute_aupro, normalize_to_uint8  # noqa: E402
from run_targeted_geo_reconstruction import (  # noqa: E402
    aggregate_image_score,
    finite_mean,
    gt_topk_precision,
    load_npz_maps,
    local_laplace,
    local_mean,
    local_std,
    normalized_depth,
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
from stronger_decoupled_residuals import component_filter, safe_corr  # noqa: E402


COMPONENTS = (
    "C0_raw_geo",
    "C1_height_depth_residual",
    "C2_local_plane_residual",
    "C3_normal_variation_residual",
    "C4_curvature_residual",
    "C5_multi_radius_neighborhood",
)
VARIANTS = (
    *COMPONENTS,
    "W2_current_H_geo",
    "W2_soft_valid_current",
    "W2_soft_valid_raw_geo",
    "W2_component_mean",
    "W2_component_max",
    "W2_component_soft_mean",
    "W2_component_soft_max",
    "W2_component_capped_stability",
    "W2_multiscale_component_ensemble",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Workflow 2 Geo targeted reconstruction diagnostics.")
    parser.add_argument(
        "--single_input_dir",
        type=Path,
        default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"),
    )
    parser.add_argument(
        "--enhanced_input_dir",
        type=Path,
        default=Path("outputs/enhanced_decoupled_residual_evidence_probe"),
    )
    parser.add_argument("--workflow1_dir", type=Path, default=Path("outputs/geo_regression_diagnostic_probe"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/geo_targeted_reconstruction_workflow2_probe"))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--w_min", type=float, default=0.35, help="Minimum capped support-stability weight.")
    parser.add_argument("--w_max", type=float, default=1.25, help="Maximum capped support-stability weight.")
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


def robust_unit(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    z = positive_robust_z(values.astype(np.float32), valid)
    finite = z[np.isfinite(z) & valid.astype(bool)]
    if finite.size == 0:
        return np.zeros(values.shape, dtype=np.float32)
    hi = max(float(np.quantile(finite, 0.95)), 1e-6)
    out = np.clip(z / hi, 0.0, 1.0)
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32)


def soft_valid_confidence(maps: dict[str, np.ndarray]) -> np.ndarray:
    valid = maps["valid_mask"].astype(bool)
    boundary = np.clip(maps.get("boundary_distance_map", np.ones(valid.shape)).astype(np.float32), 0.0, 1.0)
    sparsity = np.clip(maps.get("point_sparsity_map", np.zeros(valid.shape)).astype(np.float32), 0.0, 1.0)
    curvature = robust_unit(maps.get("curvature_map", np.zeros(valid.shape)).astype(np.float32), valid)
    density_conf = 1.0 - 0.65 * sparsity
    raw = (0.35 + 0.65 * boundary) * density_conf / (1.0 + 0.20 * curvature)
    raw = np.clip(raw, 0.0, 1.0)
    soft = 0.30 + 0.70 * raw
    soft[~np.isfinite(soft)] = 0.30
    return np.clip(soft, 0.30, 1.0).astype(np.float32)


def capped_stability_weight(stability: np.ndarray | None, shape: tuple[int, int], w_min: float, w_max: float) -> np.ndarray:
    if stability is None:
        return np.ones(shape, dtype=np.float32)
    weight = np.asarray(stability, dtype=np.float32)
    if weight.shape != shape:
        return np.ones(shape, dtype=np.float32)
    weight = np.clip(weight, w_min, w_max)
    weight[~np.isfinite(weight)] = 1.0
    return weight.astype(np.float32)


def local_plane_residual(depth: np.ndarray, kernel: int) -> np.ndarray:
    radius = kernel // 2
    padded = np.pad(depth.astype(np.float32), radius, mode="reflect")
    h, w = depth.shape
    coords_y, coords_x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    a = np.stack([coords_x.reshape(-1), coords_y.reshape(-1), np.ones(kernel * kernel, dtype=np.float32)], axis=1)
    pinv = np.linalg.pinv(a.astype(np.float32))
    center_design = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    out = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        for x in range(w):
            patch = padded[y : y + kernel, x : x + kernel].reshape(-1).astype(np.float32)
            coef = pinv @ patch
            out[y, x] = abs(float(depth[y, x]) - float(center_design @ coef))
    return out


def normal_variation(depth: np.ndarray, kernel: int) -> np.ndarray:
    gy, gx = np.gradient(depth.astype(np.float32))
    normal = np.stack([-gx, -gy, np.ones_like(depth, dtype=np.float32)], axis=-1)
    denom = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = normal / np.maximum(denom, 1e-6)
    variation = np.zeros(depth.shape, dtype=np.float32)
    for channel in range(3):
        variation += local_std(normal[..., channel], kernel)
    return variation.astype(np.float32)


def build_surface_components(maps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    valid = maps["valid_mask"].astype(bool)
    depth = normalized_depth(maps["xyz_vis"], valid)
    gy, gx = np.gradient(depth)
    grad = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    laplace = np.abs(local_laplace(depth))
    plane3 = local_plane_residual(depth, 3)
    plane5 = local_plane_residual(depth, 5)
    normal3 = normal_variation(depth, 3)
    normal5 = normal_variation(depth, 5)
    height3 = np.abs(depth - local_mean(depth, 3)).astype(np.float32)
    height5 = np.abs(depth - local_mean(depth, 5)).astype(np.float32)
    std3 = local_std(depth, 3)
    std5 = local_std(depth, 5)
    std7 = local_std(depth, 7)
    curvature = maps.get("curvature_map", np.zeros(valid.shape)).astype(np.float32)

    return {
        "C0_raw_geo": positive_robust_z(maps["R_geo"].astype(np.float32), valid),
        "C1_height_depth_residual": support_like_normalize(height3 + height5 + 0.15 * maps["R_geo_raw"], valid),
        "C2_local_plane_residual": support_like_normalize(plane3 + plane5, valid),
        "C3_normal_variation_residual": support_like_normalize(normal3 + normal5, valid),
        "C4_curvature_residual": support_like_normalize(positive_robust_z(curvature, valid) + laplace, valid),
        "C5_multi_radius_neighborhood": support_like_normalize(std3 + std5 + std7 + grad + 0.25 * laplace, valid),
    }


def build_workflow2_variants(
    maps: dict[str, np.ndarray],
    current_geo: np.ndarray | None,
    stability: np.ndarray | None,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    valid = maps["valid_mask"].astype(bool)
    components = build_surface_components(maps)
    soft_conf = soft_valid_confidence(maps)
    capped = capped_stability_weight(stability, valid.shape, args.w_min, args.w_max)
    current = current_geo.astype(np.float32) if current_geo is not None else component_filter(components["C0_raw_geo"] * soft_conf, valid)
    comp_stack = np.stack([components[name] for name in COMPONENTS[1:]], axis=0).astype(np.float32)
    comp_mean = support_like_normalize(comp_stack.mean(axis=0), valid)
    comp_max = support_like_normalize(comp_stack.max(axis=0), valid)
    current_norm = support_like_normalize(current, valid)

    variants: dict[str, np.ndarray] = {name: components[name].astype(np.float32) for name in COMPONENTS}
    variants.update(
        {
            "W2_current_H_geo": current,
            "W2_soft_valid_current": support_like_normalize(current_norm * soft_conf, valid),
            "W2_soft_valid_raw_geo": support_like_normalize(components["C0_raw_geo"] * soft_conf, valid),
            "W2_component_mean": comp_mean,
            "W2_component_max": comp_max,
            "W2_component_soft_mean": support_like_normalize(comp_mean * soft_conf, valid),
            "W2_component_soft_max": support_like_normalize(comp_max * soft_conf, valid),
            "W2_component_capped_stability": support_like_normalize(comp_max * soft_conf * capped, valid),
            "W2_multiscale_component_ensemble": support_like_normalize(
                0.45 * current_norm + 0.35 * support_like_normalize(comp_mean * soft_conf, valid) + 0.20 * comp_max,
                valid,
            ),
        }
    )
    diagnostics = {
        "soft_confidence_mean": float(np.nanmean(soft_conf[valid])) if valid.any() else float(np.nanmean(soft_conf)),
        "soft_confidence_min": float(np.nanmin(soft_conf)),
        "capped_stability_mean": float(np.nanmean(capped[valid])) if valid.any() else float(np.nanmean(capped)),
        "support_stability_available": float(stability is not None),
    }
    return variants, diagnostics


def metric_for_map(scores: np.ndarray, maps: dict[str, np.ndarray], image_label: int) -> dict[str, float]:
    valid = maps["valid_mask"].astype(bool)
    gt = maps["gt_mask"].astype(np.uint8)
    return {
        "image_score_mean": aggregate_image_score(scores, valid, "mean"),
        "image_score_valid_top5": aggregate_image_score(scores, valid, "valid_top5"),
        "sample_pixel_auroc": pixel_auroc(scores, gt, valid),
        "top1_precision": gt_topk_precision(scores, gt, valid, 0.01) if image_label == 1 else float("nan"),
        "top5_precision": gt_topk_precision(scores, gt, valid, 0.05) if image_label == 1 else float("nan"),
        "top10_precision": gt_topk_precision(scores, gt, valid, 0.10) if image_label == 1 else float("nan"),
        "normal_false_response": aggregate_image_score(scores, valid, "valid_top5") if image_label == 0 else float("nan"),
        "normal_high_response_area": high_response_area(scores, valid) if image_label == 0 else float("nan"),
    }


def save_variant_npz(sample_dir: Path, maps: dict[str, np.ndarray], variants: dict[str, np.ndarray]) -> Path:
    sample_dir.mkdir(parents=True, exist_ok=True)
    path = sample_dir / "workflow2_geo_maps.npz"
    payload: dict[str, Any] = {
        **{name: values.astype(np.float32) for name, values in variants.items()},
        "gt_mask": maps["gt_mask"].astype(np.uint8),
        "valid_mask": maps["valid_mask"].astype(bool),
        "rgb_image": maps["rgb_image"],
        "xyz_vis": maps["xyz_vis"],
        "soft_valid_confidence": soft_valid_confidence(maps),
    }
    np.savez_compressed(path, **payload)
    return path


def collect_records(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[np.ndarray]]], list[dict[str, Any]]]:
    rows = selected_rows(read_csv(args.single_input_dir / "residual_samples.csv"), set(args.k_shots), args.max_samples)
    enhanced_by_key = enhanced_rows_by_key(args.enhanced_input_dir)
    cache_dir = args.feature_cache or (args.single_input_dir / "feature_cache")
    grouped = group_rows(rows)
    records: list[dict[str, Any]] = []
    surface_rows: list[dict[str, Any]] = []
    map_store: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: {"scores": [], "gt": [], "valid": []})

    for group_idx, ((category, k_shot, repeat_idx), parts) in enumerate(sorted(grouped.items(), key=lambda item: str(item[0]))):
        stability = geo_support_stability_for_group(parts, cache_dir, 16) if cache_dir.exists() else None
        for row in parts:
            npz_path = resolve_output_path(row.get("npz_path", ""), args.single_input_dir)
            if not npz_path.exists():
                continue
            maps = load_npz_maps(npz_path)
            enhanced_row = enhanced_by_key.get(row_key(row))
            current_geo, current_source = load_enhanced_geo(enhanced_row, args.enhanced_input_dir) if enhanced_row else (None, "")
            variants, diag = build_workflow2_variants(maps, current_geo, stability, args)
            label = safe_int(row.get("image_label"))
            sample_dir = (
                args.output_dir
                / "samples"
                / category
                / f"k{k_shot}"
                / f"repeat_{repeat_idx}"
                / f"{row.get('defect_type')}_{row.get('sample_id')}"
            )
            map_path = save_variant_npz(sample_dir, maps, variants)
            surface_info = {
                "category": category,
                "k_shot": k_shot,
                "repeat_idx": repeat_idx,
                "defect_type": row.get("defect_type", ""),
                "sample_id": row.get("sample_id", ""),
                "image_label": label,
                "current_geo_source": current_source,
                **surface_diagnostics(maps),
                **diag,
            }
            surface_rows.append(surface_info)
            for variant, scores in variants.items():
                record = {
                    **surface_info,
                    "seed": safe_int(row.get("seed")),
                    "variant": variant,
                    "variant_group": "component" if variant in COMPONENTS else "reconstruction",
                    "single_npz_path": str(npz_path),
                    "workflow2_npz_path": str(map_path),
                    **metric_for_map(scores, maps, label),
                }
                records.append(record)
                map_store[variant]["scores"].append(scores.astype(np.float32))
                map_store[variant]["gt"].append(maps["gt_mask"].astype(np.uint8))
                map_store[variant]["valid"].append(maps["valid_mask"].astype(bool))
        print(f"[progress] workflow2 Geo group {group_idx + 1}/{len(grouped)}", flush=True)
    return records, map_store, surface_rows


def summarize(records: list[dict[str, Any]], map_store: dict[str, dict[str, list[np.ndarray]]]) -> list[dict[str, Any]]:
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
            for variant in VARIANTS:
                vparts = by_variant.get(variant, [])
                if not vparts:
                    continue
                arrays = []
                gts = []
                valids = []
                for part in vparts:
                    with np.load(Path(str(part["workflow2_npz_path"]))) as data:
                        arrays.append(data[variant].astype(np.float32))
                        gts.append(data["gt_mask"].astype(np.uint8))
                        valids.append(data["valid_mask"].astype(bool))
                scores = np.stack(arrays).astype(np.float32)
                gt = np.stack(gts).astype(np.uint8)
                valid = np.stack(valids).astype(bool)
                mask = valid.reshape(-1)
                labels = [safe_int(part.get("image_label")) for part in vparts]
                image_scores = [safe_float(part.get("image_score_valid_top5")) for part in vparts]
                normal_scores = [safe_float(part.get("image_score_valid_top5")) for part in vparts if safe_int(part.get("image_label")) == 0]
                anomaly_scores = [safe_float(part.get("image_score_valid_top5")) for part in vparts if safe_int(part.get("image_label")) == 1]
                row = {
                    "scope": scope,
                    "variant": variant,
                    "variant_group": "component" if variant in COMPONENTS else "reconstruction",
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
                    "normal_score_mean": finite_mean(normal_scores),
                    "normal_score_std": float(np.nanstd(np.asarray(normal_scores, dtype=np.float32))) if normal_scores else float("nan"),
                    "anomaly_score_mean": finite_mean(anomaly_scores),
                    "anomaly_score_std": float(np.nanstd(np.asarray(anomaly_scores, dtype=np.float32))) if anomaly_scores else float("nan"),
                }
                if scope in {"category", "category_k_shot"}:
                    row["category"] = key[0]
                if scope in {"k_shot", "category_k_shot"}:
                    row["k_shot"] = key[-1]
                out.append(row)
    return out


def class_reliability(surface_rows: list[dict[str, Any]], summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in surface_rows:
        by_category[str(row["category"])].append(row)
    current_by_category = {
        str(row.get("category")): row
        for row in summary_rows
        if row.get("scope") == "category" and row.get("variant") == "W2_current_H_geo"
    }
    best_by_category: dict[str, dict[str, Any]] = {}
    for row in summary_rows:
        if row.get("scope") != "category":
            continue
        category = str(row.get("category"))
        if category not in best_by_category or safe_float(row.get("pixel_auroc")) > safe_float(best_by_category[category].get("pixel_auroc")):
            best_by_category[category] = row
    out = []
    for category, rows in sorted(by_category.items()):
        reliability = finite_mean(
            safe_float(row.get("soft_confidence_mean")) * safe_float(row.get("capped_stability_mean")) for row in rows
        )
        current = current_by_category.get(category, {})
        best = best_by_category.get(category, {})
        out.append(
            {
                "category": category,
                "r_geo_class": reliability,
                "valid_ratio_mean": finite_mean(safe_float(row.get("valid_ratio")) for row in rows),
                "point_sparsity_mean": finite_mean(safe_float(row.get("point_sparsity_mean")) for row in rows),
                "boundary_risk_mean": finite_mean(safe_float(row.get("boundary_risk_mean")) for row in rows),
                "current_pixel_auroc": safe_float(current.get("pixel_auroc")),
                "current_aupro": safe_float(current.get("aupro")),
                "best_variant": best.get("variant", ""),
                "best_pixel_auroc": safe_float(best.get("pixel_auroc")),
                "best_aupro": safe_float(best.get("aupro")),
            }
        )
    return out


def reliability_correlation(reliability_rows: list[dict[str, Any]]) -> dict[str, float]:
    if len(reliability_rows) < 3:
        return {"r_geo_vs_best_pixel_corr": float("nan"), "r_geo_vs_current_pixel_corr": float("nan")}
    valid = np.ones((len(reliability_rows),), dtype=bool)
    r = np.asarray([safe_float(row.get("r_geo_class")) for row in reliability_rows], dtype=np.float32)
    best = np.asarray([safe_float(row.get("best_pixel_auroc")) for row in reliability_rows], dtype=np.float32)
    current = np.asarray([safe_float(row.get("current_pixel_auroc")) for row in reliability_rows], dtype=np.float32)
    return {
        "r_geo_vs_best_pixel_corr": safe_corr(r, best, valid),
        "r_geo_vs_current_pixel_corr": safe_corr(r, current, valid),
    }


def delta_vs_current(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    overall = {row["variant"]: row for row in summary_rows if row.get("scope") == "overall"}
    current = overall.get("W2_current_H_geo", {})
    rows = []
    for variant, row in overall.items():
        rows.append(
            {
                "variant": variant,
                "delta_pixel_auroc": safe_float(row.get("pixel_auroc")) - safe_float(current.get("pixel_auroc")),
                "delta_aupro": safe_float(row.get("aupro")) - safe_float(current.get("aupro")),
                "delta_top5_precision": safe_float(row.get("top5_precision")) - safe_float(current.get("top5_precision")),
                "delta_image_auroc": safe_float(row.get("image_auroc")) - safe_float(current.get("image_auroc")),
            }
        )
    return rows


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


def save_case_visuals(records: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if not args.save_heatmaps:
        return []
    saved = []
    for variant in VARIANTS:
        anomaly = [r for r in records if r["variant"] == variant and safe_int(r.get("image_label")) == 1]
        normal = [r for r in records if r["variant"] == variant and safe_int(r.get("image_label")) == 0]
        candidates = []
        candidates.extend(sorted(anomaly, key=lambda r: safe_float(r.get("top5_precision")), reverse=True)[: args.max_visuals_per_variant])
        candidates.extend(sorted(anomaly, key=lambda r: safe_float(r.get("sample_pixel_auroc")))[: args.max_visuals_per_variant])
        candidates.extend(sorted(normal, key=lambda r: safe_float(r.get("normal_false_response")), reverse=True)[: args.max_visuals_per_variant])
        seen: set[tuple[str, str, str, str]] = set()
        for rec in candidates:
            key = (str(rec["category"]), str(rec["defect_type"]), str(rec["sample_id"]), variant)
            if key in seen:
                continue
            seen.add(key)
            with np.load(Path(str(rec["workflow2_npz_path"]))) as data:
                rgb = data["rgb_image"].astype(np.uint8)
                xyz = data["xyz_vis"].astype(np.float32)
                gt = data["gt_mask"].astype(np.uint8)
                valid = data["valid_mask"].astype(bool)
                current = data["W2_current_H_geo"].astype(np.float32)
                target = data[variant].astype(np.float32)
                soft = data["soft_valid_confidence"].astype(np.float32)
                top = topk_mask(target, valid, 0.05).astype(np.uint8)
            out = (
                args.output_dir
                / "case_visualizations"
                / variant
                / f"{rec['category']}_{rec['defect_type']}_{rec['sample_id']}_label{rec['image_label']}.png"
            )
            draw_panel(
                [
                    ("RGB", rgb),
                    ("Depth", xyz),
                    ("GT", gt),
                    ("Valid", valid.astype(np.uint8)),
                    ("SoftConf", soft),
                    ("Current", current),
                    ("Variant", target),
                    ("Top5", top),
                ],
                out,
            )
            saved.append(
                {
                    "variant": variant,
                    "category": rec["category"],
                    "defect_type": rec["defect_type"],
                    "sample_id": rec["sample_id"],
                    "image_label": rec["image_label"],
                    "path": str(out),
                }
            )
    return saved


def fmt(value: Any, digits: int = 4) -> str:
    value = safe_float(value)
    if not np.isfinite(value):
        return "nan"
    return f"{value:.{digits}f}"


def table_lines(rows: list[dict[str, Any]], columns: list[str]) -> list[str]:
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        parts = []
        for col in columns:
            value = row.get(col, "")
            parts.append(fmt(value) if isinstance(value, (float, np.floating)) else str(value))
        lines.append("|" + "|".join(parts) + "|")
    return lines


def write_run_config(args: argparse.Namespace) -> Path:
    payload = {
        "workflow": "Workflow 2: Geo targeted reconstruction",
        "frozen_baseline": BASELINE_NAME,
        "single_input_dir": str(args.single_input_dir),
        "enhanced_input_dir": str(args.enhanced_input_dir),
        "workflow1_dir": str(args.workflow1_dir),
        "k_shots": args.k_shots,
        "w_min": args.w_min,
        "w_max": args.w_max,
        "note": "Geo-only reconstruction diagnostics. RGB/Cross/fusion/gating/router are not modified.",
    }
    path = args.output_dir / "workflow2_run_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def make_report(
    args: argparse.Namespace,
    summary_rows: list[dict[str, Any]],
    delta_rows: list[dict[str, Any]],
    reliability_rows: list[dict[str, Any]],
    reliability_corr: dict[str, float],
    visual_rows: list[dict[str, Any]],
) -> str:
    overall = [row for row in summary_rows if row.get("scope") == "overall"]
    overall_by_variant = {row["variant"]: row for row in overall}
    components = [row for row in overall if row.get("variant_group") == "component"]
    recon = [row for row in overall if row.get("variant_group") == "reconstruction"]
    best = max(overall, key=lambda row: safe_float(row.get("pixel_auroc"))) if overall else {}
    best_component = max(components, key=lambda row: safe_float(row.get("pixel_auroc"))) if components else {}
    current = overall_by_variant.get("W2_current_H_geo", {})
    ensemble = overall_by_variant.get("W2_multiscale_component_ensemble", {})
    category_focus = [
        row
        for row in summary_rows
        if row.get("scope") == "category" and str(row.get("category")) in FOCUS_CATEGORIES
    ]
    weak_categories = [
        row["category"]
        for row in reliability_rows
        if safe_float(row.get("best_pixel_auroc")) < 0.70 or safe_float(row.get("best_aupro")) < 0.30
    ]
    reached_080 = safe_float(best.get("pixel_auroc")) >= 0.80
    reached_055 = safe_float(best.get("aupro")) >= 0.55
    lines = [
        "# Targeted Geo Reconstruction Report",
        "",
        "## Scope",
        "",
        f"- Frozen baseline: `{BASELINE_NAME}`.",
        "- This run only reconstructs and diagnoses Geo residual maps. RGB, Cross, fusion, gating and router logic were not changed.",
        f"- Input: `{args.single_input_dir}`.",
        "",
        "## Overall Geo Reconstruction",
        "",
        *table_lines(
            overall,
            [
                "variant",
                "variant_group",
                "n_samples",
                "image_auroc",
                "pixel_auroc",
                "aupro",
                "top1_precision",
                "top5_precision",
                "top10_precision",
                "normal_false_response",
            ],
        ),
        "",
        "## Component-Only Result",
        "",
        *table_lines(
            components,
            ["variant", "pixel_auroc", "aupro", "top5_precision", "normal_false_response", "normal_high_response_area"],
        ),
        "",
        "## Delta Versus Current H_geo",
        "",
        *table_lines(delta_rows, ["variant", "delta_pixel_auroc", "delta_aupro", "delta_top5_precision", "delta_image_auroc"]),
        "",
        "## Focus Category Result",
        "",
        *table_lines(
            category_focus,
            ["category", "variant", "pixel_auroc", "aupro", "top5_precision", "normal_false_response"],
        ),
        "",
        "## Class-Wise Geo Reliability",
        "",
        *table_lines(
            reliability_rows,
            [
                "category",
                "r_geo_class",
                "valid_ratio_mean",
                "point_sparsity_mean",
                "boundary_risk_mean",
                "current_pixel_auroc",
                "best_variant",
                "best_pixel_auroc",
                "best_aupro",
            ],
        ),
        "",
        "## Diagnosis",
        "",
        f"- Best overall Geo variant: `{best.get('variant', '')}` with pixel={fmt(best.get('pixel_auroc'))}, AUPRO={fmt(best.get('aupro'))}, top5={fmt(best.get('top5_precision'))}.",
        f"- Best component alone: `{best_component.get('variant', '')}` with pixel={fmt(best_component.get('pixel_auroc'))}, AUPRO={fmt(best_component.get('aupro'))}.",
        f"- Current H_geo: pixel={fmt(current.get('pixel_auroc'))}, AUPRO={fmt(current.get('aupro'))}, top5={fmt(current.get('top5_precision'))}.",
        f"- Fixed component ensemble: pixel={fmt(ensemble.get('pixel_auroc'))}, AUPRO={fmt(ensemble.get('aupro'))}, top5={fmt(ensemble.get('top5_precision'))}.",
        f"- Class reliability correlation with best Geo pixel AUROC: {fmt(reliability_corr.get('r_geo_vs_best_pixel_corr'))}.",
        f"- Categories still weak: {', '.join(map(str, weak_categories)) or 'none'}.",
        "",
        "## Workflow 2 Judgment",
        "",
        f"- Pixel >= 0.80 reached: {'yes' if reached_080 else 'no'}.",
        f"- AUPRO >= 0.55 reached: {'yes' if reached_055 else 'no'}.",
        "- If fixed components do not beat current H_geo overall, the next Geo step should be a real support-trained 3D projector/encoder rather than more map-level post-processing.",
        "- If some classes improve strongly while foam remains poor, keep class-wise Geo reliability as an explanation of where 3D evidence is usable.",
        "",
        "## Saved Artifacts",
        "",
        "- `workflow2_geo_sample_metrics.csv`: one row per sample and variant.",
        "- `workflow2_geo_summary.csv`: overall, category, k-shot and category-k-shot metrics.",
        "- `workflow2_geo_delta_vs_current.csv`: direct comparison against current H_geo.",
        "- `workflow2_geo_class_reliability.csv`: class-wise Geo reliability and best variant.",
        f"- Case visualizations saved: {len(visual_rows)} PNG files.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_run_config(args)
    records, map_store, surface_rows = collect_records(args)
    summary_rows = summarize(records, map_store)
    delta_rows = delta_vs_current(summary_rows)
    reliability_rows = class_reliability(surface_rows, summary_rows)
    reliability_corr = reliability_correlation(reliability_rows)
    visual_rows = save_case_visuals(records, args)

    write_csv(args.output_dir / "workflow2_geo_sample_metrics.csv", records)
    write_csv(args.output_dir / "workflow2_geo_summary.csv", summary_rows)
    write_csv(args.output_dir / "workflow2_geo_delta_vs_current.csv", delta_rows)
    write_csv(args.output_dir / "workflow2_geo_class_reliability.csv", reliability_rows)
    write_csv(args.output_dir / "workflow2_geo_case_visualizations.csv", visual_rows)
    (args.output_dir / "workflow2_geo_reliability_correlation.json").write_text(
        json.dumps(reliability_corr, indent=2), encoding="utf-8"
    )
    report = make_report(args, summary_rows, delta_rows, reliability_rows, reliability_corr, visual_rows)
    report_path = args.output_dir / "targeted_geo_reconstruction_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"[done] wrote {report_path}")
    print(f"[done] wrote {config_path}")


if __name__ == "__main__":
    main()
