from __future__ import annotations

"""
Geo branch regression diagnostic for innovation point 1.

Purpose:
Compare Geo-only residual variants on the same saved RGB-3D residual samples to
diagnose why the current enhanced H_geo regressed. This script does not change
RGB, Cross, image-level fusion, gating, router logic, or innovation point 2.

Example:
python experiments/run_geo_regression_diagnostic.py \
  --single_input_dir outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe \
  --enhanced_input_dir outputs/enhanced_decoupled_residual_evidence_probe \
  --output_dir outputs/geo_regression_diagnostic_probe \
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
    geo_confidence,
    geo_support_stability_for_group,
    row_key,
)
from run_residual_disentanglement import compute_aupro, normalize_to_uint8  # noqa: E402
from run_targeted_geo_reconstruction import (  # noqa: E402
    aggregate_image_score,
    build_geo_variants,
    finite_mean,
    gt_topk_precision,
    load_npz_maps,
    pixel_auroc,
    read_csv,
    resolve_output_path,
    safe_auroc,
    safe_float,
    safe_int,
    support_like_normalize,
    topk_mask,
)
from stronger_decoupled_residuals import component_filter  # noqa: E402


GEO_VARIANTS = (
    "G0_baseline_geo",
    "G1_previous_multiscale_surface_geo",
    "G2_previous_multiscale_support_norm_geo",
    "G3_current_H_geo",
    "G4_current_without_support_stability",
    "G5_current_without_valid_suppression",
    "G6_current_without_component_filtering",
    "G7_current_with_old_normalization",
)
FOCUS_CATEGORIES = ("foam", "bagel", "cookie", "dowel", "rope", "tire")
BASELINE_NAME = "baseline_enhanced_v1_rgbStrong_geoWeak_crossNear"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Geo-only regression diagnostic over saved residual maps.")
    parser.add_argument(
        "--single_input_dir",
        type=Path,
        default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"),
        help="Directory produced by run_residual_disentanglement.py with single-layer DINOv2 residual maps.",
    )
    parser.add_argument(
        "--enhanced_input_dir",
        type=Path,
        default=Path("outputs/enhanced_decoupled_residual_evidence_probe"),
        help="Directory produced by enhanced_decoupled_residual_evidence.py.",
    )
    parser.add_argument("--feature_cache", type=Path, default=None, help="Optional feature cache for support stability.")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/geo_regression_diagnostic_probe"))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_visuals_per_variant", type=int, default=4)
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


def selected_rows(rows: list[dict[str, str]], k_shots: set[int], max_samples: int | None) -> list[dict[str, str]]:
    out = [row for row in rows if not k_shots or safe_int(row.get("k_shot")) in k_shots]
    return out[:max_samples] if max_samples is not None else out


def group_rows(rows: list[dict[str, str]]) -> dict[tuple[str, int, int], list[dict[str, str]]]:
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("category", ""), safe_int(row.get("k_shot")), safe_int(row.get("repeat_idx")))].append(row)
    return grouped


def enhanced_rows_by_key(enhanced_input_dir: Path) -> dict[tuple[str, int, int, str, str], dict[str, str]]:
    sample_csv = enhanced_input_dir / "enhanced_sample_metrics.csv"
    if not sample_csv.exists():
        return {}
    return {row_key(row): row for row in read_csv(sample_csv)}


def load_enhanced_geo(row: dict[str, str], enhanced_input_dir: Path) -> tuple[np.ndarray | None, str]:
    raw_path = row.get("enhanced_npz_path", "")
    if not raw_path:
        return None, ""
    path = resolve_output_path(raw_path, enhanced_input_dir)
    if not path.exists():
        return None, ""
    with np.load(path) as data:
        if "H_geo" not in data.files:
            return None, ""
        source = str(data["geo_source"]) if "geo_source" in data.files else row.get("H_geo_source", "")
        return data["H_geo"].astype(np.float32), source


def all_valid_mask(shape: tuple[int, int]) -> np.ndarray:
    return np.ones(shape, dtype=bool)


def build_regression_variants(
    maps: dict[str, np.ndarray],
    enhanced_geo: np.ndarray | None,
    stability: np.ndarray | None,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    valid = maps["valid_mask"].astype(bool)
    base = build_geo_variants(maps)
    confidence = geo_confidence(maps)
    old_norm = base["multiscale_support_norm_geo"].astype(np.float32)
    valid_confidence = (old_norm * confidence).astype(np.float32)
    component_refined = component_filter(valid_confidence, valid)
    with_stability = (valid_confidence * stability).astype(np.float32) if stability is not None else valid_confidence
    with_stability_refined = component_filter(with_stability, valid)

    current = enhanced_geo.astype(np.float32) if enhanced_geo is not None else with_stability_refined
    no_stability = component_refined
    no_valid = component_filter(old_norm, all_valid_mask(old_norm.shape))
    no_component = valid_confidence
    old_normalization = component_filter(old_norm, valid)

    variants = {
        "G0_baseline_geo": maps["R_geo"].astype(np.float32),
        "G1_previous_multiscale_surface_geo": base["multiscale_surface_geo"].astype(np.float32),
        "G2_previous_multiscale_support_norm_geo": old_norm,
        "G3_current_H_geo": current,
        "G4_current_without_support_stability": no_stability,
        "G5_current_without_valid_suppression": no_valid,
        "G6_current_without_component_filtering": no_component,
        "G7_current_with_old_normalization": old_normalization,
    }
    notes = {
        "G3_current_H_geo": "loaded enhanced H_geo when available; otherwise rebuilt current Geo path",
        "G4_current_without_support_stability": "same as G3 when k=1 or support stability cannot be estimated",
        "G5_current_without_valid_suppression": "old normalized Geo with confidence and valid suppression removed",
        "G6_current_without_component_filtering": "old normalized Geo multiplied by soft Geo confidence only",
        "G7_current_with_old_normalization": "old support-normalized Geo with component filtering, no soft confidence",
    }
    return variants, notes


def high_response_area(scores: np.ndarray, valid: np.ndarray, z_threshold: float = 3.0) -> float:
    z = support_like_normalize(scores, valid)
    mask = valid.astype(bool) & np.isfinite(z)
    if int(mask.sum()) == 0:
        return float("nan")
    return float(((z > z_threshold) & mask).sum() / max(int(mask.sum()), 1))


def surface_diagnostics(maps: dict[str, np.ndarray]) -> dict[str, float]:
    valid = maps["valid_mask"].astype(bool)
    if not valid.any():
        valid = np.isfinite(maps["R_geo"])
    boundary = np.clip(maps.get("boundary_distance_map", np.ones(valid.shape)).astype(np.float32), 0.0, 1.0)
    sparsity = np.clip(maps.get("point_sparsity_map", np.zeros(valid.shape)).astype(np.float32), 0.0, 1.0)
    curvature = maps.get("curvature_map", np.zeros(valid.shape)).astype(np.float32)
    confidence = geo_confidence(maps)
    return {
        "valid_ratio": float(maps["valid_mask"].astype(bool).mean()),
        "point_sparsity_mean": float(np.nanmean(sparsity[valid])) if valid.any() else float("nan"),
        "low_density_ratio": float(((sparsity > 0.5) & valid).sum() / max(int(valid.sum()), 1)),
        "boundary_risk_mean": float(np.nanmean((1.0 - boundary)[valid])) if valid.any() else float("nan"),
        "low_boundary_conf_ratio": float(((boundary < 0.25) & valid).sum() / max(int(valid.sum()), 1)),
        "curvature_mean": float(np.nanmean(curvature[valid])) if valid.any() else float("nan"),
        "geo_confidence_mean": float(np.nanmean(confidence[valid])) if valid.any() else float("nan"),
    }


def save_variant_npz(sample_dir: Path, maps: dict[str, np.ndarray], variants: dict[str, np.ndarray]) -> Path:
    sample_dir.mkdir(parents=True, exist_ok=True)
    out_path = sample_dir / "geo_variant_maps.npz"
    payload: dict[str, Any] = {
        **{name: value.astype(np.float32) for name, value in variants.items()},
        "gt_mask": maps["gt_mask"].astype(np.uint8),
        "valid_mask": maps["valid_mask"].astype(bool),
        "rgb_image": maps["rgb_image"],
        "xyz_vis": maps["xyz_vis"],
    }
    for key in ("curvature_map", "boundary_distance_map", "point_sparsity_map", "texture_complexity_map"):
        if key in maps:
            payload[key] = maps[key].astype(np.float32)
    np.savez_compressed(out_path, **payload)
    return out_path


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


def collect_geo_records(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[np.ndarray]]], list[dict[str, Any]]]:
    sample_rows = selected_rows(read_csv(args.single_input_dir / "residual_samples.csv"), set(args.k_shots), args.max_samples)
    enhanced_by_key = enhanced_rows_by_key(args.enhanced_input_dir)
    cache_dir = args.feature_cache or (args.single_input_dir / "feature_cache")
    grouped = group_rows(sample_rows)
    map_store: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: {"scores": [], "gt": [], "valid": []})
    records: list[dict[str, Any]] = []
    surface_rows: list[dict[str, Any]] = []

    for group_idx, ((category, k_shot, repeat_idx), rows) in enumerate(sorted(grouped.items(), key=lambda item: str(item[0]))):
        stability = geo_support_stability_for_group(rows, cache_dir, 16) if cache_dir.exists() else None
        for row in rows:
            npz_path = resolve_output_path(row.get("npz_path", ""), args.single_input_dir)
            if not npz_path.exists():
                continue
            maps = load_npz_maps(npz_path)
            label = safe_int(row.get("image_label"))
            enhanced_row = enhanced_by_key.get(row_key(row))
            enhanced_geo, enhanced_source = load_enhanced_geo(enhanced_row, args.enhanced_input_dir) if enhanced_row else (None, "")
            variants, notes = build_regression_variants(maps, enhanced_geo, stability)
            sample_dir = (
                args.output_dir
                / "samples"
                / category
                / f"k{k_shot}"
                / f"repeat_{repeat_idx}"
                / f"{row.get('defect_type')}_{row.get('sample_id')}"
            )
            variant_npz_path = save_variant_npz(sample_dir, maps, variants)
            surface_info = {
                "category": category,
                "k_shot": k_shot,
                "repeat_idx": repeat_idx,
                "defect_type": row.get("defect_type", ""),
                "sample_id": row.get("sample_id", ""),
                "image_label": label,
                "geo_source": enhanced_source,
                "support_stability_available": int(stability is not None),
                **surface_diagnostics(maps),
            }
            surface_rows.append(surface_info)

            for variant, scores in variants.items():
                metrics = metric_for_map(scores, maps, label)
                record = {
                    "category": category,
                    "k_shot": k_shot,
                    "repeat_idx": repeat_idx,
                    "seed": safe_int(row.get("seed")),
                    "defect_type": row.get("defect_type", ""),
                    "sample_id": row.get("sample_id", ""),
                    "image_label": label,
                    "variant": variant,
                    "variant_note": notes.get(variant, ""),
                    "single_npz_path": str(npz_path),
                    "geo_variant_npz_path": str(variant_npz_path),
                    "enhanced_geo_source": enhanced_source,
                    **metrics,
                    **surface_info,
                }
                records.append(record)
                map_store[variant]["scores"].append(scores.astype(np.float32))
                map_store[variant]["gt"].append(maps["gt_mask"].astype(np.uint8))
                map_store[variant]["valid"].append(maps["valid_mask"].astype(bool))
        print(f"[progress] geo diagnostic group {group_idx + 1}/{len(grouped)}", flush=True)
    return records, map_store, surface_rows


def summarize(records: list[dict[str, Any]], map_store: dict[str, dict[str, list[np.ndarray]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scopes = ("overall", "category", "k_shot", "category_k_shot")
    for scope in scopes:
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
            for variant in GEO_VARIANTS:
                vparts = by_variant.get(variant, [])
                if not vparts:
                    continue
                labels = [safe_int(part.get("image_label")) for part in vparts]
                image_scores = [safe_float(part.get("image_score_valid_top5")) for part in vparts]
                store = map_store[variant]
                if scope == "overall":
                    scores = np.stack(store["scores"]).astype(np.float32)
                    gt = np.stack(store["gt"]).astype(np.uint8)
                    valid = np.stack(store["valid"]).astype(bool)
                else:
                    idxs = [
                        idx
                        for idx, sample in enumerate(records)
                        if sample["variant"] == variant
                        and (
                            (scope == "category" and sample["category"] == key[0])
                            or (scope == "k_shot" and sample["k_shot"] == key[0])
                            or (scope == "category_k_shot" and sample["category"] == key[0] and sample["k_shot"] == key[1])
                        )
                    ]
                    # records has one row per variant, so map arrays are easier to rebuild from vparts.
                    arrays = []
                    gts = []
                    valids = []
                    for part in vparts:
                        with np.load(Path(str(part["geo_variant_npz_path"]))) as data:
                            arrays.append(data[variant].astype(np.float32))
                            gts.append(data["gt_mask"].astype(np.uint8))
                            valids.append(data["valid_mask"].astype(bool))
                    scores = np.stack(arrays).astype(np.float32)
                    gt = np.stack(gts).astype(np.uint8)
                    valid = np.stack(valids).astype(bool)
                    _ = idxs
                mask = valid.reshape(-1)
                normal_scores = [safe_float(part.get("image_score_valid_top5")) for part in vparts if safe_int(part.get("image_label")) == 0]
                anomaly_scores = [safe_float(part.get("image_score_valid_top5")) for part in vparts if safe_int(part.get("image_label")) == 1]
                base_row = {
                    "scope": scope,
                    "variant": variant,
                    "n_samples": len(vparts),
                    "image_auroc": safe_auroc(labels, image_scores),
                    "pixel_auroc": safe_auroc(gt.reshape(-1)[mask], scores.reshape(-1)[mask]),
                    "aupro": compute_aupro(gt, scores, valid),
                    "top1_precision": finite_mean(safe_float(part.get("top1_precision")) for part in vparts if safe_int(part.get("image_label")) == 1),
                    "top5_precision": finite_mean(safe_float(part.get("top5_precision")) for part in vparts if safe_int(part.get("image_label")) == 1),
                    "top10_precision": finite_mean(safe_float(part.get("top10_precision")) for part in vparts if safe_int(part.get("image_label")) == 1),
                    "normal_false_response": finite_mean(safe_float(part.get("normal_false_response")) for part in vparts if safe_int(part.get("image_label")) == 0),
                    "normal_high_response_area": finite_mean(
                        safe_float(part.get("normal_high_response_area")) for part in vparts if safe_int(part.get("image_label")) == 0
                    ),
                    "normal_score_mean": finite_mean(normal_scores),
                    "normal_score_std": float(np.nanstd(np.asarray(normal_scores, dtype=np.float32))) if normal_scores else float("nan"),
                    "anomaly_score_mean": finite_mean(anomaly_scores),
                    "anomaly_score_std": float(np.nanstd(np.asarray(anomaly_scores, dtype=np.float32))) if anomaly_scores else float("nan"),
                }
                if scope in {"category", "category_k_shot"}:
                    base_row["category"] = key[0]
                if scope in {"k_shot", "category_k_shot"}:
                    base_row["k_shot"] = key[-1]
                rows.append(base_row)
    return rows


def add_delta_rows(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    overall = {row["variant"]: row for row in summary_rows if row.get("scope") == "overall"}
    base = overall.get("G3_current_H_geo")
    if base is None:
        return []
    out = []
    for variant, row in overall.items():
        out.append(
            {
                "variant": variant,
                "delta_vs_current_pixel_auroc": safe_float(row.get("pixel_auroc")) - safe_float(base.get("pixel_auroc")),
                "delta_vs_current_aupro": safe_float(row.get("aupro")) - safe_float(base.get("aupro")),
                "delta_vs_current_top5_precision": safe_float(row.get("top5_precision")) - safe_float(base.get("top5_precision")),
                "delta_vs_current_image_auroc": safe_float(row.get("image_auroc")) - safe_float(base.get("image_auroc")),
            }
        )
    return out


def class_best_rows(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    category_rows = [row for row in summary_rows if row.get("scope") == "category"]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in category_rows:
        by_category[str(row.get("category"))].append(row)
    out = []
    for category, rows in sorted(by_category.items()):
        current = next((row for row in rows if row.get("variant") == "G3_current_H_geo"), {})
        best_pixel = max(rows, key=lambda row: safe_float(row.get("pixel_auroc")))
        best_aupro = max(rows, key=lambda row: safe_float(row.get("aupro")))
        best_top5 = max(rows, key=lambda row: safe_float(row.get("top5_precision")))
        out.append(
            {
                "category": category,
                "current_pixel_auroc": safe_float(current.get("pixel_auroc")),
                "current_aupro": safe_float(current.get("aupro")),
                "current_top5_precision": safe_float(current.get("top5_precision")),
                "best_pixel_variant": best_pixel.get("variant", ""),
                "best_pixel_auroc": safe_float(best_pixel.get("pixel_auroc")),
                "best_pixel_delta_vs_current": safe_float(best_pixel.get("pixel_auroc"))
                - safe_float(current.get("pixel_auroc")),
                "best_aupro_variant": best_aupro.get("variant", ""),
                "best_aupro": safe_float(best_aupro.get("aupro")),
                "best_aupro_delta_vs_current": safe_float(best_aupro.get("aupro")) - safe_float(current.get("aupro")),
                "best_top5_variant": best_top5.get("variant", ""),
                "best_top5_precision": safe_float(best_top5.get("top5_precision")),
                "best_top5_delta_vs_current": safe_float(best_top5.get("top5_precision"))
                - safe_float(current.get("top5_precision")),
            }
        )
    return out


def summarize_surface(surface_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in surface_rows:
        by_category[str(row["category"])].append(row)
    for category, rows in sorted(by_category.items()):
        out.append(
            {
                "category": category,
                "n_samples": len(rows),
                "valid_ratio_mean": finite_mean(safe_float(row.get("valid_ratio")) for row in rows),
                "point_sparsity_mean": finite_mean(safe_float(row.get("point_sparsity_mean")) for row in rows),
                "low_density_ratio_mean": finite_mean(safe_float(row.get("low_density_ratio")) for row in rows),
                "boundary_risk_mean": finite_mean(safe_float(row.get("boundary_risk_mean")) for row in rows),
                "low_boundary_conf_ratio_mean": finite_mean(safe_float(row.get("low_boundary_conf_ratio")) for row in rows),
                "curvature_mean": finite_mean(safe_float(row.get("curvature_mean")) for row in rows),
                "geo_confidence_mean": finite_mean(safe_float(row.get("geo_confidence_mean")) for row in rows),
            }
        )
    return out


def draw_panel(images: list[tuple[str, np.ndarray]], out_path: Path, cell: int = 180) -> None:
    font_h = 22
    cols = len(images)
    canvas = Image.new("RGB", (cols * cell, cell + font_h), "white")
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
    saved: list[dict[str, Any]] = []
    if not args.save_heatmaps:
        return saved
    for variant in GEO_VARIANTS:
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
            with np.load(Path(str(rec["geo_variant_npz_path"]))) as data:
                rgb = data["rgb_image"].astype(np.uint8)
                xyz = data["xyz_vis"].astype(np.float32)
                gt = data["gt_mask"].astype(np.uint8)
                valid = data["valid_mask"].astype(bool)
                raw = data["G0_baseline_geo"].astype(np.float32)
                normalized = data["G2_previous_multiscale_support_norm_geo"].astype(np.float32)
                current = data["G3_current_H_geo"].astype(np.float32)
                target = data[variant].astype(np.float32)
                high = topk_mask(target, valid, 0.05).astype(np.uint8)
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
                    ("Raw G0", raw),
                    ("Norm G2", normalized),
                    ("Current G3", current),
                    ("Variant", target),
                    ("Top5", high),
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


def table_lines(rows: list[dict[str, Any]], columns: list[str], max_rows: int | None = None) -> list[str]:
    shown = rows[:max_rows] if max_rows is not None else rows
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in shown:
        parts = []
        for col in columns:
            value = row.get(col, "")
            parts.append(fmt(value) if isinstance(value, (float, np.floating)) else str(value))
        lines.append("|" + "|".join(parts) + "|")
    return lines


def write_baseline_config(args: argparse.Namespace) -> Path:
    payload = {
        "name": BASELINE_NAME,
        "frozen_rgb": {"pixel_auroc": 0.8789, "aupro": 0.6693, "top5_precision": 0.2191},
        "frozen_cross": {"pixel_auroc": 0.8402, "aupro": 0.5783, "top5_precision": 0.1688},
        "weak_geo": {"pixel_auroc": 0.7309, "aupro": 0.4741, "top5_precision": 0.1133},
        "single_input_dir": str(args.single_input_dir),
        "enhanced_input_dir": str(args.enhanced_input_dir),
        "note": "Workflow 1 only. RGB and Cross residual construction are not modified.",
    }
    path = args.output_dir / f"{BASELINE_NAME}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def make_report(
    args: argparse.Namespace,
    summary_rows: list[dict[str, Any]],
    delta_rows: list[dict[str, Any]],
    class_best: list[dict[str, Any]],
    surface_summary: list[dict[str, Any]],
    visual_rows: list[dict[str, Any]],
) -> str:
    overall = [row for row in summary_rows if row.get("scope") == "overall"]
    overall_by_variant = {row["variant"]: row for row in overall}
    category_focus = [
        row
        for row in summary_rows
        if row.get("scope") == "category" and str(row.get("category")) in FOCUS_CATEGORIES
    ]
    best_pixel = max(overall, key=lambda row: safe_float(row.get("pixel_auroc"))) if overall else {}
    best_aupro = max(overall, key=lambda row: safe_float(row.get("aupro"))) if overall else {}
    current = overall_by_variant.get("G3_current_H_geo", {})
    g2 = overall_by_variant.get("G2_previous_multiscale_support_norm_geo", {})
    g4 = overall_by_variant.get("G4_current_without_support_stability", {})
    g5 = overall_by_variant.get("G5_current_without_valid_suppression", {})
    g6 = overall_by_variant.get("G6_current_without_component_filtering", {})

    reasons = []
    if safe_float(g2.get("pixel_auroc")) >= safe_float(current.get("pixel_auroc")) + 0.01:
        reasons.append("previous multiscale/support-normalized Geo is stronger than current H_geo, so the current enhancement path likely introduces regression.")
    if safe_float(g5.get("pixel_auroc")) > safe_float(current.get("pixel_auroc")) + 0.005:
        reasons.append("removing valid/confidence suppression improves Geo, suggesting valid mask or confidence suppression may hurt some defect regions.")
    if safe_float(g4.get("pixel_auroc")) > safe_float(current.get("pixel_auroc")) + 0.005:
        reasons.append("removing support stability improves Geo, suggesting stability weighting is too aggressive.")
    if safe_float(g6.get("pixel_auroc")) > safe_float(current.get("pixel_auroc")) + 0.005:
        reasons.append("removing component filtering improves Geo, suggesting small-region refinement may remove real defects.")
    if not reasons:
        reasons.append("no single switch clearly fixes Geo; current 3D descriptor quality and class dependence remain the most likely bottleneck.")
    current_best_classes = [row["category"] for row in class_best if row.get("best_pixel_variant") == "G3_current_H_geo"]
    non_current_best = [row for row in class_best if row.get("best_pixel_variant") != "G3_current_H_geo"]
    foam = next((row for row in class_best if row.get("category") == "foam"), {})
    if safe_float(foam.get("best_pixel_auroc")) < 0.50:
        reasons.append("foam stays below pixel 0.50 for every Geo variant, so this is not caused by the current refinement switch alone.")

    lines = [
        "# Geo Regression Diagnostic Report",
        "",
        "## Scope",
        "",
        f"- Frozen baseline: `{BASELINE_NAME}`.",
        "- This run only diagnoses Geo residual maps. RGB and Cross construction were not changed.",
        f"- Single input: `{args.single_input_dir}`.",
        f"- Enhanced input: `{args.enhanced_input_dir}`.",
        "",
        "## Overall Geo Ablation",
        "",
        *table_lines(
            overall,
            [
                "variant",
                "n_samples",
                "image_auroc",
                "pixel_auroc",
                "aupro",
                "top1_precision",
                "top5_precision",
                "top10_precision",
                "normal_false_response",
                "normal_high_response_area",
            ],
        ),
        "",
        "## Delta Versus Current H_geo",
        "",
        *table_lines(
            delta_rows,
            [
                "variant",
                "delta_vs_current_pixel_auroc",
                "delta_vs_current_aupro",
                "delta_vs_current_top5_precision",
                "delta_vs_current_image_auroc",
            ],
        ),
        "",
        "## Per-Class Best Geo Variant",
        "",
        *table_lines(
            class_best,
            [
                "category",
                "current_pixel_auroc",
                "best_pixel_variant",
                "best_pixel_auroc",
                "best_pixel_delta_vs_current",
                "best_aupro_variant",
                "best_aupro",
                "best_top5_variant",
                "best_top5_precision",
            ],
        ),
        "",
        "## Focus Category Results",
        "",
        *table_lines(
            category_focus,
            ["category", "variant", "n_samples", "pixel_auroc", "aupro", "top5_precision", "normal_false_response"],
        ),
        "",
        "## Surface Reliability Summary",
        "",
        *table_lines(
            surface_summary,
            [
                "category",
                "n_samples",
                "valid_ratio_mean",
                "point_sparsity_mean",
                "low_density_ratio_mean",
                "boundary_risk_mean",
                "geo_confidence_mean",
            ],
        ),
        "",
        "## Diagnosis",
        "",
        f"- Best pixel-AUROC variant: `{best_pixel.get('variant', '')}` = {fmt(best_pixel.get('pixel_auroc'))}.",
        f"- Best AUPRO variant: `{best_aupro.get('variant', '')}` = {fmt(best_aupro.get('aupro'))}.",
        f"- Current H_geo: pixel={fmt(current.get('pixel_auroc'))}, AUPRO={fmt(current.get('aupro'))}, top5={fmt(current.get('top5_precision'))}.",
        f"- Previous support-normalized multiscale Geo: pixel={fmt(g2.get('pixel_auroc'))}, AUPRO={fmt(g2.get('aupro'))}, top5={fmt(g2.get('top5_precision'))}.",
        f"- Current H_geo is the best pixel variant in {len(current_best_classes)}/{len(class_best)} categories.",
        f"- Categories where another Geo variant is better: {', '.join(str(row['category']) for row in non_current_best) or 'none'}.",
    ]
    lines.extend(f"- {reason}" for reason in reasons)
    lines.extend(
        [
            "",
            "## Workflow 1 Judgment",
            "",
            "- If G1/G2 recover the previous best while G3 is weaker, keep RGB/Cross frozen and roll Geo back to that path before Workflow 2.",
            "- If G5 or G6 is better, Workflow 2 should replace hard/overconfident suppression with soft confidence and capped refinement.",
            "- If foam remains poor across all variants, use class-wise Geo reliability to explain that this category's 3D evidence is not reliable enough yet.",
            "- If no variant reaches pixel >= 0.80 and AUPRO >= 0.55, the next step is targeted 3D representation reconstruction, not image-level fusion.",
            "",
            "## Saved Artifacts",
            "",
            "- `geo_variant_sample_metrics.csv`: one row per sample and Geo variant.",
            "- `geo_variant_summary.csv`: overall, class-level, k-shot and class-k-shot metrics.",
            "- `geo_variant_delta_vs_current.csv`: direct comparison against current H_geo.",
            "- `geo_class_best_variants.csv`: per-category best Geo variant and delta versus current H_geo.",
            "- `geo_surface_diagnostics.csv`: per-sample surface reliability statistics.",
            "- `geo_surface_category_summary.csv`: category-level surface reliability statistics.",
            f"- Case visualizations saved: {len(visual_rows)} PNG files.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = write_baseline_config(args)
    records, map_store, surface_rows = collect_geo_records(args)
    summary_rows = summarize(records, map_store)
    delta_rows = add_delta_rows(summary_rows)
    class_best = class_best_rows(summary_rows)
    surface_summary = summarize_surface(surface_rows)
    visual_rows = save_case_visuals(records, args)

    write_csv(args.output_dir / "geo_variant_sample_metrics.csv", records)
    write_csv(args.output_dir / "geo_variant_summary.csv", summary_rows)
    write_csv(args.output_dir / "geo_variant_delta_vs_current.csv", delta_rows)
    write_csv(args.output_dir / "geo_class_best_variants.csv", class_best)
    write_csv(args.output_dir / "geo_surface_diagnostics.csv", surface_rows)
    write_csv(args.output_dir / "geo_surface_category_summary.csv", surface_summary)
    write_csv(args.output_dir / "geo_case_visualizations.csv", visual_rows)

    report = make_report(args, summary_rows, delta_rows, class_best, surface_summary, visual_rows)
    report_path = args.output_dir / "geo_regression_diagnostic_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"[done] wrote {report_path}")
    print(f"[done] wrote {baseline_path}")


if __name__ == "__main__":
    main()
