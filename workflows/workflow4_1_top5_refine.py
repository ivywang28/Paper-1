from __future__ import annotations

"""
Workflow 4.1 Top5 refinement for H_geo only.

This workflow keeps the current H_geo mainline fixed around raw local point
tokens and normal-support memory. It does not use H_rgb/H_cross, image-level
fusion, routing, reliability selection, final anomaly scores, or test-GT-driven
parameter selection.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics.topk_precision import patch_topk_precision, pixel_topk_precision, topk_hit_mask, upsample_patch_scores
from modules.geo_residual_scoring import (
    residual_peak_contrast_score,
    score_memory_distance_variant,
    support_density_calibrated_score,
)
from modules.raw_local_point_extractor import RawLocalPointExtractorConfig
from modules.raw_surface_encoder import RawSurfaceEncoderConfig
from workflows.workflow4_1_raw_local_surface_encoder import (
    RawMapSample,
    RawVariantSpec,
    aupro_validation_rows,
    category_metrics,
    coerce_grid_mask,
    draw_panel,
    finite_mean,
    group_residual_rows,
    load_real_query_sample,
    load_support_raw_sample,
    make_synthetic_dataset,
    metric_for_map,
    normalize_to_uint8,
    read_csv_file,
    repo_path,
    resolve_data_root,
    resolve_feature_cache,
    safe_float,
    safe_int,
    save_sample_npz,
    score_raw_sample_detailed,
    summarize,
    topk_mean,
    train_raw_variant,
    write_csv,
)


DEFAULT_CATEGORIES = ("bagel", "foam", "potato")
SHADOW_CATEGORIES = ("bagel", "foam", "potato", "rope", "dowel", "carrot")


@dataclass(frozen=True)
class Top5VariantSpec:
    name: str
    raw_spec: RawVariantSpec
    scoring: str = "memory_score"
    alpha: float = 0.7
    beta: float = 0.3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Workflow 4.1 Top5 refinement for H_geo.")
    parser.add_argument("--config", type=Path, default=Path("configs/workflow4_1_top5_refine.yaml"))
    parser.add_argument("--single_input_dir", type=Path, default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow4_1_top5_refine_probe"))
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--token_dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--categories", type=str, nargs="*", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--save_visuals", action="store_true")
    parser.add_argument("--synthetic_smoke", action="store_true")
    return parser.parse_args(argv)


def top5_variant_specs(grid: int, token_dim: int, seed: int) -> list[Top5VariantSpec]:
    base_extractor = dict(
        patch_grid=(grid, grid),
        num_points=32,
        sampling="grid",
        include_normals=True,
        seed=seed,
    )
    base_encoder = dict(
        architecture="pointnet",
        token_dim=token_dim,
        seed=seed,
        use_normal_channel=True,
        use_normal_aux_target=False,
    )
    memory = dict(valid_ratio_filter_quantile=10.0, memory_neighbor_radius=0, k_neighbors=1)
    v4b = RawVariantSpec(
        "V4b_normal_as_input",
        RawLocalPointExtractorConfig(**base_extractor),
        RawSurfaceEncoderConfig(**base_encoder),
        ablation_axis="V4b normal as input",
        **memory,
    )
    v9 = RawVariantSpec(
        "V9_V4b_local_to_global_height",
        RawLocalPointExtractorConfig(**{**base_extractor, "include_global_height_features": True}),
        RawSurfaceEncoderConfig(**base_encoder),
        ablation_axis="V9 local-to-global height",
        **memory,
    )
    return [
        Top5VariantSpec("V4b_normal_as_input", v4b, "memory_score"),
        Top5VariantSpec("V9_V4b_local_to_global_height", v9, "memory_score"),
        Top5VariantSpec("V10_V9_nearest_distance", v9, "nearest"),
        Top5VariantSpec("V11_V9_nearest_mean3_hybrid", v9, "nearest_mean3", alpha=0.7),
        Top5VariantSpec("V12_V9_support_density_calibration", v9, "support_density"),
        Top5VariantSpec("V13_V9_residual_peak_contrast", v9, "peak_contrast", beta=0.3),
        Top5VariantSpec("V14_alignment_check", v9, "memory_score"),
    ]


def score_top5_variant(sample: RawMapSample, trained: Any, spec: Top5VariantSpec) -> tuple[np.ndarray, np.ndarray]:
    memory_score, z_geo, batch = score_raw_sample_detailed(sample, trained)
    query_valid = batch.local_valid.any(axis=-1).reshape(-1)
    if spec.scoring == "memory_score":
        score = memory_score.reshape(-1)
    elif spec.scoring == "nearest":
        score = score_memory_distance_variant(trained.memory, z_geo, query_valid, mode="nearest")
    elif spec.scoring == "nearest_mean3":
        score = score_memory_distance_variant(trained.memory, z_geo, query_valid, mode="nearest_mean3", alpha=spec.alpha)
    elif spec.scoring == "support_density":
        score = support_density_calibrated_score(trained.memory, z_geo, query_valid)
    elif spec.scoring == "peak_contrast":
        score = residual_peak_contrast_score(trained.memory, z_geo, query_valid, beta=spec.beta)
    else:
        raise ValueError(f"Unsupported Top5 scoring mode: {spec.scoring}")
    gh, gw = trained.memory.grid
    return score.reshape(gh, gw).astype(np.float32), z_geo


def metric_for_top5_map(
    scores: np.ndarray,
    sample: RawMapSample,
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
) -> dict[str, float]:
    base = metric_for_map(scores, sample.gt_mask, sample.patch_valid_mask, sample.image_label)
    patch_top5 = patch_topk_precision(scores, sample.gt_mask, sample.patch_valid_mask, 0.05) if sample.image_label == 1 else float("nan")
    pixel_top5 = pixel_topk_precision(scores, pixel_gt, pixel_valid, 0.05) if sample.image_label == 1 else float("nan")
    base.update(
        {
            "top5_precision": pixel_top5,
            "pixel_top5_precision": pixel_top5,
            "patch_top5_precision": patch_top5,
            "patch_top5_minus_pixel_top5": patch_top5 - pixel_top5 if np.isfinite(patch_top5) and np.isfinite(pixel_top5) else float("nan"),
            "image_score_valid_top5": topk_mean(scores, sample.patch_valid_mask, 0.05),
        }
    )
    return base


def collect_top5_records(
    args: argparse.Namespace,
    output_dir: Path,
    specs: list[Top5VariantSpec],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    input_dir = repo_path(args.single_input_dir)
    cache_dir = resolve_feature_cache(args, input_dir)
    data_root = resolve_data_root(args, input_dir)
    rows = read_csv_file(input_dir / "residual_samples.csv")
    grouped = group_residual_rows(rows, set(args.k_shots), args.max_samples, set(args.categories) if args.categories else None)
    records: list[dict[str, Any]] = []
    topk_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []

    for (category, k_shot, repeat_idx), parts in sorted(grouped.items(), key=lambda item: str(item[0])):
        support_ids = [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid]
        support = [payload for sid in support_ids if (payload := load_support_raw_sample(cache_dir, data_root, category, sid, args.grid)) is not None]
        if not support:
            continue
        trained = {spec.name: train_raw_variant(support, spec.raw_spec) for spec in specs}
        for row in parts:
            sample = load_real_query_sample(row, input_dir, cache_dir, data_root, args.grid)
            if sample is None:
                continue
            pixel_gt, gt_source = load_pixel_gt_for_sample(data_root, sample)
            pixel_valid = sample.valid[..., 0].astype(bool)
            variants: dict[str, np.ndarray] = {}
            z_main = None
            for spec in specs:
                score, z_geo = score_top5_variant(sample, trained[spec.name], spec)
                variants[spec.name] = score
                if spec.name == "V9_V4b_local_to_global_height":
                    z_main = z_geo
            sample_dir = output_dir / "samples" / category / f"k{k_shot}" / f"repeat_{repeat_idx}" / f"{sample.defect_type}_{sample.sample_id}"
            npz_path = save_sample_npz(sample_dir, sample, variants, z_main)
            for spec in specs:
                scores = variants[spec.name]
                rec = {
                    "category": category,
                    "k_shot": k_shot,
                    "repeat_idx": repeat_idx,
                    "defect_type": sample.defect_type,
                    "sample_id": sample.sample_id,
                    "image_label": sample.image_label,
                    "variant": spec.name,
                    "variant_group": "raw_encoder",
                    "workflow4_1_npz_path": str(npz_path),
                    "support_samples": ";".join(support_ids),
                    "scoring": spec.scoring,
                }
                rec.update(metric_for_top5_map(scores, sample, pixel_gt, pixel_valid))
                records.append(rec)
                topk_rows.append(topk_diagnostic_row(rec))
                alignment_rows.append(alignment_row(sample, spec.name, scores, pixel_gt, pixel_valid, gt_source, rec))
    return records, topk_rows, alignment_rows


def collect_top5_synthetic_records(
    output_dir: Path,
    grid: int,
    seed: int,
    save_visuals: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    support_by_category, query_samples = make_synthetic_dataset(grid=grid, seed=seed)
    specs = top5_variant_specs(grid, token_dim=8, seed=seed)
    records: list[dict[str, Any]] = []
    topk_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    for category, support in support_by_category.items():
        trained = {spec.name: train_raw_variant(support, spec.raw_spec) for spec in specs}
        for sample in [s for s in query_samples if s.category == category]:
            pixel_gt = upsample_binary(sample.gt_mask, sample.xyz.shape[:2])
            pixel_valid = sample.valid[..., 0].astype(bool)
            variants = {}
            z_main = None
            for spec in specs:
                score, z_geo = score_top5_variant(sample, trained[spec.name], spec)
                variants[spec.name] = score
                if spec.name == "V9_V4b_local_to_global_height":
                    z_main = z_geo
            npz_path = save_sample_npz(output_dir / "samples" / category / f"{sample.defect_type}_{sample.sample_id}", sample, variants, z_main)
            for spec in specs:
                rec = {
                    "category": category,
                    "k_shot": 1,
                    "repeat_idx": 0,
                    "defect_type": sample.defect_type,
                    "sample_id": sample.sample_id,
                    "image_label": sample.image_label,
                    "variant": spec.name,
                    "variant_group": "raw_encoder",
                    "workflow4_1_npz_path": str(npz_path),
                    "support_samples": "synthetic",
                    "scoring": spec.scoring,
                }
                rec.update(metric_for_top5_map(variants[spec.name], sample, pixel_gt, pixel_valid))
                records.append(rec)
                topk_rows.append(topk_diagnostic_row(rec))
                alignment_rows.append(alignment_row(sample, spec.name, variants[spec.name], pixel_gt, pixel_valid, "synthetic_upsampled_patch_gt", rec))
    visual_rows = save_top5_visual_artifacts(output_dir, records) if save_visuals else []
    return records, topk_rows, alignment_rows, visual_rows


def topk_diagnostic_row(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "category": rec.get("category"),
        "defect_type": rec.get("defect_type"),
        "sample_id": rec.get("sample_id"),
        "variant": rec.get("variant"),
        "pixel_top5_precision": rec.get("pixel_top5_precision"),
        "patch_top5_precision": rec.get("patch_top5_precision"),
        "patch_top5_minus_pixel_top5": rec.get("patch_top5_minus_pixel_top5"),
        "sample_pixel_auroc": rec.get("sample_pixel_auroc"),
        "aupro_scope": "pooled_in_summary",
    }


def alignment_row(
    sample: RawMapSample,
    variant: str,
    scores: np.ndarray,
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    gt_source: str,
    rec: dict[str, Any],
) -> dict[str, Any]:
    image_h, image_w = sample.xyz.shape[:2]
    grid_h, grid_w = scores.shape
    patch_gap = safe_float(rec.get("patch_top5_minus_pixel_top5"))
    return {
        "category": sample.category,
        "defect_type": sample.defect_type,
        "sample_id": sample.sample_id,
        "variant": variant,
        "patch_grid": f"{grid_h}x{grid_w}",
        "pixel_shape": f"{image_h}x{image_w}",
        "upsampling_mode": "nearest",
        "crop_padding_offset_y": 0,
        "crop_padding_offset_x": 0,
        "patch_center_first": patch_center_text(0, 0, grid_h, grid_w, image_h, image_w),
        "patch_center_last": patch_center_text(grid_h - 1, grid_w - 1, grid_h, grid_w, image_h, image_w),
        "valid_patch_count": int(np.sum(sample.patch_valid_mask)),
        "valid_pixel_count": int(np.sum(pixel_valid)),
        "gt_source": gt_source,
        "pixel_top5_precision": rec.get("pixel_top5_precision"),
        "patch_top5_precision": rec.get("patch_top5_precision"),
        "patch_minus_pixel_top5": patch_gap,
        "possible_alignment_issue": bool(np.isfinite(patch_gap) and patch_gap > 0.05),
    }


def patch_center_text(gy: int, gx: int, grid_h: int, grid_w: int, image_h: int, image_w: int) -> str:
    cy = (gy + 0.5) * image_h / max(grid_h, 1)
    cx = (gx + 0.5) * image_w / max(grid_w, 1)
    return f"y={cy:.2f},x={cx:.2f}"


def load_pixel_gt_for_sample(data_root: Path | None, sample: RawMapSample) -> tuple[np.ndarray, str]:
    if sample.image_label == 0:
        return np.zeros(sample.xyz.shape[:2], dtype=np.uint8), "normal_zero_gt"
    if data_root is not None:
        path = find_pixel_gt_path(data_root, sample)
        if path is not None:
            if path.suffix.lower() in {".npy", ".npz"}:
                arr = np.load(path)
                if isinstance(arr, np.lib.npyio.NpzFile):
                    with arr as data:
                        key = "gt_mask" if "gt_mask" in data.files else data.files[0]
                        mask = data[key]
                else:
                    mask = arr
            else:
                mask = np.asarray(Image.open(path).convert("L"))
            return coerce_pixel_mask(mask, sample.xyz.shape[:2]), str(path)
    return upsample_binary(sample.gt_mask, sample.xyz.shape[:2]), "fallback_upsampled_patch_gt"


def find_pixel_gt_path(data_root: Path, sample: RawMapSample) -> Path | None:
    base = data_root / sample.category / "test" / sample.defect_type
    stems = candidate_sample_stems(sample.sample_id)
    for subdir in ("gt", "ground_truth", "mask"):
        for stem in stems:
            for ext in (".png", ".tif", ".tiff", ".npy", ".npz"):
                path = base / subdir / f"{stem}{ext}"
                if path.exists():
                    return path
    return None


def candidate_sample_stems(sample_id: str) -> list[str]:
    stems = [str(sample_id)]
    try:
        value = int(sample_id)
        stems.extend([f"{value:03d}", f"{value:04d}", f"{value:06d}"])
    except ValueError:
        pass
    out = []
    for stem in stems:
        if stem not in out:
            out.append(stem)
    return out


def coerce_pixel_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    image = Image.fromarray((arr > 0).astype(np.uint8) * 255)
    if image.size != (shape[1], shape[0]):
        image = image.resize((shape[1], shape[0]), Image.Resampling.NEAREST)
    return (np.asarray(image) > 0).astype(np.uint8)


def upsample_binary(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return (upsample_patch_scores(np.asarray(mask, dtype=np.float32), shape, mode="nearest") > 0.5).astype(np.uint8)


def save_top5_visual_artifacts(output_dir: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in records:
        if safe_int(rec.get("image_label")) != 1:
            continue
        npz_path = Path(str(rec["workflow4_1_npz_path"]))
        with np.load(npz_path) as data:
            score = data[str(rec["variant"])].astype(np.float32)
            gt = data["gt_mask"].astype(np.float32)
            valid = data["valid_mask"].astype(bool)
        stem = f"{rec['defect_type']}_{rec['sample_id']}"
        heat = output_dir / "heatmaps" / str(rec["category"]) / str(rec["variant"]) / f"{stem}.png"
        top = output_dir / "top5_hits" / str(rec["category"]) / str(rec["variant"]) / f"{stem}.png"
        draw_panel([("H_geo", score), ("GT", gt)], heat)
        draw_panel([("Top5", topk_hit_mask(score, valid, 0.05).astype(np.float32)), ("GT", gt)], top)
        rows.append({"kind": "heatmap", "category": rec["category"], "variant": rec["variant"], "path": str(heat)})
        rows.append({"kind": "top5_hit", "category": rec["category"], "variant": rec["variant"], "path": str(top)})
    return rows


def write_top5_report(
    output_dir: Path,
    summary_rows: list[dict[str, Any]],
    category_rows: list[dict[str, Any]],
    aupro_rows: list[dict[str, Any]],
    alignment_rows: list[dict[str, Any]],
) -> None:
    by_variant = {r["variant"]: r for r in summary_rows}
    eligible = [
        r
        for r in summary_rows
        if safe_float(r.get("pixel_auroc")) >= 0.78 and safe_float(r.get("aupro")) >= 0.55 and safe_float(r.get("top5_precision")) >= 0.16
    ]
    best = max(summary_rows, key=lambda r: safe_float(r.get("top5_precision"))) if summary_rows else {}
    best_eligible = max(eligible, key=lambda r: safe_float(r.get("top5_precision")), default={})
    v4b = by_variant.get("V4b_normal_as_input", {})
    v9 = by_variant.get("V9_V4b_local_to_global_height", {})
    v10 = by_variant.get("V10_V9_nearest_distance", {})
    v11 = by_variant.get("V11_V9_nearest_mean3_hybrid", {})
    v12 = by_variant.get("V12_V9_support_density_calibration", {})
    v13 = by_variant.get("V13_V9_residual_peak_contrast", {})
    invalid_aupro = [r for r in aupro_rows if r.get("aupro_status") != "valid"]
    category_lookup = {(r.get("category"), r.get("variant")): r for r in category_rows}
    v4b_bagel = category_lookup.get(("bagel", "V4b_normal_as_input"), {})
    v4b_foam = category_lookup.get(("foam", "V4b_normal_as_input"), {})
    v9_bagel = category_lookup.get(("bagel", "V9_V4b_local_to_global_height"), {})
    v9_foam = category_lookup.get(("foam", "V9_V4b_local_to_global_height"), {})
    v9_hurts_focus = (
        safe_float(v9_bagel.get("pixel_auroc")) + 1e-6 < safe_float(v4b_bagel.get("pixel_auroc")) - 0.005
        or safe_float(v9_foam.get("pixel_auroc")) + 1e-6 < safe_float(v4b_foam.get("pixel_auroc")) - 0.005
        or (safe_float(v4b_foam.get("pixel_auroc")) >= 0.75 and safe_float(v9_foam.get("pixel_auroc")) < 0.75)
    )
    v9_merge = (
        safe_float(v9.get("pixel_auroc")) >= safe_float(v4b.get("pixel_auroc"))
        and safe_float(v9.get("top5_precision")) >= safe_float(v4b.get("top5_precision"))
        and not v9_hurts_focus
    )
    candidate = best_eligible or best
    variant = str(candidate.get("variant", ""))
    criteria = {
        "mean_pixel_ge_0.78": safe_float(candidate.get("pixel_auroc")) >= 0.78,
        "aupro_ge_0.55": safe_float(candidate.get("aupro")) >= 0.55,
        "top5_ge_0.16": safe_float(candidate.get("top5_precision")) >= 0.16,
        "foam_ge_0.75": safe_float(category_lookup.get(("foam", variant), {}).get("pixel_auroc")) >= 0.75,
        "bagel_ge_0.70": safe_float(category_lookup.get(("bagel", variant), {}).get("pixel_auroc")) >= 0.70,
        "potato_ge_0.65": safe_float(category_lookup.get(("potato", variant), {}).get("pixel_auroc")) >= 0.65,
        "real_aupro_valid": len(invalid_aupro) == 0,
    }
    proceed = bool(best_eligible) and all(criteria.values())
    align_issues = [r for r in alignment_rows if str(r.get("possible_alignment_issue")).lower() == "true"]
    lines = [
        "# Workflow 4.1 Top5 Refine Report",
        "",
        "## Judgment",
        "",
        f"- Best Top5 variant: `{best.get('variant', '')}` pixel={safe_float(best.get('pixel_auroc')):.4f}, AUPRO={safe_float(best.get('aupro')):.4f}, Top5={safe_float(best.get('top5_precision')):.4f}.",
        f"- Passing variant under pixel>=0.78, AUPRO>=0.55, Top5>=0.16: `{best_eligible.get('variant', 'none')}`.",
        f"- Real AUPRO invalid rows: {len(invalid_aupro)}.",
        f"- 6-class shadow validation: {'yes' if proceed else 'no'}.",
        "",
        "## Required Answers",
        "",
        f"1. Variant meeting pixel>=0.78, AUPRO>=0.55, Top5>=0.16: `{best_eligible.get('variant', 'none')}`.",
        f"2. Local-to-global height default decision: {'yes' if v9_merge else 'keep as ablation for now'}; V4b pixel={safe_float(v4b.get('pixel_auroc')):.4f}, Top5={safe_float(v4b.get('top5_precision')):.4f}; V9 pixel={safe_float(v9.get('pixel_auroc')):.4f}, Top5={safe_float(v9.get('top5_precision')):.4f}; foam V4b={safe_float(v4b_foam.get('pixel_auroc')):.4f}, foam V9={safe_float(v9_foam.get('pixel_auroc')):.4f}.",
        f"3. Nearest distance: pixel={safe_float(v10.get('pixel_auroc')):.4f}, AUPRO={safe_float(v10.get('aupro')):.4f}, Top5={safe_float(v10.get('top5_precision')):.4f}.",
        f"4. Hybrid nearest+mean3: pixel={safe_float(v11.get('pixel_auroc')):.4f}, AUPRO={safe_float(v11.get('aupro')):.4f}, Top5={safe_float(v11.get('top5_precision')):.4f}; nearest Top5={safe_float(v10.get('top5_precision')):.4f}.",
        f"5. Support density calibration: pixel={safe_float(v12.get('pixel_auroc')):.4f}, AUPRO={safe_float(v12.get('aupro')):.4f}, Top5={safe_float(v12.get('top5_precision')):.4f}.",
        f"6. Residual peak contrast: pixel={safe_float(v13.get('pixel_auroc')):.4f}, AUPRO={safe_float(v13.get('aupro')):.4f}, Top5={safe_float(v13.get('top5_precision')):.4f}.",
        f"7. Patch-vs-pixel Top5 alignment issues: {len(align_issues)} rows flagged.",
        f"8. Current H_geo can enter 6-class shadow validation: {'yes' if proceed else 'no'}.",
        "",
        "## Success Criteria",
        "",
    ]
    lines.extend([f"- {key}: {value}" for key, value in criteria.items()])
    (output_dir / "workflow4_1_top5_refine_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_top5_refine(args: argparse.Namespace) -> None:
    output_dir = repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = top5_variant_specs(args.grid, args.token_dim, args.seed)
    records, topk_rows, alignment_rows = collect_top5_records(args, output_dir, specs)
    if not records:
        raise RuntimeError("No Workflow 4.1 Top5 refinement records were produced.")
    summary_rows = summarize(records)
    category_rows = category_metrics(records)
    aupro_rows = aupro_validation_rows(records)
    visual_rows = save_top5_visual_artifacts(output_dir, records) if args.save_visuals else []
    write_csv(output_dir / "workflow4_1_top5_refine_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_1_top5_refine_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_1_top5_refine_category_metrics.csv", category_rows)
    write_csv(output_dir / "workflow4_1_top5_refine_topk_diagnostics.csv", topk_rows)
    write_csv(output_dir / "workflow4_1_top5_refine_alignment_check.csv", alignment_rows)
    write_csv(output_dir / "workflow4_1_top5_refine_aupro_validation.csv", aupro_rows)
    if visual_rows:
        write_csv(output_dir / "workflow4_1_top5_refine_visualizations.csv", visual_rows)
    write_top5_report(output_dir, summary_rows, category_rows, aupro_rows, alignment_rows)
    (output_dir / "workflow4_1_top5_refine_run_config.json").write_text(json.dumps({"run_mode": "real_top5_refine", **vars(args)}, indent=2, default=str), encoding="utf-8")


def run_top5_refine_synthetic_smoke(output_dir: Path, grid: int = 4, seed: int = 0, save_visuals: bool = True) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    records, topk_rows, alignment_rows, visual_rows = collect_top5_synthetic_records(output_dir, grid, seed, save_visuals)
    summary_rows = summarize(records)
    category_rows = category_metrics(records)
    aupro_rows = aupro_validation_rows(records)
    write_csv(output_dir / "workflow4_1_top5_refine_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_1_top5_refine_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_1_top5_refine_category_metrics.csv", category_rows)
    write_csv(output_dir / "workflow4_1_top5_refine_topk_diagnostics.csv", topk_rows)
    write_csv(output_dir / "workflow4_1_top5_refine_alignment_check.csv", alignment_rows)
    write_csv(output_dir / "workflow4_1_top5_refine_aupro_validation.csv", aupro_rows)
    if visual_rows:
        write_csv(output_dir / "workflow4_1_top5_refine_visualizations.csv", visual_rows)
    write_top5_report(output_dir, summary_rows, category_rows, aupro_rows, alignment_rows)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.synthetic_smoke:
        run_top5_refine_synthetic_smoke(repo_path(args.output_dir), grid=max(4, min(args.grid, 4)), seed=args.seed, save_visuals=args.save_visuals)
        return
    run_top5_refine(args)


if __name__ == "__main__":
    main()
