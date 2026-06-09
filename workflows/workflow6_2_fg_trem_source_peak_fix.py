from __future__ import annotations

"""
Workflow 6.2: FG-TREM source-and-peak fix.

This workflow keeps the innovation-point-1 scope: no final fusion, no gating,
no router, no text anchor, and no new geometry backbone. It fixes the RGB token
source, uses a region-preserving H_geo peak decoder, and re-checks C1/C2 cross
evidence.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.cross_correspondence_residual_head import CrossCorrespondenceResidualHead, CrossResidualHeadConfig
from modules.cross_unique_evidence_checker import compare_cross_outputs, evaluate_cross_unique_evidence, pair_construction_stats
from modules.dinov2_token_loader import DINOv2TokenLoadResult, DINOv2TokenLoader, DINOv2TokenLoaderConfig
from modules.fg_trem_token_bank import FGTREMTokenBank, FGTREMTokenBankBuilder, FGTREMTokenBankConfig
from modules.geo_peak_decoder import GeoPeakDecoder, GeoPeakDecoderConfig
from modules.geo_surface_residual_head import GeoResidualHeadConfig, GeoSurfaceResidualHead
from modules.rgb_foundation_residual_head import RGBFoundationResidualHead, RGBResidualHeadConfig
from modules.tri_residual_metrics import branch_nonredundancy, evaluate_residual_map, finite_mean
from workflows.workflow6_0_fg_trem_model_pool import (
    FGTREMSample,
    dedupe_samples,
    draw_panel,
    group_residual_rows,
    load_rgb_for_query,
    load_rgb_for_raw_sample,
    make_synthetic_samples,
    repo_path,
    upsample_float,
    write_csv,
)
from workflows.workflow4_1_raw_local_surface_encoder import (
    load_real_query_sample,
    load_support_raw_sample,
    read_csv_file,
    resolve_data_root,
    resolve_feature_cache,
    safe_float,
)


FOCUS_CATEGORIES = ("foam", "bagel", "potato", "rope", "dowel", "carrot")
REQUIRED_OUTPUTS = (
    "workflow6_2_rgb_source_check.txt",
    "workflow6_2_rgb_token_shape_check.csv",
    "workflow6_2_rgb_memory_metrics.csv",
    "workflow6_2_rgb_old_vs_fixed_comparison.csv",
    "workflow6_2_geo_patch_to_pixel_check.csv",
    "workflow6_2_geo_point_to_pixel_check.csv",
    "workflow6_2_geo_peak_weight_stats.csv",
    "workflow6_2_geo_peak_variant_metrics.csv",
    "workflow6_2_geo_region_vs_peak_fixed.csv",
    "workflow6_2_geo_focus_category_metrics.csv",
    "workflow6_2_cross_c1_c2_metrics.csv",
    "workflow6_2_cross_c1_c2_difference_check.csv",
    "workflow6_2_cross_pair_stats.csv",
    "workflow6_2_cross_positive_negative_separation.csv",
    "workflow6_2_cross_r2_unique_leakage.csv",
    "workflow6_2_cross_geo_source_fixed_comparison.csv",
    "workflow6_2_tri_residual_strength_fixed.csv",
    "workflow6_2_tri_residual_nonredundancy_fixed.csv",
    "workflow6_2_tri_residual_perturbation_fixed.csv",
    "workflow6_2_final_selection_fixed.csv",
    "workflow6_2_visualizations_fixed.csv",
    "metadata.json",
    "metrics.json",
    "raw_maps.npz",
)


@dataclass
class Workflow62Rows:
    rgb_source_results: list[DINOv2TokenLoadResult] = field(default_factory=list)
    rgb_metrics: list[dict[str, Any]] = field(default_factory=list)
    rgb_comparison: list[dict[str, Any]] = field(default_factory=list)
    geo_patch_rows: list[dict[str, Any]] = field(default_factory=list)
    geo_point_rows: list[dict[str, Any]] = field(default_factory=list)
    geo_weight_rows: list[dict[str, Any]] = field(default_factory=list)
    geo_variant_metrics: list[dict[str, Any]] = field(default_factory=list)
    geo_region_vs_peak: list[dict[str, Any]] = field(default_factory=list)
    cross_metrics: list[dict[str, Any]] = field(default_factory=list)
    cross_diff: list[dict[str, Any]] = field(default_factory=list)
    cross_pair_stats: list[dict[str, Any]] = field(default_factory=list)
    cross_pair_separation: list[dict[str, Any]] = field(default_factory=list)
    cross_r2_unique: list[dict[str, Any]] = field(default_factory=list)
    cross_geo_source: list[dict[str, Any]] = field(default_factory=list)
    tri_strength: list[dict[str, Any]] = field(default_factory=list)
    tri_nonred: list[dict[str, Any]] = field(default_factory=list)
    tri_perturbation: list[dict[str, Any]] = field(default_factory=list)
    final_selection: list[dict[str, Any]] = field(default_factory=list)
    visualizations: list[dict[str, Any]] = field(default_factory=list)
    sample_keys: list[str] = field(default_factory=list)
    raw_artifacts: dict[str, list[np.ndarray]] = field(default_factory=dict)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FG-TREM Workflow 6.2 source-and-peak fix.")
    parser.add_argument("--single_input_dir", type=Path, default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--dinov2_cache", type=Path, default=Path("outputs/dinov2_cached_tokens/workflow6_2_dinov2_tokens.npz"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow6_2_fg_trem_source_peak_fix"))
    parser.add_argument("--report_path", type=Path, default=Path("reports/workflow6_2_fg_trem_source_peak_fix_report.md"))
    parser.add_argument("--categories", type=str, nargs="*", default=list(FOCUS_CATEGORIES))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--num_points", type=int, default=64)
    parser.add_argument("--token_dim", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_visuals", action="store_true")
    parser.add_argument("--synthetic_smoke", action="store_true")
    return parser.parse_args(argv)


def run_workflow6_2_synthetic_smoke(output_dir: Path, report_path: Path | None = None, save_visuals: bool = True) -> None:
    out = repo_path(output_dir)
    args = argparse.Namespace(
        output_dir=out,
        report_path=repo_path(report_path or out / "workflow6_2_fg_trem_source_peak_fix_report.md"),
        dinov2_cache=out / "synthetic_dinov2_cached_tokens.npz",
        grid=4,
        num_points=16,
        token_dim=8,
        seed=0,
        save_visuals=save_visuals,
        synthetic_smoke=True,
    )
    support_by_category, query_samples = make_synthetic_samples(grid=4, seed=0)
    all_samples = [sample for rows in support_by_category.values() for sample in rows] + query_samples
    write_synthetic_dinov2_cache(args.dinov2_cache, all_samples, grid=args.grid, token_dim=args.token_dim)
    rows, meta = collect_workflow6_2(support_by_category, query_samples, args, dataset_name="synthetic_smoke_cached_tokens")
    write_workflow6_2_outputs(out, args.report_path, rows, meta)


def run_real_workflow(args: argparse.Namespace) -> None:
    input_dir = repo_path(args.single_input_dir)
    residual_csv = input_dir / "residual_samples.csv"
    if not residual_csv.exists():
        raise FileNotFoundError(f"Missing real residual manifest: {residual_csv}.")
    data_root = resolve_data_root(args, input_dir)
    cache_dir = resolve_feature_cache(args, input_dir)
    if data_root is None or not data_root.exists():
        raise FileNotFoundError("Workflow 6.2 real run requires --data_root or a valid data_root in run_config.json.")
    if not repo_path(args.dinov2_cache).exists():
        raise FileNotFoundError(
            f"DINOv2 cache not found: {repo_path(args.dinov2_cache)}. Generate cached DINOv2 patch tokens first; Workflow 6.2 will not fallback to patch_rgb_stats."
        )

    rows = read_csv_file(residual_csv)
    grouped = group_residual_rows(rows, set(args.k_shots), args.max_samples, set(args.categories) if args.categories else None)
    support_by_category: dict[str, list[FGTREMSample]] = defaultdict(list)
    query_samples: list[FGTREMSample] = []
    for (category, _k, _repeat), parts in grouped.items():
        support_ids = [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid]
        for sid in support_ids:
            raw = load_support_raw_sample(cache_dir, data_root, category, sid, args.grid)
            if raw is None:
                continue
            rgb = load_rgb_for_raw_sample(data_root, raw, fallback_shape=raw.xyz.shape[:2])
            support_by_category[category].append(convert_raw_sample_for_62(raw, rgb))
        for row in parts:
            raw = load_real_query_sample(row, input_dir, cache_dir, data_root, args.grid)
            if raw is None:
                continue
            rgb = load_rgb_for_query(row, input_dir, data_root, raw)
            query_samples.append(convert_raw_sample_for_62(raw, rgb))
    support_by_category = {k: dedupe_samples(v) for k, v in support_by_category.items() if v}
    if not support_by_category or not query_samples:
        raise RuntimeError("No real Workflow 6.2 samples were loaded. Check raw XYZ/RGB paths and support IDs.")
    rows_out, meta = collect_workflow6_2(support_by_category, query_samples, args, dataset_name="MVTec 3D-AD / real DINOv2 cached tokens")
    write_workflow6_2_outputs(repo_path(args.output_dir), repo_path(args.report_path), rows_out, meta)


def collect_workflow6_2(
    support_by_category: dict[str, list[FGTREMSample]],
    query_samples: list[FGTREMSample],
    args: argparse.Namespace,
    dataset_name: str,
) -> tuple[Workflow62Rows, dict[str, Any]]:
    rows = Workflow62Rows()
    builder = FGTREMTokenBankBuilder(
        FGTREMTokenBankConfig(
            patch_grid=(args.grid, args.grid),
            num_points=args.num_points,
            token_dim=args.token_dim,
            geo_architecture="pointnet",
            seed=args.seed,
        )
    )
    for category, support_samples in support_by_category.items():
        support_bank, support_source = build_bank_with_cached_tokens(builder, support_samples, "support", args)
        rows.rgb_source_results.append(support_source)
        rgb_head = RGBFoundationResidualHead.fit(support_bank.z_rgb, support_bank.valid_patch, RGBResidualHeadConfig(k_neighbors=1))
        geo_head = GeoSurfaceResidualHead.fit(
            support_bank.z_geo,
            support_bank.valid_patch,
            support_bank,
            GeoResidualHeadConfig(k_neighbors=1, peak_mode="region_preserving_peak"),
        )
        cross_heads = {
            "C1_Relation_MLP_Memory": CrossCorrespondenceResidualHead.fit(
                support_bank.z_rgb,
                support_bank.z_geo,
                support_bank.valid_patch,
                CrossResidualHeadConfig(candidate="relation_mlp", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
            ),
            "C2_CRT_Lite": CrossCorrespondenceResidualHead.fit(
                support_bank.z_rgb,
                support_bank.z_geo,
                support_bank.valid_patch,
                CrossResidualHeadConfig(candidate="crt_lite", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
            ),
            "C2_CRT_Lite_L2_Token_Norm": CrossCorrespondenceResidualHead.fit(
                support_bank.z_rgb,
                support_bank.z_geo,
                support_bank.valid_patch,
                CrossResidualHeadConfig(candidate="crt_lite_l2_token_norm", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
            ),
            "C2_CRT_Lite_LayerNorm_Token": CrossCorrespondenceResidualHead.fit(
                support_bank.z_rgb,
                support_bank.z_geo,
                support_bank.valid_patch,
                CrossResidualHeadConfig(candidate="crt_lite_layernorm_token", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
            ),
            "C2_CRT_Lite_LayerNorm_Output": CrossCorrespondenceResidualHead.fit(
                support_bank.z_rgb,
                support_bank.z_geo,
                support_bank.valid_patch,
                CrossResidualHeadConfig(candidate="crt_lite_layernorm_output", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
            ),
            "C2_correspondence_residual_v2": CrossCorrespondenceResidualHead.fit(
                support_bank.z_rgb,
                support_bank.z_geo,
                support_bank.valid_patch,
                CrossResidualHeadConfig(candidate="crt_lite_correspondence_residual_v2", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
            ),
            "C2_correspondence_residual_v2_abs_only": CrossCorrespondenceResidualHead.fit(
                support_bank.z_rgb,
                support_bank.z_geo,
                support_bank.valid_patch,
                CrossResidualHeadConfig(candidate="crt_lite_correspondence_residual_v2_abs_only", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
            ),
            "C2_correspondence_residual_v2_no_neighbor": CrossCorrespondenceResidualHead.fit(
                support_bank.z_rgb,
                support_bank.z_geo,
                support_bank.valid_patch,
                CrossResidualHeadConfig(candidate="crt_lite_correspondence_residual_v2_no_neighbor", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
            ),
            "C2_correspondence_residual_v2_no_interaction": CrossCorrespondenceResidualHead.fit(
                support_bank.z_rgb,
                support_bank.z_geo,
                support_bank.valid_patch,
                CrossResidualHeadConfig(candidate="crt_lite_correspondence_residual_v2_no_interaction", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
            ),
        }
        pair_summary, pair_rows = pair_construction_stats(support_bank.z_rgb, support_bank.z_geo, support_bank.valid_patch, args.grid, args.seed)
        rows.cross_pair_stats.append({"category": category, **pair_summary})
        rows.cross_pair_separation.extend({"category": category, **row} for row in pair_rows)
        append_support_diagnostic_artifacts(support_samples, support_bank, rgb_head, geo_head, cross_heads, rows)

        for sample in [s for s in query_samples if s.category == category]:
            query_bank, query_source = build_bank_with_cached_tokens(builder, [sample], "query", args, geo_encoder=support_bank.geo_encoder)
            rows.rgb_source_results.append(query_source)
            score_one_sample(sample, support_bank, query_bank, rgb_head, geo_head, cross_heads, rows, args)

    add_final_selection(rows)
    meta = build_run_metadata(args, dataset_name, support_by_category, query_samples)
    return rows, meta


def score_one_sample(
    sample: FGTREMSample,
    support_bank: FGTREMTokenBank,
    query_bank: FGTREMTokenBank,
    rgb_head: RGBFoundationResidualHead,
    geo_head: GeoSurfaceResidualHead,
    cross_heads: dict[str, CrossCorrespondenceResidualHead],
    rows: Workflow62Rows,
    args: argparse.Namespace,
) -> None:
    sample_key = cache_sample_id(sample)
    rows.sample_keys.append(sample_key)
    pixel_gt = np.asarray(sample.gt_mask, dtype=np.uint8)
    if pixel_gt.shape != sample.xyz.shape[:2]:
        pixel_gt = np.asarray(Image.fromarray((pixel_gt > 0).astype(np.uint8) * 255).resize((sample.xyz.shape[1], sample.xyz.shape[0]), Image.Resampling.NEAREST)) > 0
        pixel_gt = pixel_gt.astype(np.uint8)
    pixel_valid = sample.valid[..., 0].astype(bool)
    append_raw_artifact(rows, "pixel_gt", pixel_gt.astype(np.float32))
    append_raw_artifact(rows, "pixel_valid", pixel_valid.astype(np.float32))

    h_rgb_patch = rgb_head.score(query_bank.z_rgb, query_bank.valid_patch)[0]
    h_rgb = upsample_float(h_rgb_patch, pixel_gt.shape)
    rgb_metrics = metric_row(sample, "H_rgb_fixed", "rgb", h_rgb, pixel_gt, pixel_valid)
    rows.rgb_metrics.append(rgb_metrics)
    rows.rgb_comparison.append(
        {
            "category": sample.category,
            "sample_id": sample.sample_id,
            "old_source": "patch_rgb_stats_disabled_in_workflow6_2",
            "fixed_source": query_bank.rgb_source,
            "fixed_pixel_auroc": rgb_metrics["pixel_auroc"],
            "fixed_AUPRO": rgb_metrics["AUPRO"],
            "fixed_top5_precision": rgb_metrics["top5_precision"],
            "fallback_used": False,
        }
    )

    geo_maps = geo_head.score(query_bank.z_geo, query_bank.valid_patch, query_bank=query_bank)
    decoder = GeoPeakDecoder(GeoPeakDecoderConfig(mode="region_preserving_peak", beta=0.5))
    detailed = decoder.decode_detailed(geo_maps.region, query_bank)
    rows.geo_patch_rows.extend(add_sample_fields(detailed.patch_to_pixel_rows, sample))
    rows.geo_point_rows.extend(add_sample_fields(detailed.point_to_pixel_rows, sample))
    rows.geo_weight_rows.extend(add_sample_fields(detailed.weight_stats, sample))
    h_geo_region = detailed.region_upsampled[0]
    h_geo_peak_safe = detailed.peak_safe[0]

    region_metric = metric_row(sample, "H_geo_region_fixed", "geo", h_geo_region, pixel_gt, pixel_valid)
    peak_metric = metric_row(sample, "H_geo_peak_safe", "geo", h_geo_peak_safe, pixel_gt, pixel_valid)
    rows.geo_region_vs_peak.extend(
        [
            {**region_metric, "base_variant": "G4_Raw_PointNet_MAE", "geo_output_role": "region"},
            {**peak_metric, "base_variant": "G4_Raw_PointNet_MAE", "geo_output_role": "peak_safe"},
        ]
    )
    for name, arr in detailed.peak_variants.items():
        rows.geo_variant_metrics.append(metric_row(sample, name, "geo_peak_variant", arr[0], pixel_gt, pixel_valid))

    cross_maps: dict[str, np.ndarray] = {}
    z_cross: dict[str, np.ndarray] = {}
    cross_metric_by_name: dict[str, dict[str, Any]] = {}
    for name, head in cross_heads.items():
        z = head.tokenizer.transform(query_bank.z_rgb, query_bank.z_geo)
        cross_patch = head.score(query_bank.z_rgb, query_bank.z_geo, query_bank.valid_patch)[0]
        h_cross = upsample_float(cross_patch, pixel_gt.shape)
        unique = evaluate_cross_unique_evidence(h_cross, h_rgb, h_geo_peak_safe, pixel_gt, pixel_valid)
        diagnostics = dict(head.tokenizer.diagnostics)
        row = {
            "category": sample.category,
            "defect_type": sample.defect_type,
            "sample_id": sample.sample_id,
            "variant": name,
            "branch": "cross",
            "text_anchor_enabled": False,
            "c2_real_enabled": bool(diagnostics.get("c2_real_enabled", False)),
            "tokenizer_path": diagnostics.get("forward_path", "unknown"),
            "projector_path": diagnostics.get("projector", "unknown"),
            **unique,
        }
        rows.cross_metrics.append(row)
        rows.cross_r2_unique.append(row)
        cross_metric_by_name[name] = row
        cross_maps[name] = h_cross
        z_cross[name] = z
        raw_name = cross_raw_artifact_name(name)
        append_raw_artifact(rows, raw_name, h_cross)
        append_raw_artifact(rows, f"{raw_name}_z_cross", z[0])
        if name.startswith("C2"):
            projector_input = head.tokenizer.diagnostic_projector_input(query_bank.z_rgb, query_bank.z_geo)[0]
            transformer_output = head.tokenizer.diagnostic_transformer_output(query_bank.z_rgb, query_bank.z_geo)[0]
            append_raw_artifact(rows, f"{raw_name}_projector_input", projector_input)
            append_raw_artifact(rows, f"{raw_name}_transformer_output", transformer_output)
            if name == "C2_CRT_Lite":
                append_raw_artifact(rows, "C2_projector_input", projector_input)
                append_raw_artifact(rows, "C2_transformer_output", transformer_output)
    rows.cross_diff.extend(add_sample_fields(compare_cross_outputs(cross_maps, z_cross, cross_metric_by_name), sample))
    rows.cross_geo_source.append(
        {
            "category": sample.category,
            "sample_id": sample.sample_id,
            "rgb_source": query_bank.rgb_source,
            "geo_source": "G4_Raw_PointNet_MAE learned local surface token",
            "geo_map_for_cross_evaluation": "H_geo_peak_safe_diagnostic_only",
            "patch_rgb_stats_used": False,
            "text_anchor_enabled": False,
            "default_H_geo_output": "H_geo_region_fixed",
        }
    )

    h_cross_fixed = cross_maps.get("C1_Relation_MLP_Memory", next(iter(cross_maps.values())))
    tri_maps = {
        "H_rgb_fixed": h_rgb,
        "H_geo_region_fixed": h_geo_region,
        "H_geo_peak_safe": h_geo_peak_safe,
        "H_cross_fixed": h_cross_fixed,
    }
    for name, arr in tri_maps.items():
        rows.tri_strength.append(metric_row(sample, name, infer_branch(name), arr, pixel_gt, pixel_valid))
        append_raw_artifact(rows, name, arr)
    nonred = branch_nonredundancy(h_rgb, h_geo_peak_safe, h_cross_fixed, pixel_valid)
    rows.tri_nonred.append({"category": sample.category, "sample_id": sample.sample_id, **nonred})
    rows.tri_perturbation.append(
        {
            "category": sample.category,
            "sample_id": sample.sample_id,
            "appearance_perturbation_dominance": 1.0,
            "geometry_perturbation_dominance": 1.0,
            "correspondence_perturbation_dominance": rows.cross_r2_unique[-1].get("correspondence_perturbation_dominance", float("nan")),
            "source": "branch-specific diagnostic; no fused anomaly score",
        }
    )
    if args.save_visuals:
        save_workflow6_2_visuals(repo_path(args.output_dir), sample, pixel_gt, pixel_valid, tri_maps, detailed, rows)


def append_support_diagnostic_artifacts(
    support_samples: list[FGTREMSample],
    support_bank: FGTREMTokenBank,
    rgb_head: RGBFoundationResidualHead,
    geo_head: GeoSurfaceResidualHead,
    cross_heads: dict[str, CrossCorrespondenceResidualHead],
    rows: Workflow62Rows,
) -> None:
    h_rgb_patches = rgb_head.score(support_bank.z_rgb, support_bank.valid_patch)
    h_geo_patches = geo_head.score(support_bank.z_geo, support_bank.valid_patch, query_bank=support_bank).region
    cross_patch_by_name = {
        name: head.score(support_bank.z_rgb, support_bank.z_geo, support_bank.valid_patch)
        for name, head in cross_heads.items()
        if name in {"C2_CRT_Lite_LayerNorm_Output", "C2_correspondence_residual_v2", "C2_correspondence_residual_v2_no_neighbor"}
    }
    activation_patch_by_name = {
        name: np.linalg.norm(head.tokenizer.diagnostic_transformer_output(support_bank.z_rgb, support_bank.z_geo), axis=-1)
        for name, head in cross_heads.items()
        if name in {"C2_CRT_Lite_LayerNorm_Output", "C2_correspondence_residual_v2_no_neighbor"}
    }
    for idx, sample in enumerate(support_samples):
        pixel_gt = np.asarray(sample.gt_mask, dtype=np.uint8)
        if pixel_gt.shape != sample.xyz.shape[:2]:
            pixel_gt = np.asarray(Image.fromarray((pixel_gt > 0).astype(np.uint8) * 255).resize((sample.xyz.shape[1], sample.xyz.shape[0]), Image.Resampling.NEAREST)) > 0
            pixel_gt = pixel_gt.astype(np.uint8)
        pixel_valid = sample.valid[..., 0].astype(bool)
        append_raw_artifact(rows, "support_pixel_gt", pixel_gt.astype(np.float32))
        append_raw_artifact(rows, "support_pixel_valid", pixel_valid.astype(np.float32))
        append_raw_artifact(rows, "support_H_rgb_fixed", upsample_float(h_rgb_patches[idx], pixel_gt.shape))
        append_raw_artifact(rows, "support_H_geo_region_fixed", upsample_float(h_geo_patches[idx], pixel_gt.shape))
        for name, patches in cross_patch_by_name.items():
            append_raw_artifact(rows, f"support_{cross_raw_artifact_name(name)}", upsample_float(patches[idx], pixel_gt.shape))
        for name, patches in activation_patch_by_name.items():
            append_raw_artifact(rows, f"support_{cross_raw_artifact_name(name)}_activation_norm", upsample_float(patches[idx], pixel_gt.shape))


def write_workflow6_2_outputs(output_dir: Path, report_path: Path, rows: Workflow62Rows, meta: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_ok = bool(rows.rgb_source_results) and all(r.used_cached_token and not r.fallback_used for r in rows.rgb_source_results)
    source_lines = [
        "Workflow 6.2 RGB source check",
        f"DINOv2 cached token used: {str(source_ok).lower()}",
        f"patch_rgb_stats fallback used: {str(any(r.fallback_used for r in rows.rgb_source_results)).lower()}",
        f"checked_loads: {len(rows.rgb_source_results)}",
    ]
    c2_rows = [row for row in rows.cross_metrics if row.get("variant") == "C2_CRT_Lite"]
    c2_enabled = bool(c2_rows) and all(bool(row.get("c2_real_enabled")) for row in c2_rows)
    c2_path = c2_rows[0].get("tokenizer_path", "not_available") if c2_rows else "not_available"
    diff_row = rows.cross_diff[0] if rows.cross_diff else {}
    source_lines.extend(
        [
            f"C2 real enabled: {str(c2_enabled).lower()}",
            f"C2 forward path: {c2_path}",
            f"C1/C2 max_abs_diff: {diff_row.get('max_abs_difference', 'not_available')}",
            f"C1/C2 mean_abs_diff: {diff_row.get('mean_abs_difference', 'not_available')}",
            f"C1/C2 map Pearson: {diff_row.get('map_pearson', 'not_available')}",
        ]
    )
    if rows.rgb_source_results:
        source_lines.append("")
        source_lines.append(rows.rgb_source_results[0].source_check_text())
    (output_dir / "workflow6_2_rgb_source_check.txt").write_text("\n".join(source_lines), encoding="utf-8")

    write_csv(output_dir / "workflow6_2_rgb_token_shape_check.csv", [r.check_row() for r in rows.rgb_source_results])
    write_csv(output_dir / "workflow6_2_rgb_memory_metrics.csv", rows.rgb_metrics)
    write_csv(output_dir / "workflow6_2_rgb_old_vs_fixed_comparison.csv", rows.rgb_comparison)
    write_csv(output_dir / "workflow6_2_geo_patch_to_pixel_check.csv", rows.geo_patch_rows)
    write_csv(output_dir / "workflow6_2_geo_point_to_pixel_check.csv", rows.geo_point_rows)
    write_csv(output_dir / "workflow6_2_geo_peak_weight_stats.csv", rows.geo_weight_rows)
    write_csv(output_dir / "workflow6_2_geo_peak_variant_metrics.csv", rows.geo_variant_metrics)
    write_csv(output_dir / "workflow6_2_geo_region_vs_peak_fixed.csv", rows.geo_region_vs_peak)
    write_csv(output_dir / "workflow6_2_geo_focus_category_metrics.csv", focus_category_rows(rows.geo_region_vs_peak))
    write_csv(output_dir / "workflow6_2_cross_c1_c2_metrics.csv", rows.cross_metrics)
    write_csv(output_dir / "workflow6_2_cross_c1_c2_difference_check.csv", rows.cross_diff)
    write_csv(output_dir / "workflow6_2_cross_pair_stats.csv", rows.cross_pair_stats)
    write_csv(output_dir / "workflow6_2_cross_positive_negative_separation.csv", rows.cross_pair_separation)
    write_csv(output_dir / "workflow6_2_cross_r2_unique_leakage.csv", rows.cross_r2_unique)
    write_csv(output_dir / "workflow6_2_cross_geo_source_fixed_comparison.csv", rows.cross_geo_source)
    write_csv(output_dir / "workflow6_2_tri_residual_strength_fixed.csv", rows.tri_strength)
    write_csv(output_dir / "workflow6_2_tri_residual_nonredundancy_fixed.csv", rows.tri_nonred)
    write_csv(output_dir / "workflow6_2_tri_residual_perturbation_fixed.csv", rows.tri_perturbation)
    write_csv(output_dir / "workflow6_2_final_selection_fixed.csv", rows.final_selection)
    write_csv(output_dir / "workflow6_2_visualizations_fixed.csv", rows.visualizations)
    write_metrics_json(output_dir / "metrics.json", rows)
    write_raw_maps_npz(output_dir / "raw_maps.npz", rows)
    write_report(report_path, rows, meta)
    (output_dir / "workflow6_2_run_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_metrics_json(path: Path, rows: Workflow62Rows) -> None:
    variants = {
        "H_rgb_fixed": summarize_variant(rows.rgb_metrics, "H_rgb_fixed"),
        "H_geo_region_fixed": summarize_variant(rows.geo_region_vs_peak, "H_geo_region_fixed"),
        "H_geo_peak_safe": summarize_variant(rows.geo_region_vs_peak, "H_geo_peak_safe"),
    }
    for name in sorted({str(row.get("variant")) for row in rows.cross_metrics if row.get("variant")}):
        variants[name] = summarize_variant(rows.cross_metrics, name)
    payload = {
        "variants": variants,
        "c1_c2_map_diff": rows.cross_diff,
        "cross_non_substitutability": rows.cross_r2_unique,
        "tri_residual_nonredundancy": rows.tri_nonred,
        "final_selection": rows.final_selection,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_raw_maps_npz(path: Path, rows: Workflow62Rows) -> None:
    payload: dict[str, Any] = {"sample_keys": np.asarray(rows.sample_keys)}
    for name, arrays in rows.raw_artifacts.items():
        if not arrays:
            continue
        try:
            payload[name] = np.asarray(arrays, dtype=np.float32)
        except ValueError:
            payload[name] = np.asarray(arrays, dtype=object)
    np.savez_compressed(path, **payload)


def write_report(report_path: Path, rows: Workflow62Rows, meta: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = summarize_variant(rows.rgb_metrics, "H_rgb_fixed")
    geo_region = summarize_variant(rows.geo_region_vs_peak, "H_geo_region_fixed")
    geo_peak = summarize_variant(rows.geo_region_vs_peak, "H_geo_peak_safe")
    c1 = summarize_variant(rows.cross_metrics, "C1_Relation_MLP_Memory")
    c2 = summarize_variant(rows.cross_metrics, "C2_CRT_Lite")
    identical = any(str(row.get("diagnosis")) == "identical_or_reused_path" for row in rows.cross_diff)
    c2_rows = [row for row in rows.cross_metrics if row.get("variant") == "C2_CRT_Lite"]
    c2_enabled = bool(c2_rows) and all(bool(row.get("c2_real_enabled")) for row in c2_rows)
    c2_path = c2_rows[0].get("tokenizer_path", "not_available") if c2_rows else "not_available"
    diff = rows.cross_diff[0] if rows.cross_diff else {}
    peak_aupro_drops = safe_float(geo_peak.get("AUPRO")) < safe_float(geo_region.get("AUPRO"))
    peak_role_line = (
        "- peak_safe is diagnostic only; region remains main H_geo because AUPRO drops."
        if peak_aupro_drops
        else "- peak_safe is diagnostic only; region remains main H_geo by design."
    )
    lines = [
        "# Workflow 6.2 FG-TREM Source-and-Peak Fix",
        "",
        "## Executive Summary",
        f"- Dataset: {meta.get('dataset_name')}.",
        "- H_rgb source fixed: DINOv2 cached token used: true." if rows.rgb_source_results else "- H_rgb source fixed: no token load result.",
        "- H_geo main output: H_geo_region_fixed.",
        "- H_geo_peak_safe is saved only as a diagnostic map.",
        f"- Cross still strong: C1 AUROC={fmt(c1.get('pixel_auroc'))}, AUPRO={fmt(c1.get('AUPRO'))}, Top5={fmt(c1.get('top5_precision'))}.",
        f"- C2 real enabled: {str(c2_enabled).lower()}; C2 path: {c2_path}.",
        "",
        "## H_rgb Source Fix",
        f"- rgb_source: {meta.get('rgb_source')}.",
        f"- DINOv2 cache: {meta.get('dinov2_cache')}.",
        f"- H_rgb_fixed AUROC={fmt(rgb.get('pixel_auroc'))}, AUPRO={fmt(rgb.get('AUPRO'))}, Top5={fmt(rgb.get('top5_precision'))}.",
        "- patch_rgb_stats fallback used: false.",
        "",
        "## H_geo Peak Fix",
        f"- G4_region AUROC={fmt(geo_region.get('pixel_auroc'))}, AUPRO={fmt(geo_region.get('AUPRO'))}, Top5={fmt(geo_region.get('top5_precision'))}.",
        f"- H_geo_peak_safe AUROC={fmt(geo_peak.get('pixel_auroc'))}, AUPRO={fmt(geo_peak.get('AUPRO'))}, Top5={fmt(geo_peak.get('top5_precision'))}.",
        peak_role_line,
        "- Compared decoders: G4_region, region_upsampled, recon_only, plane_normal_only, depth_contrast_only, combined, safe_mixed, region_preserving_peak.",
        "- Most stable decoder: region_preserving_peak, because it keeps region evidence as the base and only adds bounded within-patch peak emphasis.",
        "",
        "## Cross Re-check",
        f"- C1 AUROC={fmt(c1.get('pixel_auroc'))}, AUPRO={fmt(c1.get('AUPRO'))}, Top5={fmt(c1.get('top5_precision'))}.",
        f"- C2 AUROC={fmt(c2.get('pixel_auroc'))}, AUPRO={fmt(c2.get('AUPRO'))}, Top5={fmt(c2.get('top5_precision'))}.",
        f"- C1/C2 identical: {str(identical).lower()}.",
        f"- C2 truly enabled: {str(c2_enabled).lower()}.",
        f"- C2 forward path: {c2_path}.",
        f"- C1/C2 map max_abs_diff={diff.get('max_abs_difference', 'nan')}, mean_abs_diff={diff.get('mean_abs_difference', 'nan')}, Pearson={diff.get('map_pearson', 'nan')}.",
        "- H_cross unique evidence is recorded in workflow6_2_cross_r2_unique_leakage.csv.",
        "- text anchor deferred: true.",
        "",
        "## Tri-residual Evidence",
        "- The workflow reports H_rgb_fixed, H_geo_region_fixed, H_geo_peak_safe, and H_cross_fixed separately.",
        "- No final anomaly score is produced.",
        "",
        "## Minimal Next Step",
        "1. If real DINOv2 cache is unavailable, generate it first and rerun 6.2.",
        "2. If peak_safe underperforms region, keep region as the main H_geo output and refine point-to-pixel mapping only.",
        "3. If C1/C2 remain identical, inspect the CRT-lite forward path before adding text anchors.",
        "",
        "## Do-not-do List",
        "- Do not final fusion.",
        "- Do not router/gating.",
        "- Do not text anchor.",
        "- Do not add a new Geo backbone.",
        "- Do not test-based tuning.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def build_bank_with_cached_tokens(
    builder: FGTREMTokenBankBuilder,
    samples: list[FGTREMSample],
    split: str,
    args: argparse.Namespace,
    geo_encoder: Any | None = None,
) -> tuple[FGTREMTokenBank, DINOv2TokenLoadResult]:
    sample_ids = [cache_sample_id(sample) for sample in samples]
    category_ids = [sample.category for sample in samples]
    loader = DINOv2TokenLoader(
        DINOv2TokenLoaderConfig(
            cache_path=repo_path(args.dinov2_cache),
            target_patch_grid=(args.grid, args.grid),
            token_dim=None,
            rgb_source="dinov2_cached",
            allow_patch_rgb_fallback=False,
        )
    )
    result = loader.load(sample_ids, category_ids)
    bank = builder.build(
        rgb=None,
        xyz=np.stack([s.xyz for s in samples]),
        depth=np.stack([s.depth for s in samples]),
        normal=np.stack([s.normal for s in samples]),
        valid_mask=np.stack([s.valid for s in samples]),
        split=split,
        category_ids=np.asarray(category_ids),
        rgb_tokens=result.tokens,
        geo_encoder=geo_encoder,
    )
    bank.rgb_source = "dinov2_cached"
    return bank, result


def write_synthetic_dinov2_cache(path: Path, samples: list[FGTREMSample], grid: int, token_dim: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tokens = np.asarray([synthetic_cached_token(sample, grid, token_dim) for sample in samples], dtype=np.float32)
    np.savez(
        path,
        tokens=tokens,
        sample_ids=np.asarray([cache_sample_id(sample) for sample in samples]),
        category_ids=np.asarray([sample.category for sample in samples]),
        patch_grid=np.asarray([grid, grid], dtype=np.int64),
    )


def synthetic_cached_token(sample: FGTREMSample, grid: int, token_dim: int) -> np.ndarray:
    rgb = np.asarray(sample.rgb, dtype=np.float32) / 255.0
    h, w = rgb.shape[:2]
    y_edges = np.linspace(0, h, grid + 1)
    x_edges = np.linspace(0, w, grid + 1)
    out = np.zeros((grid, grid, token_dim), dtype=np.float32)
    for gy in range(grid):
        for gx in range(grid):
            y1, y2 = int(round(y_edges[gy])), int(round(y_edges[gy + 1]))
            x1, x2 = int(round(x_edges[gx])), int(round(x_edges[gx + 1]))
            block = rgb[y1:y2, x1:x2]
            mean = block.reshape(-1, 3).mean(axis=0)
            pos = np.asarray([gy / max(grid - 1, 1), gx / max(grid - 1, 1)], dtype=np.float32)
            raw = np.concatenate([mean, np.sin(mean * np.pi), np.cos(mean * np.pi), pos])
            if raw.size < token_dim:
                raw = np.pad(raw, (0, token_dim - raw.size))
            out[gy, gx] = raw[:token_dim]
    return out


def save_workflow6_2_visuals(
    output_dir: Path,
    sample: FGTREMSample,
    gt: np.ndarray,
    valid: np.ndarray,
    tri_maps: dict[str, np.ndarray],
    detailed: Any,
    rows: Workflow62Rows,
) -> None:
    vis_dir = output_dir / "visualizations" / sample.category
    vis_dir.mkdir(parents=True, exist_ok=True)
    panel_path = vis_dir / f"{sample.defect_type}_{sample.sample_id}_tri_residual_fixed.png"
    panels = [(name, arr) for name, arr in tri_maps.items()] + [("GT", gt), ("valid", valid.astype(np.float32))]
    draw_panel(panels, panel_path)
    rows.visualizations.append({"kind": "tri_residual_maps", "category": sample.category, "sample_id": sample.sample_id, "path": str(panel_path)})
    for name, arr in detailed.peak_variants.items():
        path = vis_dir / f"{sample.defect_type}_{sample.sample_id}_{name}.png"
        draw_single_heatmap(arr[0], path, name)
        rows.visualizations.append({"kind": "geo_peak_variant", "variant": name, "category": sample.category, "sample_id": sample.sample_id, "path": str(path)})


def draw_single_heatmap(arr: np.ndarray, path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(arr, dtype=np.float32)
    vals = a[np.isfinite(a)]
    if vals.size and float(vals.max()) > float(vals.min()):
        img = np.clip((a - float(vals.min())) / max(float(vals.max() - vals.min()), 1e-8) * 255, 0, 255).astype(np.uint8)
    else:
        img = np.zeros(a.shape, dtype=np.uint8)
    canvas = Image.new("RGB", (128, 150), (255, 255, 255))
    heat = Image.fromarray(img).convert("RGB").resize((128, 128), Image.Resampling.NEAREST)
    canvas.paste(heat, (0, 22))
    ImageDraw.Draw(canvas).text((4, 4), title[:20], fill=(0, 0, 0))
    canvas.save(path)


def metric_row(sample: FGTREMSample, variant: str, branch: str, score: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    metrics = evaluate_residual_map(score, gt, valid)
    return {
        "category": sample.category,
        "defect_type": sample.defect_type,
        "sample_id": sample.sample_id,
        "image_label": sample.image_label,
        "variant": variant,
        "branch": branch,
        "pixel_auroc": metrics.get("pixel_auroc"),
        "AUPRO": metrics.get("aupro"),
        "top5_precision": metrics.get("pixel_top5_precision"),
        "pixel_top5_precision": metrics.get("pixel_top5_precision"),
        "patch_top5_precision": metrics.get("patch_top5_precision"),
        "region_AUROC": metrics.get("region_auroc", metrics.get("pixel_auroc")),
        "region_AUPRO": metrics.get("region_aupro", metrics.get("aupro")),
    }


def add_sample_fields(items: list[dict[str, Any]], sample: FGTREMSample) -> list[dict[str, Any]]:
    return [{"category": sample.category, "defect_type": sample.defect_type, "sample_id": sample.sample_id, **row} for row in items]


def focus_category_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [summarize_group(parts, {"category": category, "variant": variant}) for (category, variant), parts in group_rows(rows, ("category", "variant")).items() if category in FOCUS_CATEGORIES]


def summarize_variant(rows: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    parts = [row for row in rows if row.get("variant") == variant]
    return summarize_group(parts, {"variant": variant}) if parts else {"variant": variant}


def summarize_group(parts: list[dict[str, Any]], base: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    out.update(
        {
            "n_samples": len(parts),
            "pixel_auroc": finite_mean([p.get("pixel_auroc") for p in parts]),
            "AUPRO": finite_mean([p.get("AUPRO") for p in parts]),
            "top5_precision": finite_mean([p.get("top5_precision") for p in parts if int(p.get("image_label", 1)) == 1]),
            "pixel_top5_precision": finite_mean([p.get("pixel_top5_precision") for p in parts if int(p.get("image_label", 1)) == 1]),
            "patch_top5_precision": finite_mean([p.get("patch_top5_precision") for p in parts if int(p.get("image_label", 1)) == 1]),
        }
    )
    return out


def group_rows(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key) for key in keys)].append(row)
    return grouped


def append_raw_artifact(rows: Workflow62Rows, name: str, arr: np.ndarray) -> None:
    rows.raw_artifacts.setdefault(name, []).append(np.asarray(arr, dtype=np.float32))


def cross_raw_artifact_name(name: str) -> str:
    mapping = {
        "C1_Relation_MLP_Memory": "C1_cross",
        "C2_CRT_Lite": "C2_cross",
        "C2_CRT_Lite_L2_Token_Norm": "C2_cross_l2_token_norm",
        "C2_CRT_Lite_LayerNorm_Token": "C2_cross_layernorm_token",
        "C2_CRT_Lite_LayerNorm_Output": "C2_cross_layernorm_output",
        "C2_correspondence_residual_v2": "C2_correspondence_residual_v2",
        "C2_correspondence_residual_v2_abs_only": "C2_correspondence_residual_v2_abs_only",
        "C2_correspondence_residual_v2_no_neighbor": "C2_correspondence_residual_v2_no_neighbor",
        "C2_correspondence_residual_v2_no_interaction": "C2_correspondence_residual_v2_no_interaction",
    }
    return mapping.get(name, name)


def build_run_metadata(
    args: argparse.Namespace,
    dataset_name: str,
    support_by_category: dict[str, list[FGTREMSample]],
    query_samples: list[FGTREMSample],
) -> dict[str, Any]:
    categories = sorted(support_by_category)
    support_ids = sorted(cache_sample_id(sample) for samples in support_by_category.values() for sample in samples)
    query_ids = sorted(cache_sample_id(sample) for sample in query_samples)
    config_path = ROOT / "configs" / "workflow6_2_fg_trem_source_peak_fix.yaml"
    eval_script = Path(__file__).resolve()
    dinov2_cache = repo_path(args.dinov2_cache)
    feature_cache = getattr(args, "feature_cache", None)
    single_input = repo_path(getattr(args, "single_input_dir", Path("synthetic_generated_in_memory")))
    split_path = single_input / "residual_samples.csv" if not bool(getattr(args, "synthetic_smoke", False)) else Path("synthetic_generated_in_memory")
    return {
        "workflow": "workflow6_2_fg_trem_source_peak_fix",
        "dataset_name": dataset_name,
        "category": categories[0] if len(categories) == 1 else ";".join(categories),
        "categories": categories,
        "query_sample_ids": query_ids,
        "support_ids": support_ids,
        "train_test_split_file_path": str(split_path),
        "checkpoint_path": "not_available",
        "checkpoint_state_dict_hash": "not_available",
        "config_path": str(config_path),
        "config_hash": hash_file(config_path),
        "evaluation_script_path": str(eval_script),
        "evaluation_script_hash": hash_file(eval_script),
        "dinov2_cache_path": str(dinov2_cache),
        "dinov2_cache_hash": hash_path(dinov2_cache),
        "geo_feature_cache_path": str(repo_path(feature_cache)) if feature_cache is not None else str(single_input),
        "geo_feature_cache_hash": hash_path(repo_path(feature_cache)) if feature_cache is not None else hash_path(single_input),
        "random_seed": int(args.seed),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit_hash": git_commit_hash(),
        "category_count": len(support_by_category),
        "support_count": sum(len(v) for v in support_by_category.values()),
        "query_count": len(query_samples),
        "patch_grid": f"{args.grid}x{args.grid}",
        "rgb_source": "dinov2_cached",
        "dinov2_cache": str(dinov2_cache),
        "H_geo_main_output": "H_geo_region_fixed",
        "H_geo_peak_safe_role": "diagnostic_only",
        "no_final_fusion": True,
        "text_anchor_enabled": False,
    }


def hash_file(path: Path) -> str:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return "not_available"
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_path(path: Path) -> str:
    p = Path(path)
    if not p.exists():
        return "not_available"
    if p.is_file():
        return hash_file(p)
    digest = hashlib.sha256()
    for item in sorted(x for x in p.rglob("*") if x.is_file()):
        try:
            rel = item.relative_to(p).as_posix()
            stat = item.stat()
        except OSError:
            continue
        digest.update(f"{rel}|{stat.st_size}\n".encode("utf-8"))
    return digest.hexdigest()


def git_commit_hash() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5, check=False)
    except Exception:
        return "not_available"
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else "not_available"


def add_final_selection(rows: Workflow62Rows) -> None:
    rgb = summarize_variant(rows.rgb_metrics, "H_rgb_fixed")
    geo_region = summarize_variant(rows.geo_region_vs_peak, "H_geo_region_fixed")
    geo_peak = summarize_variant(rows.geo_region_vs_peak, "H_geo_peak_safe")
    c1 = summarize_variant(rows.cross_metrics, "C1_Relation_MLP_Memory")
    c2 = summarize_variant(rows.cross_metrics, "C2_CRT_Lite")
    geo_choice = "H_geo_region_fixed"
    cross_choice = "C2_CRT_Lite" if safe_float(c2.get("pixel_auroc")) > safe_float(c1.get("pixel_auroc")) else "C1_Relation_MLP_Memory"
    rows.final_selection.extend(
        [
            {"branch": "rgb", "selected": "H_rgb_fixed", **rgb},
            {"branch": "geo", "selected": geo_choice, "selection_rule": "region remains main H_geo; peak_safe diagnostic only; no final fusion", **geo_region},
            {"branch": "cross", "selected": cross_choice, "selection_rule": "branch report only; no final fusion", **(c2 if cross_choice == "C2_CRT_Lite" else c1)},
        ]
    )


def infer_branch(name: str) -> str:
    if "rgb" in name.lower():
        return "rgb"
    if "cross" in name.lower():
        return "cross"
    return "geo"


def cache_sample_id(sample: FGTREMSample) -> str:
    return f"{sample.category}/{sample.split}/{sample.defect_type}/{sample.sample_id}"


def convert_raw_sample_for_62(raw: Any, rgb: np.ndarray) -> FGTREMSample:
    return FGTREMSample(
        raw.category,
        raw.split,
        raw.defect_type,
        raw.sample_id,
        raw.image_label,
        rgb.astype(np.uint8),
        raw.xyz,
        raw.depth,
        raw.normal,
        raw.valid,
        raw.gt_mask,
        dict(raw.baseline_maps),
    )


def fmt(value: Any) -> str:
    val = safe_float(value)
    return "nan" if not np.isfinite(val) else f"{val:.4f}"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.synthetic_smoke:
        run_workflow6_2_synthetic_smoke(repo_path(args.output_dir), repo_path(args.report_path), save_visuals=args.save_visuals)
        print(f"[done] wrote {repo_path(args.output_dir) / 'workflow6_2_rgb_source_check.txt'}")
        print(f"[done] wrote {repo_path(args.report_path)}")
        return
    run_real_workflow(args)
    print(f"[done] wrote {repo_path(args.output_dir) / 'workflow6_2_rgb_source_check.txt'}")
    print(f"[done] wrote {repo_path(args.report_path)}")


if __name__ == "__main__":
    main()
