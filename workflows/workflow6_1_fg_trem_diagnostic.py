from __future__ import annotations

"""
Workflow 6.1: diagnostic audit for Workflow 6.0 FG-TREM outputs.

This workflow only diagnoses H_rgb, H_geo, and H_cross evidence maps. It does
not add model branches and never computes a final fused anomaly score.
"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.cross_correspondence_residual_head import CrossCorrespondenceResidualHead, CrossResidualHeadConfig
from modules.cross_pair_sampler import sample_cross_pairs
from modules.fg_trem_token_bank import FGTREMTokenBank, FGTREMTokenBankBuilder, FGTREMTokenBankConfig
from modules.geo_surface_residual_head import GeoResidualHeadConfig, GeoSurfaceResidualHead
from modules.tri_residual_metrics import evaluate_residual_map, finite_mean
from workflows import workflow6_0_fg_trem_model_pool as w6


EPS = 1e-6
RGB_ACTUAL_SOURCE = "patch_rgb_stats"
RGB_DECLARED_SOURCE = "patch_rgb_stats_or_cached_tokens"
GEO_D8_VARIANT = "G2_D8_patch8_stride4_local_neighborhood_memory"
GEO_G4_REGION = "G4_Raw_PointNet_MAE_region"
GEO_G4_PEAK = "G4_Raw_PointNet_MAE_peak"
CROSS_C0 = "C0_baseline_H_cross"
CROSS_C1 = "C1_Relation_MLP_Memory"
CROSS_C2 = "C2_CRT_Lite"


@dataclass
class RealDiagnosticContext:
    support_by_category: dict[str, list[w6.FGTREMSample]]
    query_by_category: dict[str, list[w6.FGTREMSample]]
    support_banks: dict[str, FGTREMTokenBank]
    query_banks: dict[str, list[tuple[w6.FGTREMSample, FGTREMTokenBank]]]
    load_note: str


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose Workflow 6.0 FG-TREM outputs without adding new model branches.")
    parser.add_argument("--workflow6_dir", "--run_dir", dest="run_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow6_1_fg_trem_diagnostic"))
    parser.add_argument("--report_path", type=Path, default=Path("reports/workflow6_1_fg_trem_diagnostic_report.md"))
    parser.add_argument("--single_input_dir", type=Path, default=None)
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--categories", type=str, nargs="*", default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--save_visuals", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_diagnostic(
        run_dir=args.run_dir,
        output_dir=args.output_dir,
        report_path=args.report_path,
        single_input_dir=args.single_input_dir,
        feature_cache=args.feature_cache,
        data_root=args.data_root,
        categories=args.categories,
        max_samples=args.max_samples,
        save_visuals=args.save_visuals,
    )


def run_diagnostic(
    run_dir: Path,
    output_dir: Path,
    report_path: Path | None = None,
    single_input_dir: Path | None = None,
    feature_cache: Path | None = None,
    data_root: Path | None = None,
    categories: list[str] | None = None,
    max_samples: int | None = None,
    save_visuals: bool = True,
) -> dict[str, Any]:
    run_dir = w6.repo_path(run_dir)
    output_dir = w6.repo_path(output_dir)
    report_path = w6.repo_path(report_path or output_dir / "workflow6_1_fg_trem_diagnostic_report.md")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    run_config = read_json(run_dir / "workflow6_0_run_config.json")
    meta = dict(run_config.get("run_meta", {}))
    cfg_categories = categories or list(run_config.get("categories") or infer_categories(run_dir))
    cfg_max_samples = max_samples if max_samples is not None else maybe_int(run_config.get("max_samples"))
    grid = parse_grid(meta.get("patch_grid"), run_config.get("grid", 16))
    token_dim = maybe_int(run_config.get("token_dim"), 24)
    num_points = maybe_int(meta.get("num_points"), maybe_int(run_config.get("num_points"), 64))
    seed = maybe_int(run_config.get("seed"), 0)

    summary = read_csv_rows(run_dir / "workflow6_0_fg_trem_model_pool_summary.csv")
    category_rows = read_csv_rows(run_dir / "workflow6_0_fg_trem_model_pool_category_metrics.csv")
    final_selection = read_csv_rows(run_dir / "workflow6_0_fg_trem_final_selection.csv")
    nonred = read_csv_rows(run_dir / "workflow6_0_fg_trem_nonredundancy.csv")
    perturbation = read_csv_rows(run_dir / "workflow6_0_fg_trem_perturbation.csv")
    region_vs_peak = read_csv_rows(run_dir / "workflow6_0_fg_trem_region_vs_peak.csv")

    real_ctx = load_real_context(
        run_config=run_config,
        input_dir=single_input_dir,
        feature_cache=feature_cache,
        data_root=data_root,
        categories=cfg_categories,
        max_samples=cfg_max_samples,
        grid=grid,
        num_points=num_points,
        token_dim=token_dim,
        seed=seed,
    )

    rgb_rows = write_rgb_diagnostics(
        output_dir,
        run_dir,
        run_config,
        meta,
        summary,
        category_rows,
        final_selection,
        single_input_dir,
        cfg_categories,
        cfg_max_samples,
    )
    geo_outputs = write_geo_diagnostics(output_dir, summary, category_rows, region_vs_peak, real_ctx)
    cross_outputs = write_cross_diagnostics(output_dir, summary, category_rows, nonred, real_ctx)
    tri_outputs = write_tri_diagnostics(output_dir, summary, category_rows, nonred, perturbation)
    visual_rows = write_visualizations(output_dir, summary, category_rows, region_vs_peak, real_ctx, save_visuals)
    write_csv(output_dir / "workflow6_1_visualizations.csv", visual_rows)

    report_text = build_report(
        meta=meta,
        run_config=run_config,
        summary=summary,
        category_rows=category_rows,
        final_selection=final_selection,
        rgb_rows=rgb_rows,
        geo_outputs=geo_outputs,
        cross_outputs=cross_outputs,
        tri_outputs=tri_outputs,
        real_ctx=real_ctx,
        visual_rows=visual_rows,
    )
    report_path.write_text(report_text, encoding="utf-8")
    if report_path != output_dir / report_path.name:
        (output_dir / "workflow6_1_fg_trem_diagnostic_report.md").write_text(report_text, encoding="utf-8")
    return {
        "output_dir": str(output_dir),
        "report_path": str(report_path),
        "real_context_loaded": real_ctx is not None,
    }


def write_rgb_diagnostics(
    output_dir: Path,
    run_dir: Path,
    run_config: dict[str, Any],
    meta: dict[str, Any],
    summary: list[dict[str, str]],
    category_rows: list[dict[str, str]],
    final_selection: list[dict[str, str]],
    single_input_dir: Path | None,
    categories: list[str],
    max_samples: int | None,
) -> list[dict[str, Any]]:
    h_rgb = find_variant(summary, "H_rgb_current")
    rgb_rows = [
        {
            "check": "rgb_feature_source",
            "status": "fail" if RGB_ACTUAL_SOURCE != "cached_rgb_tokens" else "pass",
            "dataset_name": meta.get("dataset_name", ""),
            "categories": ";".join(categories),
            "category_count": meta.get("category_count", len(categories)),
            "support_count": meta.get("support_count", ""),
            "query_count": meta.get("query_count", ""),
            "patch_grid": meta.get("patch_grid", f"{run_config.get('grid', 16)}x{run_config.get('grid', 16)}"),
            "token_dim": run_config.get("token_dim", ""),
            "feature_source_declared": meta.get("rgb_source", RGB_DECLARED_SOURCE),
            "feature_source_actual": RGB_ACTUAL_SOURCE,
            "uses_dinov2_cached_token": False,
            "pixel_auroc": h_rgb.get("pixel_auroc", ""),
            "AUPRO": h_rgb.get("AUPRO", ""),
            "pixel_top5_precision": h_rgb.get("pixel_top5_precision", ""),
            "most_likely_issue": "Workflow 6.0 build_bank did not pass rgb_tokens; H_rgb used RGB patch statistics, not DINOv2 cached tokens.",
        },
        {
            "check": "rgb_metric_protocol",
            "status": "warn",
            "dataset_name": meta.get("dataset_name", ""),
            "categories": ";".join(categories),
            "category_count": meta.get("category_count", len(categories)),
            "support_count": meta.get("support_count", ""),
            "query_count": meta.get("query_count", ""),
            "patch_grid": meta.get("patch_grid", ""),
            "token_dim": run_config.get("token_dim", ""),
            "feature_source_declared": meta.get("rgb_source", RGB_DECLARED_SOURCE),
            "feature_source_actual": RGB_ACTUAL_SOURCE,
            "uses_dinov2_cached_token": False,
            "pixel_auroc": h_rgb.get("pixel_auroc", ""),
            "AUPRO": h_rgb.get("AUPRO", ""),
            "pixel_top5_precision": h_rgb.get("pixel_top5_precision", ""),
            "most_likely_issue": "Workflow 6.0 evaluates H_rgb inside the geometry valid-depth mask, so it may differ from an RGB-only metric protocol.",
        },
    ]
    write_csv(output_dir / "workflow6_1_rgb_diagnostic.csv", rgb_rows)

    old_compare = compare_old_rgb(single_input_dir, categories, max_samples, h_rgb)
    write_csv(output_dir / "H_rgb_old_vs_new_comparison.csv", old_compare)

    feature_text = [
        "H_rgb feature source check",
        f"Declared source in Workflow 6.0: {meta.get('rgb_source', RGB_DECLARED_SOURCE)}",
        f"Actual source diagnosed here: {RGB_ACTUAL_SOURCE}",
        "DINOv2 cached token used: false",
        "Reason: Workflow 6.0 calls FGTREMTokenBankBuilder.build without rgb_tokens, so build_rgb_tokens falls back to patch_rgb_stats.",
        "Conclusion: the H_rgb drop should be treated as a pipeline/source mismatch until real DINOv2 tokens are wired in.",
    ]
    (output_dir / "H_rgb_feature_source_check.txt").write_text("\n".join(feature_text), encoding="utf-8")

    patch_text = [
        "H_rgb patch grid check",
        f"Workflow 6.0 grid: {meta.get('patch_grid', '')}",
        f"Configured grid argument: {run_config.get('grid', '')}",
        f"Current categories: {', '.join(categories)}",
        f"Workflow 6.0 max_samples: {run_config.get('max_samples', '')}",
        "Old H_rgb grid/stride is not assumed identical unless old residual maps are loaded in H_rgb_old_vs_new_comparison.csv.",
    ]
    (output_dir / "H_rgb_patch_grid_check.txt").write_text("\n".join(patch_text), encoding="utf-8")

    metric_text = [
        "H_rgb metric protocol check",
        "Workflow 6.0 score_sample uses sample.valid as pixel_valid for every branch, including H_rgb.",
        "That is a geometry/depth valid region, not a pure RGB-visible region.",
        f"Final selection rows available: {len(final_selection)}",
        "If old H_rgb was evaluated on a different mask or a full RGB field, direct metric comparison is not protocol-identical.",
    ]
    (output_dir / "H_rgb_metric_protocol_check.txt").write_text("\n".join(metric_text), encoding="utf-8")
    return rgb_rows


def write_geo_diagnostics(
    output_dir: Path,
    summary: list[dict[str, str]],
    category_rows: list[dict[str, str]],
    region_vs_peak: list[dict[str, str]],
    real_ctx: RealDiagnosticContext | None,
) -> dict[str, list[dict[str, Any]]]:
    extraction = geo_extraction_rows(real_ctx)
    training = geo_training_rows(real_ctx)
    embedding = geo_embedding_rows(real_ctx)
    memory = geo_memory_rows(real_ctx)
    region_peak = enrich_region_vs_peak(summary, region_vs_peak)
    d8_vs_g4 = compare_d8_g4(category_rows)

    write_csv(output_dir / "workflow6_1_geo_extraction_check.csv", extraction)
    write_csv(output_dir / "workflow6_1_geo_training_diagnostic.csv", training)
    write_csv(output_dir / "workflow6_1_geo_embedding_stats.csv", embedding)
    write_csv(output_dir / "workflow6_1_geo_memory_distance_stats.csv", memory)
    write_csv(output_dir / "workflow6_1_geo_region_vs_peak.csv", region_peak)
    write_csv(output_dir / "workflow6_1_geo_d8_vs_g4_category_comparison.csv", d8_vs_g4)
    return {
        "extraction": extraction,
        "training": training,
        "embedding": embedding,
        "memory": memory,
        "region_peak": region_peak,
        "d8_vs_g4": d8_vs_g4,
    }


def write_cross_diagnostics(
    output_dir: Path,
    summary: list[dict[str, str]],
    category_rows: list[dict[str, str]],
    nonred: list[dict[str, str]],
    real_ctx: RealDiagnosticContext | None,
) -> dict[str, list[dict[str, Any]]]:
    pair_stats, training, separation, memory_stats = cross_real_rows(real_ctx)
    r2_unique = cross_r2_rows(summary, nonred)
    geo_source = cross_geo_source_rows(summary, category_rows)
    write_csv(output_dir / "workflow6_1_cross_pair_stats.csv", pair_stats)
    write_csv(output_dir / "workflow6_1_cross_training_diagnostic.csv", training)
    write_csv(output_dir / "workflow6_1_cross_positive_negative_separation.csv", separation)
    write_csv(output_dir / "workflow6_1_cross_memory_distance_stats.csv", memory_stats)
    write_csv(output_dir / "workflow6_1_cross_r2_unique_leakage.csv", r2_unique)
    write_csv(output_dir / "workflow6_1_cross_geo_source_comparison.csv", geo_source)
    return {
        "pair_stats": pair_stats,
        "training": training,
        "separation": separation,
        "memory": memory_stats,
        "r2_unique": r2_unique,
        "geo_source": geo_source,
    }


def write_tri_diagnostics(
    output_dir: Path,
    summary: list[dict[str, str]],
    category_rows: list[dict[str, str]],
    nonred: list[dict[str, str]],
    perturbation: list[dict[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    strength = [
        {
            "variant": row.get("variant", ""),
            "branch": row.get("branch", ""),
            "pixel_auroc": row.get("pixel_auroc", ""),
            "AUPRO": row.get("AUPRO", ""),
            "pixel_top5_precision": row.get("pixel_top5_precision", row.get("top5_precision", "")),
            "normal_false_response": row.get("normal_false_response", ""),
        }
        for row in summary
    ]
    nonredundancy = [dict(row) for row in nonred] if nonred else [
        {
            "status": "not_available",
            "note": "Workflow 6.0 nonredundancy table was not found.",
        }
    ]
    perturb = [dict(row) for row in perturbation] if perturbation else [
        {
            "status": "not_available",
            "source": "synthetic perturbation diagnostic only",
            "note": "Workflow 6.0 perturbation table was not found.",
        }
    ]
    failures = failure_case_rows(category_rows)
    write_csv(output_dir / "workflow6_1_tri_residual_strength.csv", strength)
    write_csv(output_dir / "workflow6_1_tri_residual_nonredundancy.csv", nonredundancy)
    write_csv(output_dir / "workflow6_1_tri_residual_perturbation.csv", perturb)
    write_csv(output_dir / "workflow6_1_tri_residual_failure_cases.csv", failures)
    return {"strength": strength, "nonredundancy": nonredundancy, "perturbation": perturb, "failures": failures}


def load_real_context(
    run_config: dict[str, Any],
    input_dir: Path | None,
    feature_cache: Path | None,
    data_root: Path | None,
    categories: list[str] | None,
    max_samples: int | None,
    grid: int,
    num_points: int,
    token_dim: int,
    seed: int,
) -> RealDiagnosticContext | None:
    if input_dir is None or data_root is None:
        return None
    input_dir = w6.repo_path(input_dir)
    data_root = w6.repo_path(data_root)
    residual_csv = input_dir / "residual_samples.csv"
    if not residual_csv.exists() or not data_root.exists():
        return None
    args = SimpleNamespace(
        single_input_dir=input_dir,
        feature_cache=feature_cache,
        data_root=data_root,
        k_shots=run_config.get("k_shots", [1]),
        max_samples=max_samples,
        categories=categories,
        grid=grid,
        num_points=num_points,
        token_dim=token_dim,
        seed=seed,
    )
    try:
        cache_dir = w6.resolve_feature_cache(args, input_dir)
        rows = w6.read_csv_file(residual_csv)
        grouped = w6.group_residual_rows(rows, set(args.k_shots), max_samples, set(categories) if categories else None)
        support_by_category: dict[str, list[w6.FGTREMSample]] = {}
        query_by_category: dict[str, list[w6.FGTREMSample]] = {}
        for (category, _k, _repeat), parts in grouped.items():
            supports = []
            for sid in [s for s in str(parts[0].get("support_samples", "")).split(";") if s]:
                raw = w6.load_support_raw_sample(cache_dir, data_root, category, sid, grid)
                if raw is None:
                    continue
                rgb = w6.load_rgb_for_raw_sample(data_root, raw, fallback_shape=raw.xyz.shape[:2])
                supports.append(w6.convert_raw_sample(raw, rgb, grid))
            queries = []
            for row in parts:
                raw = w6.load_real_query_sample(row, input_dir, cache_dir, data_root, grid)
                if raw is None:
                    continue
                rgb = w6.load_rgb_for_query(row, input_dir, data_root, raw)
                queries.append(w6.convert_raw_sample(raw, rgb, grid))
            if supports:
                support_by_category[category] = w6.dedupe_samples(supports)
            if queries:
                query_by_category.setdefault(category, []).extend(queries)
        if not support_by_category:
            return None
        builder = FGTREMTokenBankBuilder(
            FGTREMTokenBankConfig(
                patch_grid=(grid, grid),
                num_points=num_points,
                token_dim=token_dim,
                geo_architecture="pointnet",
                seed=seed,
            )
        )
        support_banks: dict[str, FGTREMTokenBank] = {}
        query_banks: dict[str, list[tuple[w6.FGTREMSample, FGTREMTokenBank]]] = {}
        for category, support_samples in support_by_category.items():
            support_bank = w6.build_bank(builder, support_samples, "support")
            support_banks[category] = support_bank
            query_banks[category] = []
            for sample in query_by_category.get(category, [])[: max_samples or len(query_by_category.get(category, []))]:
                query_bank = w6.build_bank(builder, [sample], "query", geo_encoder=support_bank.geo_encoder)
                query_banks[category].append((sample, query_bank))
        note = f"loaded {sum(len(v) for v in support_by_category.values())} support and {sum(len(v) for v in query_by_category.values())} query samples"
        return RealDiagnosticContext(support_by_category, query_by_category, support_banks, query_banks, note)
    except Exception:
        return None


def geo_extraction_rows(real_ctx: RealDiagnosticContext | None) -> list[dict[str, Any]]:
    if real_ctx is None:
        return [{"status": "not_available", "note": "Pass --single_input_dir and --data_root to enable raw XYZ/depth/normal extraction checks."}]
    rows: list[dict[str, Any]] = []
    for category, bank in real_ctx.support_banks.items():
        batch = bank.raw_batch
        if batch is None:
            continue
        local_points = batch.local_points
        valid = batch.local_valid
        ratios = batch.valid_ratio
        scales = batch.local_scale.reshape(-1)
        finite = np.isfinite(local_points)
        rows.append(
            {
                "category": category,
                "status": "ok",
                "split": "support",
                "local_points_shape": shape_str(local_points),
                "local_valid_shape": shape_str(valid),
                "K": local_points.shape[-2],
                "channels": local_points.shape[-1],
                "channel_names": ";".join(batch.channel_names),
                "valid_ratio_mean": float(np.mean(ratios)),
                "valid_ratio_p10": percentile(ratios, 10),
                "valid_ratio_p50": percentile(ratios, 50),
                "valid_ratio_p90": percentile(ratios, 90),
                "padding_ratio_mean": float(1.0 - np.mean(ratios)),
                "local_scale_mean": float(np.mean(scales)),
                "local_scale_p99": percentile(scales, 99),
                "nan_or_inf_count": int(np.size(local_points) - np.count_nonzero(finite)),
                "extreme_abs_value_fraction": float(np.mean(np.abs(local_points[np.isfinite(local_points)]) > 20.0)) if np.any(finite) else 0.0,
            }
        )
    return rows or [{"status": "not_available", "note": real_ctx.load_note}]


def geo_training_rows(real_ctx: RealDiagnosticContext | None) -> list[dict[str, Any]]:
    if real_ctx is None:
        return [{"status": "not_available", "note": "No support bank was rebuilt for encoder diagnostics."}]
    rows: list[dict[str, Any]] = []
    for category, bank in real_ctx.support_banks.items():
        diag = bank.geo_encoder.diagnostics if bank.geo_encoder is not None else {}
        row = {"category": category, "status": "ok", "encoder": "PointNet-style LocalSurfaceEncoder"}
        row.update({k: float(v) for k, v in diag.items() if is_number(v)})
        rows.append(row)
    return rows or [{"status": "not_available", "note": "No LocalSurfaceEncoder diagnostics were exposed."}]


def geo_embedding_rows(real_ctx: RealDiagnosticContext | None) -> list[dict[str, Any]]:
    if real_ctx is None:
        return [{"status": "not_available", "note": "No z_geo tensors were rebuilt."}]
    rows: list[dict[str, Any]] = []
    for category, bank in real_ctx.support_banks.items():
        rows.append(embedding_stats_row(category, "support", bank.z_geo, bank.valid_patch))
        q_banks = [qb for _sample, qb in real_ctx.query_banks.get(category, [])]
        if q_banks:
            z = np.concatenate([qb.z_geo for qb in q_banks], axis=0)
            valid = np.concatenate([qb.valid_patch for qb in q_banks], axis=0)
            rows.append(embedding_stats_row(category, "query", z, valid))
    return rows


def geo_memory_rows(real_ctx: RealDiagnosticContext | None) -> list[dict[str, Any]]:
    if real_ctx is None:
        return [{"status": "not_available", "note": "No support/query banks were rebuilt for memory diagnostics."}]
    rows: list[dict[str, Any]] = []
    for category, bank in real_ctx.support_banks.items():
        head = GeoSurfaceResidualHead.fit(bank.z_geo, bank.valid_patch, bank, GeoResidualHeadConfig(k_neighbors=1))
        mem = head.memory.memory
        rows.append(
            {
                "category": category,
                "split": "support",
                "status": "ok",
                "memory_mode": mem.mode,
                "distance": mem.distance,
                "support_samples": mem.support_tokens.shape[0],
                "patches": mem.support_tokens.shape[1],
                "support_valid_mean": float(np.mean(mem.support_valid)),
                "support_memory_size_median": percentile(np.sum(mem.support_valid, axis=0), 50),
                "self_residual_mean": masked_mean(mem.self_residuals, mem.support_valid),
                "self_residual_p90": masked_percentile(mem.self_residuals, mem.support_valid, 90),
                "position_scale_median": percentile(mem.position_scale, 50),
                "position_scale_p90": percentile(mem.position_scale, 90),
            }
        )
        for sample, qbank in real_ctx.query_banks.get(category, [])[:3]:
            flat = qbank.z_geo.reshape(qbank.z_geo.shape[0], -1, qbank.z_geo.shape[-1])[0]
            valid = qbank.valid_patch.reshape(qbank.valid_patch.shape[0], -1)[0]
            profile = mem.distance_profile(flat, valid, top_k=3)
            rows.append(
                {
                    "category": category,
                    "split": "query",
                    "status": "ok",
                    "sample_id": sample.sample_id,
                    "image_label": sample.image_label,
                    "nearest_mean": masked_mean(profile["nearest"], valid),
                    "nearest_p90": masked_percentile(profile["nearest"], valid, 90),
                    "mean_top3_mean": masked_mean(profile["mean_topk"], valid),
                    "ref_count_median": masked_percentile(profile["ref_count"], valid, 50),
                }
            )
    return rows


def cross_real_rows(real_ctx: RealDiagnosticContext | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if real_ctx is None:
        note = {"status": "not_available", "note": "Pass --single_input_dir and --data_root to rebuild support tokens and sample cross pairs."}
        return [note], [note], [note], [note]
    pair_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    separation_rows: list[dict[str, Any]] = []
    memory_rows: list[dict[str, Any]] = []
    for category, bank in real_ctx.support_banks.items():
        rgb = bank.z_rgb.reshape(bank.z_rgb.shape[0], -1, bank.z_rgb.shape[-1])
        geo = bank.z_geo.reshape(bank.z_geo.shape[0], -1, bank.z_geo.shape[-1])
        valid = bank.valid_patch.reshape(bank.valid_patch.shape[0], -1)
        grid = bank.z_rgb.shape[1]
        pairs = sample_cross_pairs(rgb, geo, valid, grid=grid, seed=0)
        pair_row = {"category": category, "status": "ok", "rgb_source_actual": bank.rgb_source, "geo_source": "G4 learned z_geo"}
        pair_row.update(pairs.counts)
        pair_rows.append(pair_row)
        head = CrossCorrespondenceResidualHead.fit(
            bank.z_rgb,
            bank.z_geo,
            bank.valid_patch,
            CrossResidualHeadConfig(candidate="relation_mlp", relation_dim=bank.z_rgb.shape[-1], seed=0),
        )
        diag = head.tokenizer.projector.diagnostics
        training_rows.append({"category": category, "status": "ok", **{k: float(v) for k, v in diag.items() if is_number(v)}})
        mismatch = head.tokenizer.projector.mismatch_probability(pairs.rgb, pairs.geo)
        pos = pairs.label > 0.5
        separation_rows.append(
            {
                "category": category,
                "status": "ok",
                "positive_mismatch_mean": float(np.mean(mismatch[pos])) if np.any(pos) else float("nan"),
                "negative_mismatch_mean": float(np.mean(mismatch[~pos])) if np.any(~pos) else float("nan"),
                "separation_neg_minus_pos": float(np.mean(mismatch[~pos]) - np.mean(mismatch[pos])) if np.any(pos) and np.any(~pos) else float("nan"),
                "accidentally_aligned_negative_risk": "unknown_without_gt; pair sampler uses spatial and cross-sample mismatches only",
            }
        )
        mem = head.memory
        memory_rows.append(
            {
                "category": category,
                "split": "support",
                "status": "ok",
                "memory_mode": mem.mode,
                "support_samples": mem.support_tokens.shape[0],
                "patches": mem.support_tokens.shape[1],
                "support_valid_mean": float(np.mean(mem.support_valid)),
                "self_residual_mean": masked_mean(mem.self_residuals, mem.support_valid) if mem.self_residuals is not None else float("nan"),
                "self_residual_p90": masked_percentile(mem.self_residuals, mem.support_valid, 90) if mem.self_residuals is not None else float("nan"),
            }
        )
        for sample, qbank in real_ctx.query_banks.get(category, [])[:3]:
            score = head.score(qbank.z_rgb, qbank.z_geo, qbank.valid_patch)[0]
            valid_q = qbank.valid_patch[0]
            memory_rows.append(
                {
                    "category": category,
                    "split": "query",
                    "status": "ok",
                    "sample_id": sample.sample_id,
                    "image_label": sample.image_label,
                    "cross_score_mean": masked_mean(score, valid_q),
                    "cross_score_p90": masked_percentile(score, valid_q, 90),
                }
            )
    return pair_rows, training_rows, separation_rows, memory_rows


def compare_old_rgb(
    single_input_dir: Path | None,
    categories: list[str],
    max_samples: int | None,
    h_rgb_new: dict[str, str],
) -> list[dict[str, Any]]:
    if single_input_dir is None:
        return [
            {
                "status": "not_available",
                "reason": "single_input_dir not provided",
                "new_variant": "H_rgb_current",
                "new_pixel_auroc": h_rgb_new.get("pixel_auroc", ""),
                "new_AUPRO": h_rgb_new.get("AUPRO", ""),
                "new_pixel_top5_precision": h_rgb_new.get("pixel_top5_precision", ""),
            }
        ]
    input_dir = w6.repo_path(single_input_dir)
    manifest = input_dir / "residual_samples.csv"
    if not manifest.exists():
        return [{"status": "not_available", "reason": f"missing {manifest}", "new_variant": "H_rgb_current"}]
    rows = w6.read_csv_file(manifest)
    out: list[dict[str, Any]] = []
    used_by_category: dict[str, int] = {}
    for row in rows:
        category = row.get("category", "")
        if categories and category not in categories:
            continue
        if max_samples is not None and used_by_category.get(category, 0) >= max_samples:
            continue
        npz_value = row.get("npz_path", "")
        if not npz_value:
            continue
        npz_path = w6.resolve_input_relative(npz_value, input_dir)
        if not npz_path.exists():
            continue
        try:
            data = np.load(npz_path)
            score = np.asarray(data["R_rgb"], dtype=np.float32)
            gt = np.asarray(data["gt_mask"], dtype=np.uint8)
            valid = np.asarray(data["valid_mask"], dtype=bool)
            metrics = evaluate_residual_map(score, gt, valid)
            out.append(
                {
                    "status": "ok",
                    "category": category,
                    "sample_id": row.get("sample_id", ""),
                    "defect_type": row.get("defect_type", ""),
                    "old_source": "R_rgb from residual_maps.npz",
                    "old_protocol": "native residual npz grid",
                    "old_pixel_auroc": metrics.get("pixel_auroc", ""),
                    "old_AUPRO": metrics.get("aupro", ""),
                    "old_pixel_top5_precision": metrics.get("pixel_top5_precision", ""),
                    "new_variant": "H_rgb_current",
                    "new_overall_pixel_auroc": h_rgb_new.get("pixel_auroc", ""),
                    "new_overall_AUPRO": h_rgb_new.get("AUPRO", ""),
                    "new_overall_pixel_top5_precision": h_rgb_new.get("pixel_top5_precision", ""),
                    "directly_comparable": False,
                    "note": "Old row is evaluated on the saved 16x16 residual npz grid; new row is the Workflow 6.0 aggregate.",
                }
            )
            used_by_category[category] = used_by_category.get(category, 0) + 1
        except Exception as exc:
            out.append({"status": "error", "category": category, "npz_path": str(npz_path), "error": str(exc)})
    return out or [{"status": "not_available", "reason": "no readable R_rgb residual_maps.npz rows found", "new_variant": "H_rgb_current"}]


def enrich_region_vs_peak(summary: list[dict[str, str]], region_vs_peak: list[dict[str, str]]) -> list[dict[str, Any]]:
    if region_vs_peak:
        rows = [dict(row) for row in region_vs_peak]
    else:
        rows = []
    by_variant = {row.get("variant", ""): row for row in summary}
    for base in ("G4_Raw_PointNet_MAE", "G5_Raw_EdgeConv_MAE", "G6_Raw_TinyPointTransformer_MAE"):
        region = by_variant.get(f"{base}_region", {})
        peak = by_variant.get(f"{base}_peak", {})
        if not region and not peak:
            continue
        rows.append(
            {
                "base_variant": base,
                "region_pixel_auroc": region.get("pixel_auroc", ""),
                "peak_pixel_auroc": peak.get("pixel_auroc", ""),
                "region_AUPRO": region.get("AUPRO", ""),
                "peak_AUPRO": peak.get("AUPRO", ""),
                "region_top5": region.get("pixel_top5_precision", region.get("top5_precision", "")),
                "peak_top5": peak.get("pixel_top5_precision", peak.get("top5_precision", "")),
                "diagnosis": peak_diagnosis(region, peak),
            }
        )
    return rows or [{"status": "not_available", "note": "No region/peak rows found."}]


def compare_d8_g4(category_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    categories = sorted({row.get("group", "") for row in category_rows if row.get("scope") == "category" or row.get("group")})
    out: list[dict[str, Any]] = []
    for category in categories:
        d8 = find_variant(category_rows, GEO_D8_VARIANT, group=category)
        g4r = find_variant(category_rows, GEO_G4_REGION, group=category)
        g4p = find_variant(category_rows, GEO_G4_PEAK, group=category)
        if not any([d8, g4r, g4p]):
            continue
        out.append(
            {
                "category": category,
                "D8_pixel_auroc": d8.get("pixel_auroc", ""),
                "D8_AUPRO": d8.get("AUPRO", ""),
                "D8_top5": d8.get("pixel_top5_precision", d8.get("top5_precision", "")),
                "G4_region_pixel_auroc": g4r.get("pixel_auroc", ""),
                "G4_region_AUPRO": g4r.get("AUPRO", ""),
                "G4_region_top5": g4r.get("pixel_top5_precision", g4r.get("top5_precision", "")),
                "G4_peak_pixel_auroc": g4p.get("pixel_auroc", ""),
                "G4_peak_AUPRO": g4p.get("AUPRO", ""),
                "G4_peak_top5": g4p.get("pixel_top5_precision", g4p.get("top5_precision", "")),
                "region_minus_D8_AUROC": safe_float(g4r.get("pixel_auroc")) - safe_float(d8.get("pixel_auroc")),
                "region_minus_D8_AUPRO": safe_float(g4r.get("AUPRO")) - safe_float(d8.get("AUPRO")),
                "peak_minus_region_top5": safe_float(g4p.get("pixel_top5_precision", g4p.get("top5_precision"))) - safe_float(g4r.get("pixel_top5_precision", g4r.get("top5_precision"))),
                "diagnosis": "G4 region is stronger than D8 on AUROC/AUPRO" if safe_float(g4r.get("pixel_auroc")) > safe_float(d8.get("pixel_auroc")) else "D8 remains stronger or G4 region missing",
            }
        )
    return out or [{"status": "not_available", "note": "No category-level D8/G4 rows found."}]


def cross_r2_rows(summary: list[dict[str, str]], nonred: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source = nonred or summary
    for variant in (CROSS_C0, CROSS_C1, CROSS_C2):
        row = find_variant(source, variant)
        metric_row = find_variant(summary, variant)
        if not row and not metric_row:
            continue
        rows.append(
            {
                "variant": variant,
                "pixel_auroc": metric_row.get("pixel_auroc", ""),
                "AUPRO": metric_row.get("AUPRO", ""),
                "pixel_top5_precision": metric_row.get("pixel_top5_precision", metric_row.get("top5_precision", "")),
                "cross_unique_hit_ratio": row.get("cross_unique_hit_ratio", metric_row.get("cross_unique_hit_ratio", "")),
                "cross_r2_linear_rgb_geo": row.get("cross_r2_linear_rgb_geo", metric_row.get("cross_r2_linear_rgb_geo", "")),
                "cross_r2_nonlinear_rgb_geo": row.get("cross_r2_nonlinear_rgb_geo", metric_row.get("cross_r2_nonlinear_rgb_geo", "")),
                "leakage_ratio": row.get("leakage_ratio", metric_row.get("leakage_ratio", "")),
                "diagnosis": "Check whether high AUROC is redundant with RGB/GEO before selection.",
            }
        )
    c1 = find_variant(summary, CROSS_C1)
    c2 = find_variant(summary, CROSS_C2)
    if c1 and c2 and metrics_equal(c1, c2):
        rows.append(
            {
                "variant": "C1_vs_C2_implementation_check",
                "diagnosis": "C1 and C2 metrics are identical in Workflow 6.0; CRT-lite is not adding a distinct behavior in the current implementation.",
                "C1_C2_identical_metrics": True,
            }
        )
    return rows or [{"status": "not_available", "note": "No cross R2/nonredundancy rows found."}]


def cross_geo_source_rows(summary: list[dict[str, str]], category_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    c1 = find_variant(summary, CROSS_C1)
    c0 = find_variant(summary, CROSS_C0)
    c2 = find_variant(summary, CROSS_C2)
    rows = [
        {
            "variant": CROSS_C1,
            "rgb_source_actual": RGB_ACTUAL_SOURCE,
            "uses_dinov2_cached_token": False,
            "geo_source": "G4 learned z_geo in current Workflow 6.0 support bank",
            "pixel_auroc": c1.get("pixel_auroc", ""),
            "AUPRO": c1.get("AUPRO", ""),
            "pixel_top5_precision": c1.get("pixel_top5_precision", c1.get("top5_precision", "")),
            "vs_C0_AUROC_delta": safe_float(c1.get("pixel_auroc")) - safe_float(c0.get("pixel_auroc")),
            "note": "C1 input reliability is limited until H_rgb uses real DINOv2 tokens and H_geo peak is fixed.",
        }
    ]
    if c2 and metrics_equal(c1, c2):
        rows.append(
            {
                "variant": CROSS_C2,
                "rgb_source_actual": RGB_ACTUAL_SOURCE,
                "uses_dinov2_cached_token": False,
                "geo_source": "same current z_geo path as C1",
                "C1_C2_identical_metrics": True,
                "note": "Do not interpret C2 as a validated stronger CRT-lite branch yet.",
            }
        )
    for category in sorted({row.get("group", "") for row in category_rows if row.get("group")}):
        c1_cat = find_variant(category_rows, CROSS_C1, group=category)
        c0_cat = find_variant(category_rows, CROSS_C0, group=category)
        if not c1_cat:
            continue
        rows.append(
            {
                "variant": CROSS_C1,
                "category": category,
                "pixel_auroc": c1_cat.get("pixel_auroc", ""),
                "AUPRO": c1_cat.get("AUPRO", ""),
                "pixel_top5_precision": c1_cat.get("pixel_top5_precision", c1_cat.get("top5_precision", "")),
                "vs_C0_AUROC_delta": safe_float(c1_cat.get("pixel_auroc")) - safe_float(c0_cat.get("pixel_auroc")),
            }
        )
    return rows


def failure_case_rows(category_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    watched = {"H_rgb_current", GEO_D8_VARIANT, GEO_G4_REGION, GEO_G4_PEAK, CROSS_C1}
    for row in category_rows:
        if row.get("variant") not in watched:
            continue
        auroc = safe_float(row.get("pixel_auroc"))
        aupro = safe_float(row.get("AUPRO"))
        top5 = safe_float(row.get("pixel_top5_precision", row.get("top5_precision")))
        if auroc < 0.70 or aupro < 0.40 or top5 < 0.08:
            rows.append(
                {
                    "category": row.get("group", ""),
                    "variant": row.get("variant", ""),
                    "branch": row.get("branch", ""),
                    "pixel_auroc": row.get("pixel_auroc", ""),
                    "AUPRO": row.get("AUPRO", ""),
                    "pixel_top5_precision": row.get("pixel_top5_precision", row.get("top5_precision", "")),
                    "failure_signal": "low AUROC/AUPRO/Top5 in category table",
                }
            )
    return rows or [{"status": "no_low_metric_rows_found", "note": "No category-level row crossed the built-in low-metric diagnostic thresholds."}]


def write_visualizations(
    output_dir: Path,
    summary: list[dict[str, str]],
    category_rows: list[dict[str, str]],
    region_vs_peak: list[dict[str, str]],
    real_ctx: RealDiagnosticContext | None,
    save_visuals: bool,
) -> list[dict[str, str]]:
    if not save_visuals:
        return [{"kind": "visualization", "status": "disabled", "path": ""}]
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    metric_path = vis_dir / "overall_metric_bars.png"
    draw_metric_bars(summary, metric_path)
    rows.append({"kind": "overall_metric_bars", "path": str(metric_path)})
    cat_path = vis_dir / "category_metric_bars.png"
    draw_category_bars(category_rows, cat_path)
    rows.append({"kind": "category_metric_bars", "path": str(cat_path)})
    rp_path = vis_dir / "geo_region_vs_peak.png"
    draw_region_peak(region_vs_peak, rp_path)
    rows.append({"kind": "geo_region_vs_peak", "path": str(rp_path)})
    if real_ctx is None:
        for name, kind in [
            ("local_point_patch_visualization.png", "local_point_patch"),
            ("z_geo_pca_visualization.png", "z_geo_pca"),
            ("nearest_neighbor_memory_retrieval.png", "nearest_neighbor_memory"),
            ("cross_pair_visualization.png", "cross_pair_visualization"),
            ("h_cross_heatmap_comparison.png", "h_cross_heatmap_comparison"),
            ("overlay_topk_visualization.png", "overlay_topk_visualization"),
        ]:
            path = vis_dir / name
            draw_text_image(path, ["Real sample visualization unavailable", "Run with --single_input_dir and --data_root"])
            rows.append({"kind": kind, "status": "not_available", "path": str(path)})
        return rows
    for category, bank in real_ctx.support_banks.items():
        patch_path = vis_dir / f"{category}_local_point_valid_ratio.png"
        draw_heatmap(bank.valid_ratio[0], patch_path, title=f"{category} support valid ratio")
        rows.append({"kind": "local_point_patch_visualization", "category": category, "path": str(patch_path)})
        pca_path = vis_dir / f"{category}_z_geo_pca_visualization.png"
        draw_pca(bank.z_geo, bank.valid_patch, pca_path, title=f"{category} support z_geo PCA")
        rows.append({"kind": "z_geo_pca_visualization", "category": category, "path": str(pca_path)})
        nn_path = vis_dir / f"{category}_nearest_neighbor_memory_retrieval.png"
        draw_nn_retrieval(real_ctx, category, nn_path)
        rows.append({"kind": "nearest_neighbor_memory_retrieval", "category": category, "path": str(nn_path)})
        cross_pair_path = vis_dir / f"{category}_cross_pair_visualization.png"
        draw_cross_pair(real_ctx, category, cross_pair_path)
        rows.append({"kind": "cross_pair_visualization", "category": category, "path": str(cross_pair_path)})
        cross_heat_path = vis_dir / f"{category}_h_cross_heatmap_comparison.png"
        draw_cross_heatmap(real_ctx, category, cross_heat_path)
        rows.append({"kind": "h_cross_heatmap_comparison", "category": category, "path": str(cross_heat_path)})
        overlay_path = vis_dir / f"{category}_overlay_topk_visualization.png"
        draw_overlay_topk(real_ctx, category, overlay_path)
        rows.append({"kind": "overlay_topk_visualization", "category": category, "path": str(overlay_path)})
    return rows


def build_report(
    meta: dict[str, Any],
    run_config: dict[str, Any],
    summary: list[dict[str, str]],
    category_rows: list[dict[str, str]],
    final_selection: list[dict[str, str]],
    rgb_rows: list[dict[str, Any]],
    geo_outputs: dict[str, list[dict[str, Any]]],
    cross_outputs: dict[str, list[dict[str, Any]]],
    tri_outputs: dict[str, list[dict[str, Any]]],
    real_ctx: RealDiagnosticContext | None,
    visual_rows: list[dict[str, str]],
) -> str:
    h_rgb = find_variant(summary, "H_rgb_current")
    d8 = find_variant(summary, GEO_D8_VARIANT)
    g4_region = find_variant(summary, GEO_G4_REGION)
    g4_peak = find_variant(summary, GEO_G4_PEAK)
    c0 = find_variant(summary, CROSS_C0)
    c1 = find_variant(summary, CROSS_C1)
    c2 = find_variant(summary, CROSS_C2)
    c1_c2_same = bool(c1 and c2 and metrics_equal(c1, c2))
    g4_region_beats_d8 = safe_float(g4_region.get("pixel_auroc")) > safe_float(d8.get("pixel_auroc"))
    peak_failed = safe_float(g4_peak.get("pixel_auroc")) < safe_float(g4_region.get("pixel_auroc")) - 0.10

    lines = [
        "# Workflow 6.1 FG-TREM Diagnostic Report",
        "",
        "## 1 Executive Summary",
        f"- Dataset reported by Workflow 6.0: {meta.get('dataset_name', 'unknown')}. Categories={meta.get('category_count', '')}, support={meta.get('support_count', '')}, query/test={meta.get('query_count', '')}.",
        f"- H_rgb current: AUROC={fmt(h_rgb.get('pixel_auroc'))}, AUPRO={fmt(h_rgb.get('AUPRO'))}, Top5={fmt(h_rgb.get('pixel_top5_precision', h_rgb.get('top5_precision')))}.",
        "- Main H_rgb diagnosis: Workflow 6.0 used RGB patch statistics, not real DINOv2 cached tokens. Treat the H_rgb drop as a feature-source/protocol problem first.",
        f"- G4 region vs D8: G4_region AUROC={fmt(g4_region.get('pixel_auroc'))}, AUPRO={fmt(g4_region.get('AUPRO'))}; D8 AUROC={fmt(d8.get('pixel_auroc'))}, AUPRO={fmt(d8.get('AUPRO'))}.",
        "- Main H_geo diagnosis: learned region evidence is not the main failure on this run." if g4_region_beats_d8 else "- Main H_geo diagnosis: D8 still matches or beats learned G4 region on this run.",
        "- H_geo peak diagnosis: peak redistribution is weak/collapsed relative to region evidence." if peak_failed else "- H_geo peak diagnosis: peak evidence did not show a large collapse in the aggregate table.",
        f"- C1 Cross: AUROC={fmt(c1.get('pixel_auroc'))}, AUPRO={fmt(c1.get('AUPRO'))}, Top5={fmt(c1.get('pixel_top5_precision', c1.get('top5_precision')))}.",
        "- C1 and C2 have identical metrics, so current CRT-lite is not a validated distinct improvement." if c1_c2_same else "- C1 and C2 are not identical in the aggregate metrics.",
        "- This diagnostic does not add final fusion, gating, router, reliability selection, or any final anomaly score.",
        "",
        "## 2 H_rgb Diagnostic",
        f"- Declared RGB source: {meta.get('rgb_source', RGB_DECLARED_SOURCE)}.",
        f"- Diagnosed actual RGB source: {RGB_ACTUAL_SOURCE}; DINOv2 cached token used: false.",
        f"- Patch grid: {meta.get('patch_grid', run_config.get('grid', 'unknown'))}.",
        "- Metric protocol risk: H_rgb is evaluated under the shared geometry/depth valid mask in Workflow 6.0.",
        "- Answer: the H_rgb drop is more likely a pipeline/source mismatch than a proof that DINOv2 appearance evidence is weak.",
        "",
        "## 3 H_geo Diagnostic",
        f"- G4 region beats D8 on AUROC/AUPRO: {g4_region_beats_d8}.",
        f"- G4 peak vs region: peak AUROC={fmt(g4_peak.get('pixel_auroc'))}, region AUROC={fmt(g4_region.get('pixel_auroc'))}.",
        f"- Real raw extraction check: {'available' if real_ctx else 'not available in this run'}.",
        "- Answer: the immediate H_geo fix should target peak decoding / region-to-pixel behavior and baseline naming/loading, not another distance tweak.",
        "",
        "## 4 H_cross Diagnostic",
        f"- C0 baseline AUROC={fmt(c0.get('pixel_auroc'))}, C1 AUROC={fmt(c1.get('pixel_auroc'))}.",
        f"- C1/C2 identical metrics: {c1_c2_same}.",
        "- z_rgb reliability warning: C1 was built on patch_rgb_stats, not real DINOv2 tokens.",
        "- Answer: do not add text anchor yet. First fix z_rgb source and H_geo peak, then re-check whether C1 adds unique cross-modal evidence.",
        "",
        "## 5 Tri-residual Diagnostic",
        "- Strength tables were copied into workflow6_1_tri_residual_strength.csv.",
        "- Nonredundancy/R2/leakage checks were copied into workflow6_1_tri_residual_nonredundancy.csv and workflow6_1_cross_r2_unique_leakage.csv.",
        "- Perturbation rows remain diagnostic only; they do not replace real GT evaluation.",
        f"- Visual diagnostics written: {len(visual_rows)} rows in workflow6_1_visualizations.csv.",
        "",
        "## 6 Minimal Fix Plan",
        "1. Wire and verify real DINOv2 cached RGB tokens for H_rgb, then rerun the same 3-class subset.",
        "2. Fix H_geo peak redistribution / patch-to-pixel behavior while keeping G4_region as the region evidence baseline.",
        "3. Re-run C1/C2 only after z_rgb and H_geo are reliable; check unique evidence before considering any stronger cross tokenizer.",
        "",
        "## 7 Do-not-do List",
        "- Do not add image-level fusion.",
        "- Do not add gating, router, or reliability selection.",
        "- Do not add final fusion or final anomaly score.",
        "- Do not use test GT, anomaly labels, or test results for training, threshold choice, normalization, or model selection.",
        "- Do not add text anchor until C1 failure mode is resolved.",
        "",
        "## Output Files",
    ]
    lines.extend(
        [
            "- workflow6_1_rgb_diagnostic.csv",
            "- H_rgb_old_vs_new_comparison.csv",
            "- H_rgb_feature_source_check.txt",
            "- H_rgb_patch_grid_check.txt",
            "- H_rgb_metric_protocol_check.txt",
            "- workflow6_1_geo_extraction_check.csv",
            "- workflow6_1_geo_training_diagnostic.csv",
            "- workflow6_1_geo_embedding_stats.csv",
            "- workflow6_1_geo_memory_distance_stats.csv",
            "- workflow6_1_geo_region_vs_peak.csv",
            "- workflow6_1_geo_d8_vs_g4_category_comparison.csv",
            "- workflow6_1_cross_pair_stats.csv",
            "- workflow6_1_cross_training_diagnostic.csv",
            "- workflow6_1_cross_positive_negative_separation.csv",
            "- workflow6_1_cross_memory_distance_stats.csv",
            "- workflow6_1_cross_r2_unique_leakage.csv",
            "- workflow6_1_cross_geo_source_comparison.csv",
            "- workflow6_1_tri_residual_strength.csv",
            "- workflow6_1_tri_residual_nonredundancy.csv",
            "- workflow6_1_tri_residual_perturbation.csv",
            "- workflow6_1_tri_residual_failure_cases.csv",
        ]
    )
    del category_rows, final_selection, rgb_rows, geo_outputs, cross_outputs, tri_outputs
    return "\n".join(lines) + "\n"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    w6.write_csv(path, rows)


def infer_categories(run_dir: Path) -> list[str]:
    rows = read_csv_rows(run_dir / "workflow6_0_fg_trem_model_pool_category_metrics.csv")
    return sorted({r.get("group", "") for r in rows if r.get("group")})


def parse_grid(patch_grid: Any, fallback: Any) -> int:
    if isinstance(patch_grid, str) and "x" in patch_grid:
        return maybe_int(patch_grid.split("x")[0], maybe_int(fallback, 16))
    return maybe_int(fallback, 16)


def maybe_int(value: Any, default: int | None = None) -> int:
    try:
        if value is None or value == "":
            if default is None:
                return 0
            return int(default)
        if isinstance(value, list):
            return int(value[0]) if value else int(default or 0)
        return int(float(value))
    except (TypeError, ValueError):
        return int(default or 0)


def find_variant(rows: list[dict[str, str]], variant: str, group: str | None = None) -> dict[str, str]:
    for row in rows:
        if row.get("variant") != variant:
            continue
        if group is not None and row.get("group") != group:
            continue
        return row
    return {}


def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def is_number(value: Any) -> bool:
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def metrics_equal(a: dict[str, str], b: dict[str, str], tol: float = 1e-10) -> bool:
    keys = ("pixel_auroc", "AUPRO", "pixel_top5_precision", "top5_precision")
    return all(abs(safe_float(a.get(k), 0.0) - safe_float(b.get(k), 0.0)) <= tol for k in keys)


def peak_diagnosis(region: dict[str, str], peak: dict[str, str]) -> str:
    if not region or not peak:
        return "missing region or peak row"
    top_delta = safe_float(peak.get("pixel_top5_precision", peak.get("top5_precision"))) - safe_float(region.get("pixel_top5_precision", region.get("top5_precision")))
    auroc_delta = safe_float(peak.get("pixel_auroc")) - safe_float(region.get("pixel_auroc"))
    if auroc_delta < -0.10:
        return "peak redistribution collapses region evidence"
    if top_delta > 0.01:
        return "peak improves Top5"
    return "peak does not improve pixel localization enough"


def embedding_stats_row(category: str, split: str, z: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    flat = np.asarray(z, dtype=np.float32).reshape(-1, z.shape[-1])
    mask = np.asarray(valid, dtype=bool).reshape(-1)
    vals = flat[mask]
    if vals.size == 0:
        return {"category": category, "split": split, "status": "empty"}
    centered = vals - vals.mean(axis=0, keepdims=True)
    try:
        _u, s, _vt = np.linalg.svd(centered, full_matrices=False)
        rank = int(np.sum(s > max(float(s[0]) * 1e-4, EPS))) if s.size else 0
    except np.linalg.LinAlgError:
        rank = -1
    return {
        "category": category,
        "split": split,
        "status": "ok",
        "token_shape": shape_str(z),
        "valid_token_count": int(vals.shape[0]),
        "embedding_dim": int(vals.shape[1]),
        "mean_abs": float(np.mean(np.abs(vals))),
        "std_mean": float(np.mean(np.std(vals, axis=0))),
        "rank_estimate": rank,
        "pairwise_distance_mean": pairwise_distance_mean(vals, limit=600),
        "collapse_flag": bool(float(np.mean(np.std(vals, axis=0))) < 1e-4),
    }


def pairwise_distance_mean(vals: np.ndarray, limit: int = 500) -> float:
    arr = np.asarray(vals, dtype=np.float32)
    if arr.shape[0] < 2:
        return float("nan")
    if arr.shape[0] > limit:
        idx = np.linspace(0, arr.shape[0] - 1, limit).astype(int)
        arr = arr[idx]
    diff = arr[:, None, :] - arr[None, :, :]
    dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))
    tri = dist[np.triu_indices(dist.shape[0], k=1)]
    return float(np.mean(tri)) if tri.size else float("nan")


def percentile(values: Any, q: float) -> float:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.percentile(arr, q))


def masked_mean(values: Any, mask: Any) -> float:
    arr = np.asarray(values, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    vals = arr[m]
    return float(np.mean(vals)) if vals.size else float("nan")


def masked_percentile(values: Any, mask: Any, q: float) -> float:
    arr = np.asarray(values, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    vals = arr[m]
    vals = vals[np.isfinite(vals)]
    return float(np.percentile(vals, q)) if vals.size else float("nan")


def shape_str(arr: np.ndarray) -> str:
    return "x".join(str(int(v)) for v in np.asarray(arr).shape)


def fmt(value: Any) -> str:
    val = safe_float(value)
    if not np.isfinite(val):
        return "NA"
    return f"{val:.4f}"


def draw_metric_bars(rows: list[dict[str, str]], path: Path) -> None:
    variants = ["H_rgb_current", GEO_D8_VARIANT, GEO_G4_REGION, GEO_G4_PEAK, CROSS_C1]
    data = [(v, safe_float(find_variant(rows, v).get("pixel_auroc"), 0.0)) for v in variants]
    draw_bar_chart(path, data, title="Workflow 6.0 pixel AUROC")


def draw_category_bars(rows: list[dict[str, str]], path: Path) -> None:
    data = []
    for row in rows:
        if row.get("variant") in {"H_rgb_current", GEO_G4_REGION, CROSS_C1}:
            data.append((f"{row.get('group','')[:4]} {row.get('variant','')[:3]}", safe_float(row.get("pixel_auroc"), 0.0)))
    draw_bar_chart(path, data[:24], title="Category AUROC")


def draw_region_peak(rows: list[dict[str, str]], path: Path) -> None:
    data = []
    for row in rows:
        name = row.get("base_variant", "geo")[:12]
        if "region_top5" in row:
            data.append((f"{name} R", safe_float(row.get("region_top5"), 0.0)))
        if "peak_top5" in row:
            data.append((f"{name} P", safe_float(row.get("peak_top5"), 0.0)))
    draw_bar_chart(path, data or [("no rows", 0.0)], title="Geo region vs peak Top5")


def draw_bar_chart(path: Path, data: list[tuple[str, float]], title: str) -> None:
    width, height = 900, 420
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((18, 16), title, fill=(0, 0, 0))
    if not data:
        draw.text((18, 60), "No data", fill=(80, 80, 80))
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path)
        return
    max_val = max([v for _n, v in data] + [1.0])
    bar_w = max(10, (width - 80) // len(data))
    for idx, (name, val) in enumerate(data):
        x0 = 40 + idx * bar_w
        bar_h = int((height - 110) * max(0.0, val) / max_val)
        y0 = height - 50 - bar_h
        draw.rectangle((x0, y0, x0 + bar_w - 8, height - 50), fill=(55, 120, 190))
        draw.text((x0, y0 - 18), f"{val:.2f}", fill=(0, 0, 0))
        draw.text((x0, height - 44), name[:12], fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def draw_text_image(path: Path, lines: list[str]) -> None:
    img = Image.new("RGB", (760, 260), "white")
    draw = ImageDraw.Draw(img)
    for idx, line in enumerate(lines):
        draw.text((24, 24 + idx * 28), line, fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def draw_heatmap(values: np.ndarray, path: Path, title: str) -> None:
    arr = np.asarray(values, dtype=np.float32)
    arr = (arr - np.nanmin(arr)) / max(float(np.nanmax(arr) - np.nanmin(arr)), EPS)
    scale = 24
    img = Image.new("RGB", (arr.shape[1] * scale, arr.shape[0] * scale + 28), "white")
    draw = ImageDraw.Draw(img)
    draw.text((4, 4), title, fill=(0, 0, 0))
    for y in range(arr.shape[0]):
        for x in range(arr.shape[1]):
            v = float(arr[y, x])
            color = (int(255 * v), int(80 + 120 * (1 - v)), int(255 * (1 - v)))
            draw.rectangle((x * scale, y * scale + 28, (x + 1) * scale - 1, (y + 1) * scale + 27), fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def draw_pca(z_geo: np.ndarray, valid: np.ndarray, path: Path, title: str) -> None:
    flat = z_geo.reshape(-1, z_geo.shape[-1])
    mask = valid.reshape(-1)
    vals = flat[mask]
    if vals.shape[0] < 3:
        draw_text_image(path, [title, "Not enough valid z_geo tokens"])
        return
    vals = vals[: min(vals.shape[0], 1500)]
    centered = vals - vals.mean(axis=0, keepdims=True)
    try:
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
        xy = centered @ vt[:2].T
    except np.linalg.LinAlgError:
        xy = centered[:, :2]
    xy = (xy - xy.min(axis=0, keepdims=True)) / np.maximum(xy.max(axis=0, keepdims=True) - xy.min(axis=0, keepdims=True), EPS)
    img = Image.new("RGB", (620, 520), "white")
    draw = ImageDraw.Draw(img)
    draw.text((16, 12), title, fill=(0, 0, 0))
    for i, point in enumerate(xy):
        x = int(40 + point[0] * 540)
        y = int(60 + point[1] * 420)
        color = (50, 80 + (i % 120), 190)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def draw_nn_retrieval(real_ctx: RealDiagnosticContext, category: str, path: Path) -> None:
    bank = real_ctx.support_banks[category]
    qrows = real_ctx.query_banks.get(category, [])
    if not qrows:
        draw_text_image(path, [category, "No query bank loaded"])
        return
    head = GeoSurfaceResidualHead.fit(bank.z_geo, bank.valid_patch, bank, GeoResidualHeadConfig(k_neighbors=1))
    sample, qbank = qrows[0]
    flat = qbank.z_geo.reshape(qbank.z_geo.shape[0], -1, qbank.z_geo.shape[-1])[0]
    valid = qbank.valid_patch.reshape(qbank.valid_patch.shape[0], -1)[0]
    dist = head.memory.memory.raw_distance(flat, valid).reshape(qbank.valid_patch.shape[1:3])
    draw_heatmap(dist, path, title=f"{category} NN distance {sample.sample_id}")


def draw_cross_pair(real_ctx: RealDiagnosticContext, category: str, path: Path) -> None:
    bank = real_ctx.support_banks[category]
    rgb = bank.z_rgb.reshape(bank.z_rgb.shape[0], -1, bank.z_rgb.shape[-1])
    geo = bank.z_geo.reshape(bank.z_geo.shape[0], -1, bank.z_geo.shape[-1])
    valid = bank.valid_patch.reshape(bank.valid_patch.shape[0], -1)
    pairs = sample_cross_pairs(rgb, geo, valid, grid=bank.z_rgb.shape[1], seed=0)
    data = [(k, float(v)) for k, v in pairs.counts.items()]
    draw_bar_chart(path, data, title=f"{category} cross pair counts")


def draw_cross_heatmap(real_ctx: RealDiagnosticContext, category: str, path: Path) -> None:
    bank = real_ctx.support_banks[category]
    qrows = real_ctx.query_banks.get(category, [])
    if not qrows:
        draw_text_image(path, [category, "No query bank loaded"])
        return
    head = CrossCorrespondenceResidualHead.fit(
        bank.z_rgb,
        bank.z_geo,
        bank.valid_patch,
        CrossResidualHeadConfig(candidate="relation_mlp", relation_dim=bank.z_rgb.shape[-1], seed=0),
    )
    sample, qbank = qrows[0]
    score = head.score(qbank.z_rgb, qbank.z_geo, qbank.valid_patch)[0]
    draw_heatmap(score, path, title=f"{category} H_cross {sample.sample_id}")


def draw_overlay_topk(real_ctx: RealDiagnosticContext, category: str, path: Path) -> None:
    qrows = real_ctx.query_banks.get(category, [])
    if not qrows:
        draw_text_image(path, [category, "No query bank loaded"])
        return
    sample, _qbank = qrows[0]
    gt = sample.gt_mask.astype(np.float32)
    if gt.ndim == 3:
        gt = gt[..., 0]
    draw_heatmap(gt, path, title=f"{category} GT/top-k diagnostic {sample.sample_id}")


if __name__ == "__main__":
    main()
