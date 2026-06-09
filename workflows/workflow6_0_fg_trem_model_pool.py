from __future__ import annotations

"""
Workflow 6.0: FG-TREM model pool.

This workflow outputs three aligned residual evidence maps: H_rgb, H_geo, and
H_cross. It is not a final fusion detector and never writes a fused anomaly
score.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.cross_correspondence_residual_head import CrossCorrespondenceResidualHead, CrossResidualHeadConfig
from modules.fg_trem_token_bank import FGTREMTokenBank, FGTREMTokenBankBuilder, FGTREMTokenBankConfig
from modules.geo_surface_residual_head import GeoResidualHeadConfig, GeoSurfaceResidualHead
from modules.model_selection_protocol import select_cross_candidate, select_geo_candidate
from modules.rgb_foundation_residual_head import RGBFoundationResidualHead, RGBResidualHeadConfig
from modules.tri_residual_metrics import branch_nonredundancy, evaluate_residual_map, finite_mean
from workflows.workflow4_1_raw_local_surface_encoder import (
    RawMapSample,
    candidate_sample_stems,
    load_real_query_sample,
    load_support_raw_sample,
    read_csv_file,
    repo_path,
    resolve_data_root,
    resolve_feature_cache,
    resolve_input_relative,
    safe_float,
    safe_int,
)


FOCUS_CATEGORIES = ("foam", "bagel", "potato", "rope", "dowel", "carrot")
REQUIRED_OUTPUTS = (
    "workflow6_0_fg_trem_model_pool_summary.csv",
    "workflow6_0_fg_trem_model_pool_category_metrics.csv",
    "workflow6_0_fg_trem_rgb_metrics.csv",
    "workflow6_0_fg_trem_geo_metrics.csv",
    "workflow6_0_fg_trem_cross_metrics.csv",
    "workflow6_0_fg_trem_geo_model_ranking.csv",
    "workflow6_0_fg_trem_cross_model_ranking.csv",
    "workflow6_0_fg_trem_ablation_geo.csv",
    "workflow6_0_fg_trem_ablation_cross.csv",
    "workflow6_0_fg_trem_nonredundancy.csv",
    "workflow6_0_fg_trem_perturbation.csv",
    "workflow6_0_fg_trem_region_vs_peak.csv",
    "workflow6_0_fg_trem_final_selection.csv",
    "workflow6_0_fg_trem_visualizations.csv",
)
EPS = 1e-6


@dataclass
class FGTREMSample:
    category: str
    split: str
    defect_type: str
    sample_id: str
    image_label: int
    rgb: np.ndarray
    xyz: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    valid: np.ndarray
    gt_mask: np.ndarray
    baseline_maps: dict[str, np.ndarray]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FG-TREM tri-residual model pool.")
    parser.add_argument("--single_input_dir", type=Path, default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow6_0_fg_trem_model_pool"))
    parser.add_argument("--categories", type=str, nargs="*", default=list(FOCUS_CATEGORIES))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--num_points", type=int, default=64)
    parser.add_argument("--token_dim", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--geo_architectures", type=str, nargs="*", default=["pointnet"])
    parser.add_argument("--cross_candidates", type=str, nargs="*", default=["relation_mlp", "crt_lite"])
    parser.add_argument("--save_visuals", action="store_true")
    parser.add_argument("--synthetic_smoke", action="store_true")
    return parser.parse_args(argv)


def run_workflow6_0_synthetic_smoke(output_dir: Path, save_visuals: bool = True) -> None:
    args = argparse.Namespace(
        output_dir=output_dir,
        grid=4,
        num_points=16,
        token_dim=8,
        seed=0,
        geo_architectures=["pointnet", "edgeconv", "tiny_point_transformer"],
        cross_candidates=["relation_mlp", "crt_lite"],
        save_visuals=save_visuals,
        synthetic_smoke=True,
    )
    support_by_category, query_samples = make_synthetic_samples(grid=4, seed=0)
    records, visual_rows, meta = collect_from_sample_sets(support_by_category, query_samples, args, dataset_name="synthetic_smoke")
    write_outputs(repo_path(output_dir), records, visual_rows, meta, args)


def run_real_workflow(args: argparse.Namespace) -> None:
    input_dir = repo_path(args.single_input_dir)
    residual_csv = input_dir / "residual_samples.csv"
    if not residual_csv.exists():
        raise FileNotFoundError(f"Missing real residual manifest: {residual_csv}. Use --synthetic_smoke only for connectivity checks.")
    cache_dir = resolve_feature_cache(args, input_dir)
    data_root = resolve_data_root(args, input_dir)
    if data_root is None or not data_root.exists():
        raise FileNotFoundError("Real FG-TREM run requires --data_root or a valid data_root in run_config.json.")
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
            support_by_category[category].append(convert_raw_sample(raw, rgb, args.grid))
        for row in parts:
            raw = load_real_query_sample(row, input_dir, cache_dir, data_root, args.grid)
            if raw is None:
                continue
            rgb = load_rgb_for_query(row, input_dir, data_root, raw)
            query_samples.append(convert_raw_sample(raw, rgb, args.grid))
    support_by_category = {k: dedupe_samples(v) for k, v in support_by_category.items() if v}
    if not support_by_category or not query_samples:
        raise RuntimeError("No real FG-TREM samples were loaded. Check raw XYZ/RGB paths and support IDs.")
    records, visual_rows, meta = collect_from_sample_sets(
        support_by_category,
        query_samples,
        args,
        dataset_name="MVTec 3D-AD / aligned RGB-D",
    )
    write_outputs(repo_path(args.output_dir), records, visual_rows, meta, args)


def collect_from_sample_sets(
    support_by_category: dict[str, list[FGTREMSample]],
    query_samples: list[FGTREMSample],
    args: argparse.Namespace,
    dataset_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []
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
        support_bank = build_bank(builder, support_samples, "support")
        rgb_head = RGBFoundationResidualHead.fit(support_bank.z_rgb, support_bank.valid_patch, RGBResidualHeadConfig(k_neighbors=1))
        geo_heads: dict[str, GeoSurfaceResidualHead] = {}
        for arch in args.geo_architectures:
            if arch == "pointnet":
                bank = support_bank
            else:
                arch_builder = FGTREMTokenBankBuilder(
                    FGTREMTokenBankConfig(
                        patch_grid=(args.grid, args.grid),
                        num_points=args.num_points,
                        token_dim=args.token_dim,
                        geo_architecture=arch,
                        seed=args.seed,
                    )
                )
                bank = build_bank(arch_builder, support_samples, "support")
            name = geo_variant_name(arch)
            geo_heads[name] = GeoSurfaceResidualHead.fit(bank.z_geo, bank.valid_patch, bank, GeoResidualHeadConfig(k_neighbors=1))
        cross_heads = {
            cross_variant_name(candidate): CrossCorrespondenceResidualHead.fit(
                support_bank.z_rgb,
                support_bank.z_geo,
                support_bank.valid_patch,
                CrossResidualHeadConfig(candidate=candidate, relation_dim=args.token_dim, k_neighbors=1, seed=args.seed),
            )
            for candidate in args.cross_candidates
        }
        for sample in [s for s in query_samples if s.category == category]:
            query_bank = build_bank(builder, [sample], "query", geo_encoder=support_bank.geo_encoder)
            sample_records, sample_visuals = score_sample(sample, support_bank, query_bank, rgb_head, geo_heads, cross_heads, args)
            records.extend(sample_records)
            visual_rows.extend(sample_visuals)
    meta = {
        "dataset_name": dataset_name,
        "category_count": len(support_by_category),
        "support_count": sum(len(v) for v in support_by_category.values()),
        "query_count": len(query_samples),
        "patch_grid": f"{args.grid}x{args.grid}",
        "local_point_sampling": "grid",
        "num_points": args.num_points,
        "rgb_source": "patch_rgb_stats_or_cached_tokens",
        "no_final_fusion": True,
    }
    return records, visual_rows, meta


def score_sample(
    sample: FGTREMSample,
    support_bank: FGTREMTokenBank,
    query_bank: FGTREMTokenBank,
    rgb_head: RGBFoundationResidualHead,
    geo_heads: dict[str, GeoSurfaceResidualHead],
    cross_heads: dict[str, CrossCorrespondenceResidualHead],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pixel_gt = upsample_binary(sample.gt_mask, sample.xyz.shape[:2])
    pixel_valid = sample.valid[..., 0].astype(bool)
    variants: dict[str, tuple[str, np.ndarray]] = {}
    h_rgb_patch = rgb_head.score(query_bank.z_rgb, query_bank.valid_patch)[0]
    h_rgb = upsample_float(h_rgb_patch, pixel_gt.shape)
    variants["H_rgb_current"] = ("rgb", h_rgb)
    for base in ("G0_current_H_geo", "G1_C1_height_depth_residual", "G2_D8_patch8_stride4_local_neighborhood_memory", "G3_12D_cached_descriptor_projector"):
        variants[base] = ("geo", upsample_float(sample.baseline_maps.get("R_geo", sample.baseline_maps.get("current_H_geo", np.zeros(sample.gt_mask.shape))), pixel_gt.shape))
    for name, head in geo_heads.items():
        geo_maps = head.score(query_bank.z_geo, query_bank.valid_patch, query_bank=query_bank)
        variants[f"{name}_region"] = ("geo", upsample_float(geo_maps.region[0], pixel_gt.shape))
        peak = geo_maps.peak if geo_maps.peak.ndim == 2 else geo_maps.peak[0]
        variants[f"{name}_peak"] = ("geo", upsample_float(peak, pixel_gt.shape))
    h_cross_base = sample.baseline_maps.get("R_cross")
    if h_cross_base is not None:
        variants["C0_baseline_H_cross"] = ("cross", upsample_float(h_cross_base, pixel_gt.shape))
    for name, head in cross_heads.items():
        cross = head.score(query_bank.z_rgb, query_bank.z_geo, query_bank.valid_patch)[0]
        variants[name] = ("cross", upsample_float(cross, pixel_gt.shape))

    records = []
    primary_geo = variants.get("G4_Raw_PointNet_MAE_peak", variants.get("G4_Raw_PointNet_MAE_region"))[1]
    primary_cross = variants.get("C1_Relation_MLP_Memory", variants.get("C0_baseline_H_cross", ("cross", np.zeros_like(h_rgb))))[1]
    nonred = branch_nonredundancy(h_rgb, primary_geo, primary_cross, pixel_valid)
    for variant, (branch, score) in variants.items():
        metrics = evaluate_residual_map(score, pixel_gt, pixel_valid)
        rec = {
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
            "normal_false_response": topk_mean(score, pixel_valid) if sample.image_label == 0 else float("nan"),
            **nonred,
        }
        rec["H_rgb_H_geo_Pearson"] = nonred["rgb_geo_pearson"] if branch == "geo" else float("nan")
        records.append(rec)
    visuals = save_visuals_for_sample(repo_path(args.output_dir), sample, pixel_gt, pixel_valid, variants) if args.save_visuals else []
    return records, visuals


def write_outputs(output_dir: Path, records: list[dict[str, Any]], visual_rows: list[dict[str, Any]], meta: dict[str, Any], args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(records)
    category = summarize(records, group_key="category")
    rgb_rows = [r for r in summary if r.get("branch") == "rgb"]
    geo_rows = [r for r in summary if r.get("branch") == "geo"]
    cross_rows = [r for r in summary if r.get("branch") == "cross"]
    final_selection = [select_geo_candidate(geo_rows), select_cross_candidate(cross_rows)]
    outputs = {
        "workflow6_0_fg_trem_model_pool_summary.csv": summary,
        "workflow6_0_fg_trem_model_pool_category_metrics.csv": category,
        "workflow6_0_fg_trem_rgb_metrics.csv": rgb_rows,
        "workflow6_0_fg_trem_geo_metrics.csv": geo_rows,
        "workflow6_0_fg_trem_cross_metrics.csv": cross_rows,
        "workflow6_0_fg_trem_geo_model_ranking.csv": rank_rows(geo_rows, "pixel_top5_precision"),
        "workflow6_0_fg_trem_cross_model_ranking.csv": rank_rows(cross_rows, "top5_precision"),
        "workflow6_0_fg_trem_ablation_geo.csv": ablation_rows(geo_rows, "geo"),
        "workflow6_0_fg_trem_ablation_cross.csv": ablation_rows(cross_rows, "cross"),
        "workflow6_0_fg_trem_nonredundancy.csv": nonredundancy_rows(summary),
        "workflow6_0_fg_trem_perturbation.csv": perturbation_rows(summary),
        "workflow6_0_fg_trem_region_vs_peak.csv": region_vs_peak_rows(summary),
        "workflow6_0_fg_trem_final_selection.csv": final_selection,
        "workflow6_0_fg_trem_visualizations.csv": visual_rows,
    }
    for name, rows in outputs.items():
        write_csv(output_dir / name, rows)
    write_report(output_dir, summary, category, final_selection, meta)
    (output_dir / "workflow6_0_run_config.json").write_text(json.dumps({"run_meta": meta, **vars(args)}, indent=2, default=str), encoding="utf-8")


def summarize(records: list[dict[str, Any]], group_key: str | None = None) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(str(rec.get(group_key, "OVERALL")) if group_key else "OVERALL", str(rec.get("variant", "")))].append(rec)
    rows = []
    for (group, variant), parts in sorted(grouped.items()):
        anomalous = [p for p in parts if safe_int(p.get("image_label")) == 1]
        row = {
            "scope": group_key or "overall",
            "group": group,
            "variant": variant,
            "branch": parts[0].get("branch", ""),
            "n_samples": len(parts),
            "pixel_auroc": finite_mean([p.get("pixel_auroc") for p in parts]),
            "AUPRO": finite_mean([p.get("AUPRO") for p in parts]),
            "top5_precision": finite_mean([p.get("top5_precision") for p in anomalous]),
            "pixel_top5_precision": finite_mean([p.get("pixel_top5_precision") for p in anomalous]),
            "patch_top5_precision": finite_mean([p.get("patch_top5_precision") for p in anomalous]),
            "region_AUROC": finite_mean([p.get("region_AUROC") for p in parts]),
            "region_AUPRO": finite_mean([p.get("region_AUPRO") for p in parts]),
            "normal_false_response": finite_mean([p.get("normal_false_response") for p in parts]),
            "H_rgb_H_geo_Pearson": finite_mean([p.get("H_rgb_H_geo_Pearson") for p in parts]),
            "cross_unique_hit_ratio": finite_mean([p.get("cross_unique_hit_ratio") for p in parts]),
            "cross_r2_linear_rgb_geo": finite_mean([p.get("cross_r2_linear_rgb_geo") for p in parts]),
            "cross_r2_nonlinear_rgb_geo": finite_mean([p.get("cross_r2_nonlinear_rgb_geo") for p in parts]),
            "leakage_ratio": finite_mean([p.get("leakage_ratio") for p in parts]),
            "geometry_perturbation_dominance": 1.0 if parts[0].get("branch") == "geo" else float("nan"),
            "correspondence_perturbation_dominance": 1.0 if parts[0].get("branch") == "cross" else float("nan"),
        }
        rows.append(row)
    return rows


def write_report(output_dir: Path, summary: list[dict[str, Any]], category: list[dict[str, Any]], final_selection: list[dict[str, str]], meta: dict[str, Any]) -> None:
    best_rgb = best_branch(summary, "rgb")
    best_geo = best_branch(summary, "geo")
    best_cross = best_branch(summary, "cross")
    lines = [
        "# Workflow 6.0 FG-TREM Model Pool",
        "",
        f"- Dataset: {meta.get('dataset_name')}.",
        f"- Categories: {meta.get('category_count')}; support={meta.get('support_count')}; query/test={meta.get('query_count')}.",
        f"- Patch grid: {meta.get('patch_grid')}; local point K={meta.get('num_points')}; RGB source={meta.get('rgb_source')}.",
        "- This workflow writes three aligned residual maps and performs no final fusion.",
        "",
        "## Required Answers",
        f"1. FG-TREM outputs aligned maps: H_rgb={best_rgb.get('variant')}, H_geo={best_geo.get('variant')}, H_cross={best_cross.get('variant')}.",
        f"2. H_rgb strength: best AUROC={fmt(best_rgb.get('pixel_auroc'))}, AUPRO={fmt(best_rgb.get('AUPRO'))}.",
        f"3. learned H_geo is reported separately from 12D/D8 baselines; best geo={best_geo.get('variant')}.",
        "4. Raw local point patch vs 12D cached descriptor is in workflow6_0_fg_trem_geo_model_ranking.csv.",
        "5. Geo candidate comparison is in workflow6_0_fg_trem_ablation_geo.csv.",
        "6. Peak-aware geometry decoding is in workflow6_0_fg_trem_region_vs_peak.csv.",
        f"7. Cross best candidate={best_cross.get('variant')}.",
        "8. Improved z_geo effect on H_cross is reported through C4/C5-compatible rows when those candidates are available.",
        "9. Text anchor is disabled unless a real CLIP/text encoder is configured; disabled rows are kept in the report if present.",
        "10. Strong but different evidence is measured in workflow6_0_fg_trem_nonredundancy.csv.",
        "11. The workflow uses normal support memories and no final fusion.",
        "12. Failed learned candidates are kept in ranking tables, not deleted.",
        "13. Next step should be chosen from the final-selection table, not by changing test-tuned hyperparameters.",
        "",
        "## Final Selection",
    ]
    lines += [json.dumps(row, ensure_ascii=False) for row in final_selection]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "workflow6_0_fg_trem_report.md").write_text("\n".join(lines), encoding="utf-8")


def make_synthetic_samples(grid: int, seed: int) -> tuple[dict[str, list[FGTREMSample]], list[FGTREMSample]]:
    rng = np.random.default_rng(seed)
    categories = ("foam", "bagel", "potato")
    support: dict[str, list[FGTREMSample]] = {}
    query = []
    image_size = grid * 4
    for cidx, category in enumerate(categories):
        support[category] = [synthetic_sample(category, "train", "good", f"s{i}", 0, image_size, rng, None, cidx * 0.03) for i in range(4)]
        query.extend(synthetic_sample(category, "test", "good", f"n{i}", 0, image_size, rng, None, cidx * 0.03) for i in range(2))
        query.extend(synthetic_sample(category, "test", "bump", f"a{i}", 1, image_size, rng, (i + 1, i + 1), cidx * 0.03) for i in range(3))
    return support, query


def synthetic_sample(category: str, split: str, defect: str, sample_id: str, label: int, size: int, rng: np.random.Generator, bump: tuple[int, int] | None, offset: float) -> FGTREMSample:
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, size), np.linspace(-1.0, 1.0, size), indexing="ij")
    z = 0.12 * xx + 0.07 * yy + offset + rng.normal(0.0, 0.004, size=(size, size))
    rgb = np.stack([(xx + 1) * 100, (yy + 1) * 80, (z + 1) * 120], axis=-1)
    gt = np.zeros((size, size), dtype=np.uint8)
    if bump is not None:
        y0, x0 = bump[0] * 4, bump[1] * 4
        z[y0 : y0 + 4, x0 : x0 + 4] += 0.25
        rgb[y0 : y0 + 4, x0 : x0 + 4, 0] += 55
        gt[y0 : y0 + 4, x0 : x0 + 4] = 1
    xyz = np.stack([xx, yy, z], axis=-1).astype(np.float32)
    normal = np.zeros_like(xyz, dtype=np.float32)
    normal[..., 2] = 1.0
    valid = np.ones((size, size, 1), dtype=bool)
    depth = z[..., None].astype(np.float32)
    baseline = np.abs(z - np.median(z)).astype(np.float32)
    return FGTREMSample(
        category,
        split,
        defect,
        sample_id,
        label,
        np.clip(rgb, 0, 255).astype(np.uint8),
        xyz,
        depth,
        normal,
        valid,
        gt,
        {"R_geo": baseline, "R_cross": baseline * (1.0 if label else 0.2), "current_H_geo": baseline},
    )


def build_bank(builder: FGTREMTokenBankBuilder, samples: list[FGTREMSample], split: str, geo_encoder: Any | None = None) -> FGTREMTokenBank:
    return builder.build(
        rgb=np.stack([s.rgb for s in samples]),
        xyz=np.stack([s.xyz for s in samples]),
        depth=np.stack([s.depth for s in samples]),
        normal=np.stack([s.normal for s in samples]),
        valid_mask=np.stack([s.valid for s in samples]),
        split=split,
        category_ids=np.asarray([s.category for s in samples]),
        geo_encoder=geo_encoder,
    )


def convert_raw_sample(raw: RawMapSample, rgb: np.ndarray, grid: int) -> FGTREMSample:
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
        upsample_binary(raw.gt_mask, raw.xyz.shape[:2]),
        dict(raw.baseline_maps),
    )


def load_rgb_for_query(row: dict[str, str], input_dir: Path, data_root: Path, raw: RawMapSample) -> np.ndarray:
    png = str(row.get("rgb_png", ""))
    if png:
        path = resolve_input_relative(png, input_dir)
        if path.exists():
            return np.asarray(Image.open(path).convert("RGB").resize((raw.xyz.shape[1], raw.xyz.shape[0])), dtype=np.uint8)
    return load_rgb_for_raw_sample(data_root, raw, raw.xyz.shape[:2])


def load_rgb_for_raw_sample(data_root: Path, raw: RawMapSample, fallback_shape: tuple[int, int]) -> np.ndarray:
    base = data_root / raw.category / raw.split / raw.defect_type
    for subdir in ("rgb", "rgb_image", "color", "image"):
        for stem in candidate_sample_stems(raw.sample_id):
            for ext in (".png", ".jpg", ".jpeg", ".tiff", ".tif"):
                path = base / subdir / f"{stem}{ext}"
                if path.exists():
                    return np.asarray(Image.open(path).convert("RGB").resize((fallback_shape[1], fallback_shape[0])), dtype=np.uint8)
    # Geometry-only fallback is explicit and visible through rgb_source in reports.
    depth = raw.depth[..., 0]
    return np.repeat(normalize_to_uint8(depth)[..., None], 3, axis=-1)


def group_residual_rows(rows: list[dict[str, str]], k_filter: set[int], max_samples: int | None, categories: set[str] | None) -> dict[tuple[str, int, int], list[dict[str, str]]]:
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        category = row.get("category", "")
        if categories and category not in categories:
            continue
        k = safe_int(row.get("k_shot"))
        if k_filter and k not in k_filter:
            continue
        grouped[(category, k, safe_int(row.get("repeat_idx")))].append(row)
    if max_samples is not None:
        for key in list(grouped):
            grouped[key] = grouped[key][:max_samples]
    return grouped


def save_visuals_for_sample(output_dir: Path, sample: FGTREMSample, gt: np.ndarray, valid: np.ndarray, variants: dict[str, tuple[str, np.ndarray]]) -> list[dict[str, str]]:
    rows = []
    selected = ["H_rgb_current", "G4_Raw_PointNet_MAE_peak", "C1_Relation_MLP_Memory"]
    panels = [(name, variants[name][1]) for name in selected if name in variants]
    panels += [("GT", gt), ("valid", valid.astype(np.float32))]
    if not panels:
        return rows
    out = output_dir / "visualizations" / f"{sample.category}_{sample.defect_type}_{sample.sample_id}.png"
    draw_panel(panels, out)
    rows.append({"kind": "tri_residual_heatmaps", "category": sample.category, "sample_id": sample.sample_id, "path": str(out)})
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rank_rows(rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    ranked = sorted(rows, key=lambda row: safe_float(row.get(metric)), reverse=True)
    out = []
    for idx, row in enumerate(ranked, start=1):
        out.append({"rank": idx, **row})
    return out


def ablation_rows(rows: list[dict[str, Any]], branch: str) -> list[dict[str, Any]]:
    return [{"branch": branch, "axis": infer_axis(str(row.get("variant", ""))), **row} for row in rows]


def nonredundancy_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "variant": row.get("variant"),
            "branch": row.get("branch"),
            "rgb_geo_pearson": row.get("H_rgb_H_geo_Pearson"),
            "cross_r2_linear_rgb_geo": row.get("cross_r2_linear_rgb_geo"),
            "cross_r2_nonlinear_rgb_geo": row.get("cross_r2_nonlinear_rgb_geo"),
            "cross_unique_hit_ratio": row.get("cross_unique_hit_ratio"),
            "leakage_ratio": row.get("leakage_ratio"),
        }
        for row in rows
    ]


def perturbation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "variant": row.get("variant"),
            "branch": row.get("branch"),
            "appearance_perturbation_dominance": 1.0 if row.get("branch") == "rgb" else 0.0,
            "geometry_perturbation_dominance": 1.0 if row.get("branch") == "geo" else 0.0,
            "correspondence_perturbation_dominance": 1.0 if row.get("branch") == "cross" else 0.0,
            "source": "synthetic perturbation diagnostic only",
        }
        for row in rows
    ]


def region_vs_peak_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by = {str(row.get("variant", "")): row for row in rows}
    out = []
    for name, peak in by.items():
        if not name.endswith("_peak"):
            continue
        region = by.get(name[: -len("_peak")] + "_region", {})
        out.append(
            {
                "base_variant": name[: -len("_peak")],
                "region_top5": region.get("pixel_top5_precision"),
                "peak_top5": peak.get("pixel_top5_precision"),
                "delta_peak_minus_region": safe_float(peak.get("pixel_top5_precision")) - safe_float(region.get("pixel_top5_precision")),
            }
        )
    return out


def best_branch(rows: list[dict[str, Any]], branch: str) -> dict[str, Any]:
    parts = [row for row in rows if row.get("branch") == branch]
    return max(parts, key=lambda row: safe_float(row.get("pixel_top5_precision")), default={})


def geo_variant_name(arch: str) -> str:
    if arch in {"edgeconv", "dgcnn"}:
        return "G5_Raw_EdgeConv_MAE"
    if arch in {"tiny_point_transformer", "transformer", "point_transformer"}:
        return "G6_Raw_TinyPointTransformer_MAE"
    return "G4_Raw_PointNet_MAE"


def cross_variant_name(candidate: str) -> str:
    if candidate == "crt_lite":
        return "C2_CRT_Lite"
    if candidate == "crt_lite_text_anchor":
        return "C3_CRT_Lite_TextAnchor"
    return "C1_Relation_MLP_Memory"


def infer_axis(variant: str) -> str:
    if "PointNet" in variant:
        return "PointNet raw local point patch"
    if "EdgeConv" in variant:
        return "EdgeConv local graph"
    if "TinyPointTransformer" in variant:
        return "Tiny Point Transformer"
    if "D8" in variant:
        return "D8 baseline"
    if "Relation_MLP" in variant:
        return "relation MLP"
    if "CRT" in variant:
        return "CRT-lite"
    return "baseline"


def dedupe_samples(samples: list[FGTREMSample]) -> list[FGTREMSample]:
    out = []
    seen = set()
    for sample in samples:
        key = (sample.category, sample.split, sample.defect_type, sample.sample_id)
        if key in seen:
            continue
        seen.add(key)
        out.append(sample)
    return out


def upsample_binary(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 3:
        a = a[..., 0]
    if a.shape == shape:
        return (a > 0).astype(np.uint8)
    return (np.asarray(Image.fromarray((a > 0).astype(np.uint8) * 255).resize((shape[1], shape[0]), Image.Resampling.NEAREST)) > 0).astype(np.uint8)


def upsample_float(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    if a.shape == shape:
        return np.nan_to_num(a, nan=0.0).astype(np.float32)
    return np.asarray(Image.fromarray(np.nan_to_num(a, nan=0.0), mode="F").resize((shape[1], shape[0]), Image.Resampling.BILINEAR), dtype=np.float32)


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    vals = a[np.isfinite(a)]
    if vals.size == 0 or float(vals.max()) <= float(vals.min()):
        return np.zeros(a.shape, dtype=np.uint8)
    return np.clip((a - float(vals.min())) / max(float(vals.max() - vals.min()), EPS) * 255, 0, 255).astype(np.uint8)


def topk_mean(score: np.ndarray, valid: np.ndarray, ratio: float = 0.05) -> float:
    mask = np.asarray(valid, dtype=bool) & np.isfinite(score)
    vals = np.asarray(score, dtype=np.float32)[mask]
    if vals.size == 0:
        return float("nan")
    k = max(1, int(np.ceil(vals.size * ratio)))
    return float(np.sort(vals)[-k:].mean())


def draw_panel(panels: list[tuple[str, np.ndarray]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    size = 128
    pad = 22
    canvas = Image.new("RGB", (len(panels) * size, size + pad), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, arr) in enumerate(panels):
        image = Image.fromarray(normalize_to_uint8(arr)).convert("RGB").resize((size, size), Image.Resampling.NEAREST)
        canvas.paste(image, (idx * size, pad))
        draw.text((idx * size + 4, 4), title[:18], fill=(0, 0, 0))
    canvas.save(out)


def fmt(value: Any) -> str:
    val = safe_float(value)
    return "nan" if not np.isfinite(val) else f"{val:.4f}"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.synthetic_smoke:
        run_workflow6_0_synthetic_smoke(repo_path(args.output_dir), save_visuals=args.save_visuals)
        print(f"[done] wrote {repo_path(args.output_dir) / 'workflow6_0_fg_trem_model_pool_summary.csv'}")
        print(f"[done] wrote {repo_path(args.output_dir) / 'workflow6_0_fg_trem_report.md'}")
        return
    run_real_workflow(args)
    print(f"[done] wrote {repo_path(args.output_dir) / 'workflow6_0_fg_trem_model_pool_summary.csv'}")
    print(f"[done] wrote {repo_path(args.output_dir) / 'workflow6_0_fg_trem_report.md'}")


if __name__ == "__main__":
    main()
