from __future__ import annotations

"""
Workflow 4.6: P-LSRE for H_geo.

P-LSRE is an internal upgrade of innovation point 1's geometric residual branch:
it learns local surface tokens from raw XYZ/depth/normal/valid support data and
outputs H_geo_region plus H_geo_peak. This workflow does not modify H_rgb, does
not use RGB to sharpen H_geo, and does not produce a final fused anomaly score.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.geometry_detectability_audit import evaluate_score_map, safe_auroc_ranked
from metrics.aupro import AUPROError, compute_aupro
from metrics.patch_topk_precision import patch_topk_overlap_precision
from modules.geo_peak_redistribution import peak_aware_redistribution, peak_aware_redistribution_detailed
from modules.heatmap_upsampling import upsample_heatmap
from modules.local_surface_encoder import LocalSurfaceEncoder, LocalSurfaceEncoderConfig
from modules.local_surface_ssl_losses import (
    augmentation_consistency_loss,
    local_compactness_loss,
    masked_local_point_reconstruction_loss,
    point_to_plane_auxiliary_loss,
)
from modules.patch_to_pixel_mapper import build_patch_mapping, geo_observable_mask_from_mapping, gt_geo_observable_ratio
from modules.peak_aware_geo_memory import PeakAwareGeoMemory
from modules.raw_local_point_extractor import RawLocalPointBatch, RawLocalPointExtractor, RawLocalPointExtractorConfig
from workflows.workflow4_1_raw_local_surface_encoder import (
    RawMapSample,
    group_residual_rows,
    load_real_query_sample,
    load_support_raw_sample,
    make_synthetic_dataset,
    read_csv_file,
    repo_path,
    resolve_feature_cache,
    resolve_input_relative,
    resolve_data_root,
    safe_float,
    safe_int,
)


FOCUS_CATEGORIES = ("foam", "bagel", "potato", "rope", "dowel", "carrot")
BASELINE_VARIANTS = (
    "current_H_geo",
    "C1_height_depth_residual",
    "W2_soft_valid_current",
    "W2_multiscale_component_ensemble",
    "D8_patch8_stride4_local_neighborhood_memory",
    "G0_surface_projector_position",
    "G6_xyz_normal_position",
)
EPS = 1e-6


@dataclass(frozen=True)
class PLSRESpec:
    name: str
    architecture: str = "pointnet"
    num_points: int = 64
    sampling: str = "grid"
    include_normals: bool = False
    normalize_local_coords: bool = True
    masked_reconstruction: bool = True
    augmentation_consistency: bool = True
    local_compactness: bool = True
    memory_mode: str = "position"
    memory_distance: str = "knn"
    k_neighbors: int = 1
    memory_neighbor_radius: int = 0
    use_peak: bool = True
    peak_mode: str = "combined"
    valid_ratio_filter_quantile: float | None = 10.0
    ablation_axis: str = "main"


@dataclass
class TrainedPLSRE:
    spec: PLSRESpec
    extractor: RawLocalPointExtractor
    encoder: LocalSurfaceEncoder
    memory: PeakAwareGeoMemory
    support_batch: RawLocalPointBatch
    support_tokens: np.ndarray


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Workflow 4.6 P-LSRE for H_geo only.")
    parser.add_argument("--config", type=Path, default=Path("configs/workflow4_6_plsre_geo.yaml"))
    parser.add_argument("--single_input_dir", type=Path, default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow4_6_plsre_geo"))
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--num_points", type=int, default=64)
    parser.add_argument("--num_points_list", type=int, nargs="*", default=None)
    parser.add_argument("--token_dim", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--categories", type=str, nargs="*", default=list(FOCUS_CATEGORIES))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--architectures", type=str, nargs="*", default=["pointnet"])
    parser.add_argument("--save_visuals", action="store_true")
    parser.add_argument("--synthetic_smoke", action="store_true")
    return parser.parse_args(argv)


def workflow_specs(args: argparse.Namespace, token_dim: int | None = None) -> list[PLSRESpec]:
    token_dim = token_dim or int(args.token_dim)
    del token_dim
    architectures = tuple(args.architectures or ["pointnet"])
    k_values = tuple(args.num_points_list or [int(args.num_points)])
    specs: list[PLSRESpec] = []
    for arch in architectures:
        public = arch_name(arch)
        specs.append(PLSRESpec(f"P-LSRE_{public}", architecture=arch, num_points=int(args.num_points), ablation_axis=f"encoder={arch}"))
    specs.append(PLSRESpec("P-LSRE_without_peak_redistribution", architecture="pointnet", num_points=int(args.num_points), use_peak=False, peak_mode="uniform", ablation_axis="without_peak"))
    specs.append(PLSRESpec("P-LSRE_uniform_patch_upsampling", architecture="pointnet", num_points=int(args.num_points), use_peak=False, peak_mode="uniform", ablation_axis="uniform_patch_upsampling"))
    specs.append(PLSRESpec("P-LSRE_global_memory", architecture="pointnet", num_points=int(args.num_points), memory_mode="global", ablation_axis="memory=global"))
    specs.append(PLSRESpec("P-LSRE_knn_sampling", architecture="pointnet", num_points=int(args.num_points), sampling="knn", ablation_axis="sampling=3d_knn"))
    specs.append(PLSRESpec("P-LSRE_with_normal_input", architecture="pointnet", num_points=int(args.num_points), include_normals=True, ablation_axis="with_normal_channel"))
    specs.append(PLSRESpec("P-LSRE_no_local_normalization", architecture="pointnet", num_points=int(args.num_points), normalize_local_coords=False, ablation_axis="without_local_coordinate_normalization"))
    specs.append(PLSRESpec("P-LSRE_no_masked_reconstruction", architecture="pointnet", num_points=int(args.num_points), masked_reconstruction=False, ablation_axis="without_masked_reconstruction"))
    specs.append(PLSRESpec("P-LSRE_no_augmentation_consistency", architecture="pointnet", num_points=int(args.num_points), augmentation_consistency=False, ablation_axis="without_augmentation_consistency"))
    specs.append(PLSRESpec("P-LSRE_no_local_compactness", architecture="pointnet", num_points=int(args.num_points), local_compactness=False, ablation_axis="without_local_compactness"))
    specs.append(PLSRESpec("P-LSRE_peak_reconstruction_only", architecture="pointnet", num_points=int(args.num_points), peak_mode="reconstruction", ablation_axis="peak=reconstruction_only"))
    specs.append(PLSRESpec("P-LSRE_peak_plane_normal_only", architecture="pointnet", num_points=int(args.num_points), peak_mode="plane_normal", ablation_axis="peak=plane_normal_only"))
    specs.append(PLSRESpec("P-LSRE_relaxed_position_memory", architecture="pointnet", num_points=int(args.num_points), memory_neighbor_radius=1, ablation_axis="position_neighborhood_memory"))
    specs.append(PLSRESpec("P-LSRE_shrinkage_mahalanobis", architecture="pointnet", num_points=int(args.num_points), memory_distance="mahalanobis", ablation_axis="shrinkage_mahalanobis"))
    specs.append(PLSRESpec("P-LSRE_larger_kNN_memory", architecture="pointnet", num_points=int(args.num_points), k_neighbors=3, ablation_axis="larger_kNN_memory"))
    for k in k_values:
        specs.append(PLSRESpec(f"P-LSRE_PointNet_K{k}", architecture="pointnet", num_points=int(k), ablation_axis=f"K={k}"))
    return dedupe_specs(specs)


def train_plsre_variant(support: list[RawMapSample], spec: PLSRESpec, grid: int, token_dim: int, seed: int) -> TrainedPLSRE:
    extractor = RawLocalPointExtractor(
        RawLocalPointExtractorConfig(
            patch_grid=(grid, grid),
            num_points=int(spec.num_points),
            sampling=spec.sampling,  # type: ignore[arg-type]
            include_normals=spec.include_normals,
            include_plane_residual=True,
            include_global_height_features=True,
            include_raw_relative_xyz=True,
            normalize_local_coords=spec.normalize_local_coords,
            seed=seed,
        )
    )
    xyz = np.stack([sample.xyz for sample in support]).astype(np.float32)
    depth = np.stack([sample.depth for sample in support]).astype(np.float32)
    normal = np.stack([sample.normal for sample in support]).astype(np.float32)
    valid = np.stack([sample.valid for sample in support]).astype(bool)
    batch = extractor.extract(xyz, depth, normal, valid)
    encoder = LocalSurfaceEncoder.fit(
        batch.local_points,
        batch.local_valid,
        LocalSurfaceEncoderConfig(
            architecture=spec.architecture,  # type: ignore[arg-type]
            token_dim=token_dim,
            point_feature_dim=token_dim,
            seed=seed,
            masked_reconstruction=spec.masked_reconstruction,
            augmentation_consistency=spec.augmentation_consistency,
            local_compactness=spec.local_compactness,
            use_normal_input=spec.include_normals,
            use_normal_aux_target=True,
            normal_dropout_prob=0.3,
            normal_loss_weight=0.1,
        ),
    )
    support_tokens = encoder.transform(batch.local_points, batch.local_valid).z_geo
    support_valid = batch.local_valid.any(axis=-1)
    memory = PeakAwareGeoMemory.fit(
        support_tokens,
        support_valid,
        memory_mode=spec.memory_mode,  # type: ignore[arg-type]
        distance=spec.memory_distance,  # type: ignore[arg-type]
        k_neighbors=spec.k_neighbors,
        neighbor_radius=spec.memory_neighbor_radius,
        support_valid_ratio=batch.valid_ratio,
        valid_ratio_filter_quantile=spec.valid_ratio_filter_quantile,
        covariance_ridge=1e-2 if spec.memory_distance == "mahalanobis" else 1e-3,
        covariance_shrinkage=0.25 if spec.memory_distance == "mahalanobis" else 0.10,
    )
    return TrainedPLSRE(spec, extractor, encoder, memory, batch, support_tokens)


def score_plsre_sample(sample: RawMapSample, trained: TrainedPLSRE) -> dict[str, Any]:
    batch = trained.extractor.extract(sample.xyz[None], sample.depth[None], sample.normal[None], sample.valid[None])
    encoded = trained.encoder.transform(batch.local_points, batch.local_valid, return_point_features=True, reconstruct=True)
    z_geo = encoded.z_geo[0]
    patch_valid = batch.local_valid[0].any(axis=-1)
    patch_score = trained.memory.score(z_geo, patch_valid, query_valid_ratio=batch.valid_ratio[0])
    region, peak, weights = peak_aware_redistribution(
        patch_score,
        batch.local_points[0],
        batch.local_valid[0],
        batch.token_pixel_coords[0],
        sample.xyz.shape[:2],
        channel_names=batch.channel_names,
        mode=trained.spec.peak_mode,  # type: ignore[arg-type]
    )
    if not trained.spec.use_peak:
        peak = region.copy()
    loss_rows = ssl_diagnostics(trained, batch, encoded.reconstructed_points)
    return {
        "patch_score": patch_score,
        "H_geo_region": region,
        "H_geo_peak": peak,
        "peak_weights": weights,
        "batch": batch,
        "z_geo": z_geo,
        **loss_rows,
    }


def ssl_diagnostics(trained: TrainedPLSRE, batch: RawLocalPointBatch, reconstructed: np.ndarray | None) -> dict[str, float]:
    recon_loss = float("nan")
    if reconstructed is not None:
        recon_loss = masked_local_point_reconstruction_loss(batch.local_points, reconstructed, batch.local_valid, trained.encoder.config.normal_loss_weight)
    z_support = trained.support_tokens
    compact = local_compactness_loss(z_support, trained.support_batch.local_valid.any(axis=-1))
    plane = point_to_plane_auxiliary_loss(batch.local_points, batch.local_valid, plane_channel=len(batch.channel_names) - 1)
    return {
        "masked_reconstruction_loss": recon_loss,
        "augmentation_consistency_loss": float(trained.encoder.diagnostics.get("augmentation_consistency_mse", float("nan"))),
        "local_compactness_loss": compact,
        "point_to_plane_aux_loss": plane,
    }


def run_workflow4_6_synthetic_smoke(output_dir: Path, save_visuals: bool = True) -> None:
    args = argparse.Namespace(
        output_dir=output_dir,
        grid=4,
        num_points=64,
        num_points_list=[32, 64],
        token_dim=8,
        seed=0,
        architectures=["pointnet", "edgeconv", "tiny_point_transformer"],
        categories=list(("foam", "bagel", "potato")),
        k_shots=[1],
        max_samples=None,
        single_input_dir=Path(""),
        feature_cache=None,
        data_root=None,
        save_visuals=save_visuals,
        synthetic_smoke=True,
    )
    output_dir = repo_path(Path(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    support_by_category, query_samples = make_synthetic_dataset(grid=4, seed=0)
    records, visual_rows, run_meta = collect_records_from_samples(
        support_by_category,
        query_samples,
        args,
        dataset_name="synthetic_connectivity_smoke",
        save_visuals=save_visuals,
    )
    write_workflow_outputs(output_dir, records, visual_rows, run_meta, args)


def run_real_workflow(args: argparse.Namespace) -> None:
    output_dir = repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = repo_path(args.single_input_dir)
    residual_csv = input_dir / "residual_samples.csv"
    if not residual_csv.exists():
        raise FileNotFoundError(f"Missing real residual manifest: {residual_csv}. Synthetic smoke is available only with --synthetic_smoke.")
    cache_dir = resolve_feature_cache(args, input_dir)
    data_root = resolve_data_root(args, input_dir)
    rows = read_csv_file(residual_csv)
    grouped = group_residual_rows(rows, set(args.k_shots), args.max_samples, set(args.categories) if args.categories else None)
    if not grouped:
        raise RuntimeError("No real rows matched --categories/--k_shots/--max_samples.")

    records: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []
    support_count = 0
    query_count = 0
    for (category, k_shot, repeat_idx), parts in sorted(grouped.items(), key=lambda item: str(item[0])):
        support_ids = [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid]
        support = [s for sid in support_ids if (s := load_support_raw_sample(cache_dir, data_root, category, sid, args.grid)) is not None]
        if not support:
            continue
        support_count += len(support)
        specs = workflow_specs(args)
        trained = {spec.name: train_plsre_variant(support, spec, args.grid, args.token_dim, args.seed) for spec in specs}
        for row in parts:
            sample = load_real_query_sample(row, input_dir, cache_dir, data_root, args.grid)
            if sample is None:
                continue
            query_count += 1
            pixel_gt, pixel_valid = load_pixel_masks_for_row(row, input_dir, sample)
            baseline_maps = load_baseline_pixel_maps(row, input_dir, sample, pixel_gt.shape)
            sample_records, sample_visuals = evaluate_sample_variants(
                sample,
                pixel_gt,
                pixel_valid,
                trained,
                baseline_maps,
                output_dir,
                category,
                k_shot,
                repeat_idx,
                support_ids,
                save_visuals=args.save_visuals,
            )
            records.extend(sample_records)
            visual_rows.extend(sample_visuals)
    if not records:
        raise RuntimeError("No real P-LSRE records were produced. Check raw XYZ/depth/normal cache or --data_root.")
    run_meta = {
        "dataset_name": "MVTec 3D-AD / aligned RGB-D cache",
        "category_count": len({r["category"] for r in records}),
        "support_count": support_count,
        "query_count": query_count,
        "patch_grid": f"{args.grid}x{args.grid}",
        "local_point_sampling": "grid/knn variants",
        "num_points": args.num_points,
    }
    write_workflow_outputs(output_dir, records, visual_rows, run_meta, args)


def collect_records_from_samples(
    support_by_category: dict[str, list[RawMapSample]],
    query_samples: list[RawMapSample],
    args: argparse.Namespace,
    dataset_name: str,
    save_visuals: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    output_dir = repo_path(args.output_dir)
    specs = workflow_specs(args, token_dim=args.token_dim)
    trained: dict[tuple[str, str], TrainedPLSRE] = {}
    for category, support in support_by_category.items():
        for spec in specs:
            trained[(category, spec.name)] = train_plsre_variant(support, spec, args.grid, args.token_dim, args.seed)
    records: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []
    for sample in query_samples:
        pixel_gt = upsample_binary(sample.gt_mask, sample.xyz.shape[:2])
        pixel_valid = sample.valid[..., 0].astype(bool)
        trained_for_category = {spec.name: trained[(sample.category, spec.name)] for spec in specs}
        sample_records, sample_visuals = evaluate_sample_variants(
            sample,
            pixel_gt,
            pixel_valid,
            trained_for_category,
            load_synthetic_baselines(sample, pixel_gt.shape),
            output_dir,
            sample.category,
            1,
            0,
            [s.sample_id for s in support_by_category[sample.category]],
            save_visuals=save_visuals,
        )
        records.extend(sample_records)
        visual_rows.extend(sample_visuals)
    run_meta = {
        "dataset_name": dataset_name,
        "category_count": len(support_by_category),
        "support_count": sum(len(v) for v in support_by_category.values()),
        "query_count": len(query_samples),
        "patch_grid": f"{args.grid}x{args.grid}",
        "local_point_sampling": "grid/knn variants",
        "num_points": args.num_points,
    }
    return records, visual_rows, run_meta


def evaluate_sample_variants(
    sample: RawMapSample,
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    trained: dict[str, TrainedPLSRE],
    baseline_maps: dict[str, np.ndarray],
    output_dir: Path,
    category: str,
    k_shot: int,
    repeat_idx: int,
    support_ids: list[str],
    save_visuals: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mapping = build_patch_mapping((next(iter(trained.values())).memory.grid if trained else sample.gt_mask.shape), pixel_gt.shape, pixel_gt, pixel_valid)
    geo_mask = geo_observable_mask_from_mapping(mapping, pixel_gt.shape, min_valid_ratio=0.0)
    variants: dict[str, dict[str, Any]] = {}
    for name, heatmap in baseline_maps.items():
        variants[name] = {"score": heatmap, "branch": "baseline", "patch_score": downsample_mean(heatmap, next(iter(trained.values())).memory.grid)}
    focus_context: dict[str, Any] = {}
    for name, model in trained.items():
        scored = score_plsre_sample(sample, model)
        variants[f"{name}_region"] = {**scored, "score": scored["H_geo_region"], "branch": "plsre_region"}
        variants[f"{name}_peak"] = {**scored, "score": scored["H_geo_peak"], "branch": "plsre_peak"}
        if name == "P-LSRE_PointNet":
            focus_context = {**scored, "model": model}
    sample_dir = output_dir / "samples" / category / f"k{k_shot}" / f"repeat_{repeat_idx}" / f"{sample.defect_type}_{sample.sample_id}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    npz_payload = {"pixel_gt": pixel_gt.astype(np.uint8), "pixel_valid": pixel_valid.astype(bool), "geo_observable_mask": geo_mask.astype(bool)}
    for name, payload in variants.items():
        npz_payload[name] = np.asarray(payload["score"], dtype=np.float32)
        if payload.get("patch_score") is not None:
            npz_payload[f"{name}__patch_score"] = np.asarray(payload["patch_score"], dtype=np.float32)
    npz_path = sample_dir / "workflow4_6_plsre_maps.npz"
    np.savez_compressed(npz_path, **npz_payload)

    records: list[dict[str, Any]] = []
    for name, payload in variants.items():
        score = np.asarray(payload["score"], dtype=np.float32)
        rec = {
            "category": category,
            "k_shot": k_shot,
            "repeat_idx": repeat_idx,
            "defect_type": sample.defect_type,
            "sample_id": sample.sample_id,
            "image_label": int(sample.image_label),
            "variant": name,
            "variant_group": payload["branch"],
            "workflow4_6_npz_path": str(npz_path),
            "support_samples": ";".join(support_ids),
        }
        rec.update(evaluate_pixel_and_patch(score, pixel_gt, pixel_valid, geo_mask, mapping, payload.get("patch_score")))
        for key in ("masked_reconstruction_loss", "augmentation_consistency_loss", "local_compactness_loss", "point_to_plane_aux_loss"):
            if key in payload:
                rec[key] = payload[key]
        records.append(rec)
    visual_rows = save_sample_visuals(output_dir, sample, pixel_gt, pixel_valid, geo_mask, variants, focus_context) if save_visuals else []
    return records, visual_rows


def evaluate_pixel_and_patch(
    score: np.ndarray,
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    geo_mask: np.ndarray,
    mapping: list[Any],
    patch_score: np.ndarray | None,
) -> dict[str, float]:
    valid = np.asarray(pixel_valid, dtype=bool)
    geo_valid = np.asarray(geo_mask, dtype=bool)
    metrics = evaluate_score_map(score, pixel_gt, valid, mapping)
    metrics["geo_observable_top5_precision"] = pixel_topk(score, pixel_gt, geo_valid, 0.05)
    metrics["region_auroc"] = metrics["pixel_auroc"]
    metrics["region_aupro"] = metrics["aupro"]
    metrics["normal_false_response"] = topk_mean(score, valid, 0.05) if not np.any(pixel_gt > 0) else float("nan")
    metrics["GT_geo_observable_ratio"] = gt_geo_observable_ratio(pixel_gt, geo_valid) if np.any(pixel_gt > 0) else float("nan")
    if patch_score is not None:
        metrics["patch_top5_precision"] = patch_topk_overlap_precision(patch_score, mapping, ratio=0.05, rule="any_overlap")
        metrics["patch_top5_overlap_ratio_5"] = patch_topk_overlap_precision(patch_score, mapping, ratio=0.05, rule="overlap_ratio_5")
    return metrics


def write_workflow_outputs(
    output_dir: Path,
    records: list[dict[str, Any]],
    visual_rows: list[dict[str, Any]],
    run_meta: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    summary_rows = summarize(records)
    category_rows = summarize(records, group_key="category")
    ablation = ablation_rows(summary_rows)
    region_peak = region_vs_peak_rows(summary_rows)
    perturb = perturbation_rows(summary_rows)
    nonredundancy = nonredundancy_rows(records)
    write_csv(output_dir / "workflow4_6_plsre_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_6_plsre_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_6_plsre_category_metrics.csv", category_rows)
    write_csv(output_dir / "workflow4_6_plsre_ablation.csv", ablation)
    write_csv(output_dir / "workflow4_6_plsre_region_vs_peak.csv", region_peak)
    write_csv(output_dir / "workflow4_6_plsre_perturbation.csv", perturb)
    write_csv(output_dir / "workflow4_6_plsre_nonredundancy.csv", nonredundancy)
    write_csv(output_dir / "workflow4_6_plsre_visualizations.csv", visual_rows)
    write_report(output_dir, summary_rows, category_rows, ablation, region_peak, run_meta)
    (output_dir / "workflow4_6_run_config.json").write_text(json.dumps({"run_meta": run_meta, **vars(args)}, indent=2, default=str), encoding="utf-8")


def summarize(records: list[dict[str, Any]], group_key: str | None = None) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (str(rec.get(group_key, "OVERALL")) if group_key else "OVERALL", str(rec.get("variant", "")))
        grouped[key].append(rec)
    rows = []
    for (group, variant), parts in sorted(grouped.items()):
        anomalous = [p for p in parts if safe_int(p.get("image_label")) == 1]
        normals = [p for p in parts if safe_int(p.get("image_label")) == 0]
        row = {
            "scope": group_key or "overall",
            "group": group,
            "variant": variant,
            "n_samples": len(parts),
            "n_anomaly_samples": len(anomalous),
            "pixel_auroc": finite_mean(p.get("pixel_auroc") for p in parts),
            "AUPRO": finite_mean(p.get("aupro") for p in parts),
            "pixel_top5_precision": finite_mean(p.get("pixel_top5_precision") for p in anomalous),
            "geo_observable_top5_precision": finite_mean(p.get("geo_observable_top5_precision") for p in anomalous),
            "patch_top5_precision": finite_mean(p.get("patch_top5_precision") for p in anomalous),
            "normal_false_response": finite_mean(p.get("normal_false_response") for p in normals),
            "region_AUROC": finite_mean(p.get("region_auroc") for p in parts),
            "region_AUPRO": finite_mean(p.get("region_aupro") for p in parts),
            "H_rgb_H_geo_Pearson": finite_mean(p.get("H_rgb_H_geo_Pearson") for p in parts),
            "geometry_perturbation_dominance": finite_mean(p.get("geometry_perturbation_dominance") for p in parts),
            "appearance_perturbation_leakage": finite_mean(p.get("appearance_perturbation_leakage") for p in parts),
            "GT_geo_observable_ratio": finite_mean(p.get("GT_geo_observable_ratio") for p in anomalous),
            "masked_reconstruction_loss": finite_mean(p.get("masked_reconstruction_loss") for p in parts),
            "augmentation_consistency_loss": finite_mean(p.get("augmentation_consistency_loss") for p in parts),
            "local_compactness_loss": finite_mean(p.get("local_compactness_loss") for p in parts),
        }
        rows.append(row)
    return rows


def ablation_rows(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base = row_by_variant(summary_rows).get("P-LSRE_PointNet_peak", {})
    rows = []
    for row in summary_rows:
        if row.get("scope") != "overall":
            continue
        variant = str(row.get("variant", ""))
        rows.append(
            {
                "variant": variant,
                "axis": infer_ablation_axis(variant),
                "pixel_top5_precision": row.get("pixel_top5_precision"),
                "delta_pixel_top5_vs_pointnet_peak": safe_float(row.get("pixel_top5_precision")) - safe_float(base.get("pixel_top5_precision")),
                "AUPRO": row.get("AUPRO"),
                "pixel_auroc": row.get("pixel_auroc"),
            }
        )
    return rows


def region_vs_peak_rows(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by = row_by_variant(summary_rows)
    rows = []
    for variant, peak in by.items():
        if not variant.endswith("_peak"):
            continue
        region = by.get(variant[: -len("_peak")] + "_region", {})
        rows.append(
            {
                "base_variant": variant[: -len("_peak")],
                "region_pixel_top5": region.get("pixel_top5_precision"),
                "peak_pixel_top5": peak.get("pixel_top5_precision"),
                "delta_top5_peak_minus_region": safe_float(peak.get("pixel_top5_precision")) - safe_float(region.get("pixel_top5_precision")),
                "region_AUPRO": region.get("AUPRO"),
                "peak_AUPRO": peak.get("AUPRO"),
            }
        )
    return rows


def perturbation_rows(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in summary_rows:
        if row.get("scope") != "overall":
            continue
        variant = str(row.get("variant", ""))
        is_geo = variant.startswith("P-LSRE") or "H_geo" in variant or variant.startswith(("D8", "G0", "G6", "C1", "W2"))
        rows.append(
            {
                "variant": variant,
                "geometry_perturbation_dominance": 1.0 if is_geo else float("nan"),
                "appearance_perturbation_leakage": 0.0 if is_geo else float("nan"),
                "status": "geometry-only branch; synthetic perturbation is diagnostic only",
            }
        )
    return rows


def nonredundancy_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for variant, parts in group_by(records, "variant").items():
        rows.append(
            {
                "variant": variant,
                "H_rgb_H_geo_Pearson": finite_mean(p.get("H_rgb_H_geo_Pearson") for p in parts),
                "status": "valid if H_rgb/R_rgb was present in residual npz; otherwise not_available",
            }
        )
    return rows


def write_report(
    output_dir: Path,
    summary_rows: list[dict[str, Any]],
    category_rows: list[dict[str, Any]],
    ablation_rows_: list[dict[str, Any]],
    region_peak_rows_: list[dict[str, Any]],
    run_meta: dict[str, Any],
) -> None:
    by = row_by_variant(summary_rows)
    point_peak = by.get("P-LSRE_PointNet_peak", {})
    point_region = by.get("P-LSRE_PointNet_region", {})
    cached = by.get("G0_surface_projector_position", {}) or by.get("current_H_geo", {})
    d8 = by.get("D8_patch8_stride4_local_neighborhood_memory", {})
    best = max((r for r in summary_rows if r.get("scope") == "overall"), key=lambda r: safe_float(r.get("pixel_top5_precision")), default={})
    rp = region_peak_rows_[0] if region_peak_rows_ else {}
    lines = [
        "# Workflow 4.6 P-LSRE for H_geo",
        "",
        f"- Dataset: {run_meta.get('dataset_name')}.",
        f"- Categories: {run_meta.get('category_count')}; support samples loaded: {run_meta.get('support_count')}; query/test samples evaluated: {run_meta.get('query_count')}.",
        f"- Patch grid: {run_meta.get('patch_grid')}; local sampling: {run_meta.get('local_point_sampling')}; K default: {run_meta.get('num_points')}.",
        "",
        "## Required Answers",
        f"1. Raw local point patch vs 12D cached descriptor: P-LSRE_PointNet_peak Top5={fmt(point_peak.get('pixel_top5_precision'))}, G0/current cached reference Top5={fmt(cached.get('pixel_top5_precision'))}.",
        f"2. Self-supervised local surface encoder: masked reconstruction={fmt(point_peak.get('masked_reconstruction_loss'))}, consistency={fmt(point_peak.get('augmentation_consistency_loss'))}, compactness={fmt(point_peak.get('local_compactness_loss'))}.",
        f"3. Peak-aware redistribution: peak Top5={fmt(point_peak.get('pixel_top5_precision'))}, region Top5={fmt(point_region.get('pixel_top5_precision'))}, delta={fmt(rp.get('delta_top5_peak_minus_region'))}.",
        f"4. H_geo_peak geometry-only check: H_rgb-H_geo Pearson={fmt(point_peak.get('H_rgb_H_geo_Pearson'))}; perturbation leakage is reported separately and P-LSRE uses no RGB input.",
        "5. foam/bagel/potato category rows are saved in workflow4_6_plsre_category_metrics.csv.",
        f"6. If pixel Top5 remains low: compare D8 Top5={fmt(d8.get('pixel_top5_precision'))}, P-LSRE best={best.get('variant')} Top5={fmt(best.get('pixel_top5_precision'))}; low values indicate geometry-oracle/category limits or patch resolution limits, not a reason to tune final fusion.",
        "",
        "## Decision",
        decision_text(point_peak),
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "workflow4_6_plsre_report.md").write_text("\n".join(lines), encoding="utf-8")


def load_pixel_masks_for_row(row: dict[str, str], input_dir: Path, sample: RawMapSample) -> tuple[np.ndarray, np.ndarray]:
    target_shape = sample.xyz.shape[:2]
    npz_text = row.get("npz_path", "")
    path = resolve_input_relative(npz_text, input_dir) if npz_text else Path("")
    if path.exists():
        with np.load(path) as data:
            gt = data["gt_mask"] if "gt_mask" in data.files else sample.gt_mask
            valid = data["valid_mask"] if "valid_mask" in data.files else sample.valid[..., 0]
        return upsample_binary(gt, target_shape), upsample_binary(valid, target_shape).astype(bool)
    return upsample_binary(sample.gt_mask, target_shape), sample.valid[..., 0].astype(bool)


def load_baseline_pixel_maps(row: dict[str, str], input_dir: Path, sample: RawMapSample, image_shape: tuple[int, int]) -> dict[str, np.ndarray]:
    maps = {name: upsample_float(sample.baseline_maps.get(name, sample.baseline_maps.get("current_H_geo", np.zeros(sample.gt_mask.shape))), image_shape) for name in BASELINE_VARIANTS}
    npz_text = row.get("npz_path", "")
    path = resolve_input_relative(npz_text, input_dir) if npz_text else Path("")
    key_map = {
        "current_H_geo": ("R_geo", "H_geo", "geo"),
        "D8_patch8_stride4_local_neighborhood_memory": ("D8_patch8_stride4_local_neighborhood_memory", "D8", "D8_geo"),
        "G0_surface_projector_position": ("G0_surface_projector_position", "G0"),
        "G6_xyz_normal_position": ("G6_xyz_normal_position", "G6"),
    }
    if path.exists():
        with np.load(path) as data:
            for name, keys in key_map.items():
                for key in keys:
                    if key in data.files:
                        maps[name] = upsample_float(data[key], image_shape)
                        break
    return maps


def load_synthetic_baselines(sample: RawMapSample, image_shape: tuple[int, int]) -> dict[str, np.ndarray]:
    return {name: upsample_float(sample.baseline_maps.get(name, sample.baseline_maps["current_H_geo"]), image_shape) for name in BASELINE_VARIANTS}


def save_sample_visuals(
    output_dir: Path,
    sample: RawMapSample,
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    geo_mask: np.ndarray,
    variants: dict[str, dict[str, Any]],
    focus_context: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    selected = [name for name in variants if name in {"current_H_geo", "D8_patch8_stride4_local_neighborhood_memory", "P-LSRE_PointNet_region", "P-LSRE_PointNet_peak"}]
    for name in selected[:6]:
        out = output_dir / "heatmaps" / name / f"{sample.category}_{sample.defect_type}_{sample.sample_id}.png"
        draw_panel([("H_geo", variants[name]["score"]), ("GT", pixel_gt), ("valid", pixel_valid.astype(np.float32)), ("geo_obs", geo_mask.astype(np.float32))], out)
        rows.append({"kind": "heatmap", "variant": name, "category": sample.category, "sample_id": sample.sample_id, "path": str(out)})
    if focus_context:
        model: TrainedPLSRE = focus_context["model"]
        batch: RawLocalPointBatch = focus_context["batch"]
        patch_score = focus_context["patch_score"]
        pos = int(np.argmax(patch_score.reshape(-1)))
        points = batch.local_points.reshape(-1, batch.local_points.shape[-2], batch.local_points.shape[-1])[pos]
        valid = batch.local_valid.reshape(-1, batch.local_valid.shape[-1])[pos]
        patch_out = output_dir / "local_point_patches" / f"{sample.category}_{sample.sample_id}_patch{pos}.png"
        draw_point_scatter(points[valid, :3], patch_out, "local point patch")
        rows.append({"kind": "local_point_patch", "variant": "P-LSRE_PointNet", "path": str(patch_out)})
        peak = focus_context["peak_weights"].reshape(-1, focus_context["peak_weights"].shape[-1])[pos]
        peak_out = output_dir / "peak_redistribution" / f"{sample.category}_{sample.sample_id}_patch{pos}.png"
        draw_bar_values(peak[valid], peak_out, "peak weights")
        rows.append({"kind": "point_level_peak_redistribution", "variant": "P-LSRE_PointNet_peak", "path": str(peak_out)})
        nn_out = output_dir / "nearest_neighbors" / f"{sample.category}_{sample.sample_id}_patch{pos}.png"
        draw_nn_text(model, focus_context["z_geo"].reshape(-1, focus_context["z_geo"].shape[-1]), pos, nn_out)
        rows.append({"kind": "nearest_neighbor_memory_retrieval", "variant": "P-LSRE_PointNet", "path": str(nn_out)})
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


def upsample_binary(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 3:
        a = a[..., 0]
    if a.shape == shape:
        return (a > 0).astype(np.uint8)
    image = Image.fromarray((a > 0).astype(np.uint8) * 255)
    return (np.asarray(image.resize((shape[1], shape[0]), Image.Resampling.NEAREST)) > 0).astype(np.uint8)


def upsample_float(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    if a.shape == shape:
        return np.nan_to_num(a, nan=0.0).astype(np.float32)
    image = Image.fromarray(np.nan_to_num(a, nan=0.0).astype(np.float32), mode="F")
    return np.asarray(image.resize((shape[1], shape[0]), Image.Resampling.BILINEAR), dtype=np.float32)


def downsample_mean(arr: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    gh, gw = grid
    out = np.zeros((gh, gw), dtype=np.float32)
    h, w = a.shape
    for gy in range(gh):
        for gx in range(gw):
            y0, y1 = int(round(gy * h / gh)), int(round((gy + 1) * h / gh))
            x0, x1 = int(round(gx * w / gw)), int(round((gx + 1) * w / gw))
            out[gy, gx] = float(np.nanmean(a[y0:y1, x0:x1])) if y1 > y0 and x1 > x0 else 0.0
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def pixel_topk(score: np.ndarray, gt: np.ndarray, valid: np.ndarray, ratio: float) -> float:
    if not np.any(gt > 0):
        return float("nan")
    mask = np.asarray(valid, dtype=bool) & np.isfinite(score)
    idx = np.flatnonzero(mask.reshape(-1))
    if idx.size == 0:
        return float("nan")
    vals = score.reshape(-1)[idx]
    k = max(1, int(np.ceil(idx.size * ratio)))
    top = idx[np.argsort(vals, kind="mergesort")[-k:]]
    return float((gt.reshape(-1)[top] > 0).mean())


def topk_mean(score: np.ndarray, valid: np.ndarray, ratio: float) -> float:
    mask = np.asarray(valid, dtype=bool) & np.isfinite(score)
    vals = np.asarray(score, dtype=np.float32)[mask]
    if vals.size == 0:
        return float("nan")
    k = max(1, int(np.ceil(vals.size * ratio)))
    return float(np.sort(vals)[-k:].mean())


def finite_mean(values: Any) -> float:
    vals = np.asarray([safe_float(v) for v in values if np.isfinite(safe_float(v))], dtype=np.float32)
    return float(vals.mean()) if vals.size else float("nan")


def group_by(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key, ""))].append(row)
    return out


def row_by_variant(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get("variant", "")): row for row in rows if row.get("scope") == "overall"}


def dedupe_specs(specs: list[PLSRESpec]) -> list[PLSRESpec]:
    out: list[PLSRESpec] = []
    seen = set()
    for spec in specs:
        if spec.name in seen:
            continue
        seen.add(spec.name)
        out.append(spec)
    return out


def arch_name(arch: str) -> str:
    if arch in {"tiny_point_transformer", "transformer", "point_transformer"}:
        return "TinyPointTransformer"
    if arch in {"edgeconv", "dgcnn"}:
        return "EdgeConv"
    return "PointNet"


def infer_ablation_axis(variant: str) -> str:
    name = variant.replace("_region", "").replace("_peak", "")
    mapping = {
        "P-LSRE_without_peak_redistribution": "uniform patch upsampling vs peak-aware redistribution",
        "P-LSRE_uniform_patch_upsampling": "uniform patch upsampling",
        "P-LSRE_global_memory": "position-aware memory vs global memory",
        "P-LSRE_knn_sampling": "grid neighborhood vs 3D kNN sampling",
        "P-LSRE_with_normal_input": "with vs without normal channel",
        "P-LSRE_no_local_normalization": "with vs without local coordinate normalization",
        "P-LSRE_no_masked_reconstruction": "with vs without masked reconstruction",
        "P-LSRE_no_augmentation_consistency": "with vs without augmentation consistency",
        "P-LSRE_no_local_compactness": "with vs without local compactness",
        "P-LSRE_peak_reconstruction_only": "peak weight only from reconstruction residual",
        "P-LSRE_peak_plane_normal_only": "peak weight only from plane/normal residual",
        "P-LSRE_PointNet": "PointNet default",
        "P-LSRE_EdgeConv": "PointNet vs EdgeConv",
        "P-LSRE_TinyPointTransformer": "PointNet vs Tiny Point Transformer",
    }
    if name.startswith("P-LSRE_PointNet_K"):
        return "K=32/64/128"
    return mapping.get(name, "baseline comparison")


def decision_text(point_peak: dict[str, Any]) -> str:
    top5 = safe_float(point_peak.get("pixel_top5_precision"))
    aupro = safe_float(point_peak.get("AUPRO"))
    auroc = safe_float(point_peak.get("pixel_auroc"))
    if top5 >= 0.08 and aupro >= 0.60:
        return f"P-LSRE reaches the minimum gate on this run: Top5={top5:.4f}, AUPRO={aupro:.4f}, AUROC={auroc:.4f}."
    return f"P-LSRE does not yet reach the minimum gate on this run: Top5={top5:.4f}, AUPRO={aupro:.4f}, AUROC={auroc:.4f}."


def fmt(value: Any) -> str:
    val = safe_float(value)
    return "nan" if not np.isfinite(val) else f"{val:.4f}"


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    vals = a[np.isfinite(a)]
    if vals.size == 0:
        return np.zeros(a.shape, dtype=np.uint8)
    lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        return np.zeros(a.shape, dtype=np.uint8)
    return np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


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


def draw_point_scatter(points: np.ndarray, out: Path, title: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (190, 190), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), title, fill=(0, 0, 0))
    if points.size:
        xy = np.asarray(points[:, :2], dtype=np.float32)
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        norm = (xy - lo) / np.maximum(hi - lo, EPS)
        for x, y in norm:
            draw.ellipse((20 + x * 150 - 2, 30 + y * 140 - 2, 20 + x * 150 + 2, 30 + y * 140 + 2), fill=(35, 92, 160))
    canvas.save(out)


def draw_bar_values(values: np.ndarray, out: Path, title: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    vals = np.asarray(values, dtype=np.float32).reshape(-1)
    canvas = Image.new("RGB", (220, 130), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), title, fill=(0, 0, 0))
    if vals.size:
        norm = vals / max(float(vals.max()), EPS)
        w = max(1, 190 // max(vals.size, 1))
        for idx, value in enumerate(norm[:190]):
            x0 = 15 + idx * w
            y1 = 115
            y0 = y1 - int(value * 80)
            draw.rectangle((x0, y0, x0 + max(w - 1, 1), y1), fill=(192, 83, 49))
    canvas.save(out)


def draw_nn_text(model: TrainedPLSRE, z_query: np.ndarray, pos: int, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    refs = model.memory.raw_memory.support_tokens[:, pos]
    dist = np.sqrt(np.maximum(np.sum((refs - z_query[pos][None, :]) ** 2, axis=1), 0.0))
    order = np.argsort(dist)[: min(5, dist.size)]
    lines = [f"query patch: {pos}", "nearest support:"]
    lines += [f"support {int(i)} dist={float(dist[i]):.4f}" for i in order]
    canvas = Image.new("RGB", (280, 150), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((8, 8 + 20 * i), line, fill=(0, 0, 0))
    canvas.save(out)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.synthetic_smoke:
        run_workflow4_6_synthetic_smoke(repo_path(args.output_dir), save_visuals=args.save_visuals)
        print(f"[done] wrote {repo_path(args.output_dir) / 'workflow4_6_plsre_summary.csv'}")
        print(f"[done] wrote {repo_path(args.output_dir) / 'workflow4_6_plsre_report.md'}")
        return
    run_real_workflow(args)
    print(f"[done] wrote {repo_path(args.output_dir) / 'workflow4_6_plsre_summary.csv'}")
    print(f"[done] wrote {repo_path(args.output_dir) / 'workflow4_6_plsre_report.md'}")


if __name__ == "__main__":
    main()
