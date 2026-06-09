from __future__ import annotations

"""
Workflow 4.3: dense overlapping patch-level H_geo residuals.

This stays inside innovation point 1 / H_geo: raw XYZ, depth, normal and valid
maps only. GT is used only for evaluation and diagnostics.
"""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics.aupro import compute_aupro
from metrics.patch_topk_precision import patch_topk_overlap_precision
from metrics.topk_precision import pixel_precision_from_heatmap, topk_hit_mask
from modules.dense_geo_memory import DenseGeoMemory
from modules.dense_geo_rasterizer import center_weighted_splatting, dense_region_fill, dense_top_patch_overlay
from modules.dense_local_patch_extractor import (
    DenseLocalPatchBatch,
    DenseLocalPatchExtractor,
    DenseLocalPatchExtractorConfig,
    dense_mapping_from_boxes,
    normalized_patch_centers,
)
from modules.patch_to_pixel_mapper import PatchMappingRecord, geo_observable_mask_from_mapping, gt_geo_observable_ratio
from modules.raw_surface_encoder import RawSurfaceEncoder, RawSurfaceEncoderConfig
from workflows.workflow4_1_alignment_audit import (
    draw_panel_resized,
    load_pixel_gt,
    load_rgb_image,
    patch_grid_overlay,
    raw_valid_from_xyz,
    resolve_audit_data_root,
)
from workflows.workflow4_1_raw_local_surface_encoder import (
    RawMapSample,
    group_residual_rows,
    load_real_query_sample,
    load_support_raw_sample,
    make_synthetic_dataset,
    read_csv_file,
    repo_path,
    resolve_data_root,
    resolve_feature_cache,
    safe_float,
    safe_int,
    write_csv,
)


RasterMethod = Literal["region_fill_max", "center_weighted", "region_fill_mean"]


@dataclass(frozen=True)
class DenseVariantSpec:
    name: str
    patch_size: int
    stride: int
    include_global_height: bool
    memory_mode: str = "exact_position"
    raster_method: RasterMethod = "region_fill_max"
    neighbor_radius: int = 0
    num_points: int = 32


@dataclass
class TrainedDenseVariant:
    spec: DenseVariantSpec
    extractor: DenseLocalPatchExtractor
    encoder: RawSurfaceEncoder
    memory: DenseGeoMemory
    grid: tuple[int, int]
    support_valid_ratio: float
    train_seconds: float
    memory_mb: float


@dataclass
class DenseTrainBase:
    extractor: DenseLocalPatchExtractor
    encoder: RawSurfaceEncoder
    tokens: np.ndarray
    support_valid: np.ndarray
    support_valid_ratio: np.ndarray
    support_centers: np.ndarray
    grid: tuple[int, int]
    support_valid_ratio_mean: float
    base_seconds: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Workflow 4.3 dense overlapping H_geo.")
    parser.add_argument("--config", type=Path, default=Path("configs/workflow4_3_dense_overlapping_geo.yaml"))
    parser.add_argument("--single_input_dir", type=Path, default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"))
    parser.add_argument("--top5_input_dir", type=Path, default=Path("outputs/workflow4_1_top5_refine_bfp"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow4_3_dense_overlapping_geo_bfp"))
    parser.add_argument("--num_points", type=int, default=32)
    parser.add_argument("--token_dim", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--categories", type=str, nargs="*", default=["bagel", "foam", "potato"])
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--resume_existing", action="store_true")
    parser.add_argument("--save_visuals", action="store_true")
    parser.add_argument("--synthetic_smoke", action="store_true")
    return parser.parse_args(argv)


def dense_variant_specs(num_points: int) -> list[DenseVariantSpec]:
    return [
        DenseVariantSpec("B1_patch16_stride16_local_global", 16, 16, True, num_points=num_points),
        DenseVariantSpec("D1_patch16_stride8", 16, 8, True, num_points=num_points),
        DenseVariantSpec("D2_patch12_stride6", 12, 6, True, num_points=num_points),
        DenseVariantSpec("D3_patch8_stride4", 8, 4, True, num_points=num_points),
        DenseVariantSpec("D4_patch16_stride8_center_weighted", 16, 8, True, raster_method="center_weighted", num_points=num_points),
        DenseVariantSpec("D5_patch16_stride8_region_fill_max", 16, 8, True, raster_method="region_fill_max", num_points=num_points),
        DenseVariantSpec("D6_patch16_stride8_without_local_global", 16, 8, False, num_points=num_points),
        DenseVariantSpec("D7_patch16_stride8_local_neighborhood_memory", 16, 8, True, memory_mode="local_neighborhood", neighbor_radius=1, num_points=num_points),
        DenseVariantSpec("D8_patch8_stride4_local_neighborhood_memory", 8, 4, True, memory_mode="local_neighborhood", neighbor_radius=1, num_points=num_points),
    ]


def train_dense_variant(support: list[RawMapSample], spec: DenseVariantSpec, token_dim: int, seed: int) -> TrainedDenseVariant:
    start = time.perf_counter()
    extractor = DenseLocalPatchExtractor(
        DenseLocalPatchExtractorConfig(
            patch_size=spec.patch_size,
            stride=spec.stride,
            num_points=spec.num_points,
            include_normals=True,
            include_global_height_features=spec.include_global_height,
            seed=seed,
        )
    )
    xyz = np.stack([s.xyz for s in support]).astype(np.float32)
    depth = np.stack([s.depth for s in support]).astype(np.float32)
    normal = np.stack([s.normal for s in support]).astype(np.float32)
    valid = np.stack([s.valid for s in support]).astype(bool)
    batch = extractor.extract(xyz, depth, normal, valid)
    encoder = RawSurfaceEncoder.fit(
        batch.local_points,
        batch.local_valid,
        RawSurfaceEncoderConfig(
            architecture="pointnet",
            token_dim=token_dim,
            seed=seed,
            use_normal_channel=True,
            use_normal_aux_target=False,
        ),
    )
    tokens = encoder.transform(batch.local_points, batch.local_valid)
    support_valid = batch.local_valid.any(axis=-1).reshape(tokens.shape[0], -1)
    support_valid_ratio = batch.valid_ratio.reshape(tokens.shape[0], -1)
    support_centers = normalized_patch_centers(batch.patch_center_pixel, xyz.shape[1:3]).reshape(tokens.shape[0], -1, 2)
    grid = batch.local_valid.shape[1:3]
    memory = DenseGeoMemory.fit(
        tokens,
        support_valid,
        grid=grid,
        mode=spec.memory_mode,  # type: ignore[arg-type]
        distance="knn",
        k_neighbors=1,
        neighbor_radius=spec.neighbor_radius,
        support_valid_ratio=support_valid_ratio,
        support_centers=support_centers,
    )
    train_seconds = time.perf_counter() - start
    memory_mb = float(memory.support_tokens.nbytes + memory.support_valid.nbytes) / (1024.0 * 1024.0)
    return TrainedDenseVariant(
        spec=spec,
        extractor=extractor,
        encoder=encoder,
        memory=memory,
        grid=grid,
        support_valid_ratio=float(support_valid.mean()),
        train_seconds=float(train_seconds),
        memory_mb=memory_mb,
    )


def train_dense_variants(support: list[RawMapSample], specs: list[DenseVariantSpec], token_dim: int, seed: int) -> dict[str, TrainedDenseVariant]:
    base_cache: dict[tuple[int, int, int, bool], DenseTrainBase] = {}
    memory_cache: dict[tuple[tuple[int, int, int, bool], str, int], DenseGeoMemory] = {}
    out: dict[str, TrainedDenseVariant] = {}
    for spec in specs:
        key = variant_base_key(spec)
        if key not in base_cache:
            base_cache[key] = build_train_base(support, spec, token_dim, seed)
        base = base_cache[key]
        mem_key = (key, spec.memory_mode, spec.neighbor_radius)
        mem_start = time.perf_counter()
        if mem_key not in memory_cache:
            memory_cache[mem_key] = DenseGeoMemory.fit(
                base.tokens,
                base.support_valid,
                grid=base.grid,
                mode=spec.memory_mode,  # type: ignore[arg-type]
                distance="knn",
                k_neighbors=1,
                neighbor_radius=spec.neighbor_radius,
                support_valid_ratio=base.support_valid_ratio,
                support_centers=base.support_centers,
            )
        memory = memory_cache[mem_key]
        memory_mb = float(memory.support_tokens.nbytes + memory.support_valid.nbytes) / (1024.0 * 1024.0)
        out[spec.name] = TrainedDenseVariant(
            spec=spec,
            extractor=base.extractor,
            encoder=base.encoder,
            memory=memory,
            grid=base.grid,
            support_valid_ratio=base.support_valid_ratio_mean,
            train_seconds=base.base_seconds + (time.perf_counter() - mem_start),
            memory_mb=memory_mb,
        )
    return out


def build_train_base(support: list[RawMapSample], spec: DenseVariantSpec, token_dim: int, seed: int) -> DenseTrainBase:
    start = time.perf_counter()
    extractor = DenseLocalPatchExtractor(
        DenseLocalPatchExtractorConfig(
            patch_size=spec.patch_size,
            stride=spec.stride,
            num_points=spec.num_points,
            include_normals=True,
            include_global_height_features=spec.include_global_height,
            seed=seed,
        )
    )
    xyz = np.stack([s.xyz for s in support]).astype(np.float32)
    depth = np.stack([s.depth for s in support]).astype(np.float32)
    normal = np.stack([s.normal for s in support]).astype(np.float32)
    valid = np.stack([s.valid for s in support]).astype(bool)
    batch = extractor.extract(xyz, depth, normal, valid)
    encoder = RawSurfaceEncoder.fit(
        batch.local_points,
        batch.local_valid,
        RawSurfaceEncoderConfig(
            architecture="pointnet",
            token_dim=token_dim,
            seed=seed,
            use_normal_channel=True,
            use_normal_aux_target=False,
        ),
    )
    tokens = encoder.transform(batch.local_points, batch.local_valid)
    support_valid = batch.local_valid.any(axis=-1).reshape(tokens.shape[0], -1)
    support_valid_ratio = batch.valid_ratio.reshape(tokens.shape[0], -1)
    support_centers = normalized_patch_centers(batch.patch_center_pixel, xyz.shape[1:3]).reshape(tokens.shape[0], -1, 2)
    return DenseTrainBase(
        extractor=extractor,
        encoder=encoder,
        tokens=tokens,
        support_valid=support_valid,
        support_valid_ratio=support_valid_ratio,
        support_centers=support_centers,
        grid=batch.local_valid.shape[1:3],
        support_valid_ratio_mean=float(support_valid.mean()),
        base_seconds=float(time.perf_counter() - start),
    )


def variant_base_key(spec: DenseVariantSpec) -> tuple[int, int, int, bool]:
    return (int(spec.patch_size), int(spec.stride), int(spec.num_points), bool(spec.include_global_height))


def score_dense_variant(sample: RawMapSample, trained: TrainedDenseVariant, pixel_gt: np.ndarray, geo_mask: np.ndarray) -> dict[str, np.ndarray]:
    batch = trained.extractor.extract(sample.xyz[None], sample.depth[None], sample.normal[None], sample.valid[None])
    return score_dense_variant_from_batch(sample, trained, batch, pixel_gt, geo_mask)


def score_dense_variant_from_batch(
    sample: RawMapSample,
    trained: TrainedDenseVariant,
    batch: DenseLocalPatchBatch,
    pixel_gt: np.ndarray,
    geo_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    tokens = trained.encoder.transform(batch.local_points, batch.local_valid)
    query_tokens = tokens[0]
    query_valid = batch.local_valid[0].any(axis=-1).reshape(-1)
    query_valid_ratio = batch.valid_ratio[0].reshape(-1)
    query_centers = normalized_patch_centers(batch.patch_center_pixel, sample.xyz.shape[:2])[0].reshape(-1, 2)
    patch_score = trained.memory.score(
        query_tokens,
        query_valid,
        query_valid_ratio=query_valid_ratio,
        query_centers=query_centers,
        calibration="position_mad",
    ).reshape(trained.grid)
    boxes = batch.patch_receptive_field_box[0]
    region_max = dense_region_fill(patch_score, boxes, pixel_gt.shape, reducer="max", geo_observable_mask=geo_mask)
    region_mean = dense_region_fill(patch_score, boxes, pixel_gt.shape, reducer="mean", geo_observable_mask=geo_mask)
    center_weighted = center_weighted_splatting(patch_score, boxes, pixel_gt.shape, geo_observable_mask=geo_mask)
    dense_eval = center_weighted if trained.spec.raster_method == "center_weighted" else region_mean if trained.spec.raster_method == "region_fill_mean" else region_max
    return {
        "patch": patch_score.astype(np.float32),
        "dense": dense_eval.astype(np.float32),
        "region_fill_max": region_max.astype(np.float32),
        "region_fill_mean": region_mean.astype(np.float32),
        "center_weighted": center_weighted.astype(np.float32),
        "boxes": boxes.astype(np.int32),
        "valid_ratio": batch.valid_ratio[0].astype(np.float32),
    }


def collect_real_records(args: argparse.Namespace, output_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    input_dir = repo_path(args.single_input_dir)
    top5_dir = repo_path(args.top5_input_dir)
    cache_dir = resolve_feature_cache(args, input_dir)
    data_root = resolve_data_root(args, input_dir) or resolve_audit_data_root(args, top5_dir)
    rows = read_csv_file(input_dir / "residual_samples.csv")
    grouped = group_residual_rows(rows, set(args.k_shots), args.max_samples, set(args.categories) if args.categories else None)
    specs = dense_variant_specs(args.num_points)
    records: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []
    for (category, k_shot, repeat_idx), parts in sorted(grouped.items(), key=lambda item: str(item[0])):
        sample_infos: list[tuple[dict[str, str], RawMapSample, np.ndarray, np.ndarray, Path, bool]] = []
        needs_compute = False
        for row in parts:
            sample = load_real_query_sample(row, input_dir, cache_dir, data_root, 16)
            if sample is None:
                continue
            pixel_gt, _gt_source = load_pixel_gt(data_root, category, sample.defect_type, sample.sample_id, sample.xyz.shape[:2], sample.gt_mask)
            raw_valid = raw_valid_from_xyz(sample.xyz)
            existing_path = workflow4_3_npz_path(output_dir, category, k_shot, repeat_idx, sample)
            can_resume = bool(args.resume_existing and existing_npz_complete(existing_path, specs))
            needs_compute = needs_compute or not can_resume
            sample_infos.append((row, sample, pixel_gt, raw_valid, existing_path, can_resume))
        trained: dict[str, TrainedDenseVariant] = {}
        if needs_compute:
            support_ids = [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid]
            support = [payload for sid in support_ids if (payload := load_support_raw_sample(cache_dir, data_root, category, sid, 16)) is not None]
            if not support:
                continue
            trained = train_dense_variants(support, specs, args.token_dim, args.seed)
            for tv in trained.values():
                runtime_rows.append(runtime_train_row(category, k_shot, repeat_idx, tv))
        for _row, sample, pixel_gt, raw_valid, existing_path, can_resume in sample_infos:
            if can_resume:
                variants, mappings, geo_masks = load_existing_payloads(existing_path, specs, pixel_gt, raw_valid)
                runtime_rows.append({"category": category, "k_shot": k_shot, "repeat_idx": repeat_idx, "defect_type": sample.defect_type, "sample_id": sample.sample_id, "phase": "resume_existing_npz", "seconds": 0.0})
                npz_path = existing_path
                for name, payload in variants.items():
                    rec = metric_row(category, k_shot, repeat_idx, sample, name, payload, pixel_gt, geo_masks[name], mappings[name], npz_path)
                    records.append(rec)
                    grid_rows.append(grid_diag_row(category, k_shot, repeat_idx, sample, name, payload, rec))
                    if args.save_visuals and safe_int(sample.image_label) == 1:
                        existing_visual = output_dir / "visualizations" / category / f"{sample.defect_type}_{sample.sample_id}_{name}.png"
                        if existing_visual.exists():
                            visual_rows.append({
                                "kind": "foam_failure_case" if category == "foam" else "workflow4_3_panel",
                                "category": category,
                                "defect_type": sample.defect_type,
                                "sample_id": sample.sample_id,
                                "variant": name,
                                "path": str(existing_visual),
                            })
                continue
            variants: dict[str, dict[str, np.ndarray]] = {}
            mappings: dict[str, list[PatchMappingRecord]] = {}
            geo_masks: dict[str, np.ndarray] = {}
            query_batches: dict[tuple[int, int, int, bool], DenseLocalPatchBatch] = {}
            query_mappings: dict[tuple[int, int, int, bool], list[PatchMappingRecord]] = {}
            query_geo_masks: dict[tuple[int, int, int, bool], np.ndarray] = {}
            for name, tv in trained.items():
                score_start = time.perf_counter()
                base_key = variant_base_key(tv.spec)
                if base_key not in query_batches:
                    query_batches[base_key] = tv.extractor.extract(sample.xyz[None], sample.depth[None], sample.normal[None], sample.valid[None])
                    query_mappings[base_key] = dense_mapping_from_boxes(query_batches[base_key].patch_receptive_field_box[0], pixel_gt, raw_valid)
                    query_geo_masks[base_key] = geo_observable_mask_from_mapping(query_mappings[base_key], pixel_gt.shape, min_valid_ratio=0.0)
                mapping = query_mappings[base_key]
                geo_mask = query_geo_masks[base_key]
                payload = score_dense_variant_from_batch(sample, tv, query_batches[base_key], pixel_gt, geo_mask)
                variants[name] = payload
                mappings[name] = mapping
                geo_masks[name] = geo_mask
                runtime_rows.append(runtime_score_row(category, k_shot, repeat_idx, sample, tv, time.perf_counter() - score_start))
            npz_path = save_workflow4_3_npz(output_dir, category, k_shot, repeat_idx, sample, variants, pixel_gt, geo_masks)
            for name, payload in variants.items():
                rec = metric_row(category, k_shot, repeat_idx, sample, name, payload, pixel_gt, geo_masks[name], mappings[name], npz_path)
                records.append(rec)
                grid_rows.append(grid_diag_row(category, k_shot, repeat_idx, sample, name, payload, rec))
                if args.save_visuals and safe_int(sample.image_label) == 1:
                    rgb = load_rgb_image(data_root, category, sample.defect_type, sample.sample_id, pixel_gt.shape)
                    visual_rows.extend(save_visualization(output_dir, category, sample, name, payload, pixel_gt, geo_masks[name], mappings[name], rgb))
    return records, grid_rows, runtime_rows, visual_rows


def metric_row(
    category: str,
    k_shot: int,
    repeat_idx: int,
    sample: RawMapSample,
    variant: str,
    payload: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    geo_mask: np.ndarray,
    mapping: list[PatchMappingRecord],
    npz_path: Path,
) -> dict[str, Any]:
    dense = payload["dense"]
    patch = payload["patch"]
    return {
        "category": category,
        "k_shot": k_shot,
        "repeat_idx": repeat_idx,
        "defect_type": sample.defect_type,
        "sample_id": sample.sample_id,
        "image_label": sample.image_label,
        "variant": variant,
        "workflow4_3_npz_path": str(npz_path),
        "sample_pixel_auroc": dense_pixel_auroc(dense, pixel_gt, geo_mask),
        "sample_aupro": dense_aupro(dense, pixel_gt, geo_mask),
        "pixel_top5_precision": pixel_precision_from_heatmap(dense, pixel_gt, geo_mask, 0.05) if safe_int(sample.image_label) == 1 else float("nan"),
        "patch_top5_any_overlap": patch_topk_overlap_precision(patch, mapping, ratio=0.05, rule="any_overlap") if safe_int(sample.image_label) == 1 else float("nan"),
        "patch_top5_overlap_ratio_5": patch_topk_overlap_precision(patch, mapping, ratio=0.05, rule="overlap_ratio_5") if safe_int(sample.image_label) == 1 else float("nan"),
        "GT_geo_observable_ratio": gt_geo_observable_ratio(pixel_gt, geo_mask),
        "dense_patch_valid_ratio": float(np.mean(payload["valid_ratio"])),
        "num_dense_patches": int(patch.size),
    }


def grid_diag_row(
    category: str,
    k_shot: int,
    repeat_idx: int,
    sample: RawMapSample,
    variant: str,
    payload: dict[str, np.ndarray],
    rec: dict[str, Any],
) -> dict[str, Any]:
    return {
        "category": category,
        "k_shot": k_shot,
        "repeat_idx": repeat_idx,
        "defect_type": sample.defect_type,
        "sample_id": sample.sample_id,
        "image_label": sample.image_label,
        "variant": variant,
        "dense_grid_h": payload["patch"].shape[0],
        "dense_grid_w": payload["patch"].shape[1],
        "num_dense_patches": int(payload["patch"].size),
        "dense_patch_valid_ratio": float(np.mean(payload["valid_ratio"])),
        "pixel_top5_precision": rec["pixel_top5_precision"],
        "patch_top5_any_overlap": rec["patch_top5_any_overlap"],
        "top5_patch_minus_pixel": safe_float(rec["patch_top5_any_overlap"]) - safe_float(rec["pixel_top5_precision"]),
        "GT_geo_observable_ratio": rec["GT_geo_observable_ratio"],
    }


def runtime_train_row(category: str, k_shot: int, repeat_idx: int, tv: TrainedDenseVariant) -> dict[str, Any]:
    return {
        "category": category,
        "k_shot": k_shot,
        "repeat_idx": repeat_idx,
        "variant": tv.spec.name,
        "phase": "train_support_memory",
        "seconds": tv.train_seconds,
        "dense_grid_h": tv.grid[0],
        "dense_grid_w": tv.grid[1],
        "num_dense_patches": int(tv.grid[0] * tv.grid[1]),
        "support_token_memory_mb": tv.memory_mb,
        "support_valid_ratio": tv.support_valid_ratio,
    }


def runtime_score_row(category: str, k_shot: int, repeat_idx: int, sample: RawMapSample, tv: TrainedDenseVariant, seconds: float) -> dict[str, Any]:
    return {
        "category": category,
        "k_shot": k_shot,
        "repeat_idx": repeat_idx,
        "defect_type": sample.defect_type,
        "sample_id": sample.sample_id,
        "variant": tv.spec.name,
        "phase": "score_query",
        "seconds": float(seconds),
        "dense_grid_h": tv.grid[0],
        "dense_grid_w": tv.grid[1],
        "num_dense_patches": int(tv.grid[0] * tv.grid[1]),
        "support_token_memory_mb": tv.memory_mb,
    }


def save_workflow4_3_npz(
    output_dir: Path,
    category: str,
    k_shot: int,
    repeat_idx: int,
    sample: RawMapSample,
    variants: dict[str, dict[str, np.ndarray]],
    pixel_gt: np.ndarray,
    geo_masks: dict[str, np.ndarray],
) -> Path:
    path = workflow4_3_npz_path(output_dir, category, k_shot, repeat_idx, sample)
    sample_dir = path.parent
    sample_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"pixel_gt": pixel_gt.astype(np.uint8)}
    for name, maps in variants.items():
        payload[name] = maps["dense"].astype(np.float32)
        payload[f"{name}__patch"] = maps["patch"].astype(np.float32)
        payload[f"{name}__region_fill_max"] = maps["region_fill_max"].astype(np.float32)
        payload[f"{name}__center_weighted"] = maps["center_weighted"].astype(np.float32)
        payload[f"{name}__boxes"] = maps["boxes"].astype(np.int32)
        payload[f"{name}__valid_ratio"] = maps["valid_ratio"].astype(np.float32)
        payload[f"{name}__geo_observable_mask"] = geo_masks[name].astype(bool)
    np.savez_compressed(path, **payload)
    return path


def workflow4_3_npz_path(output_dir: Path, category: str, k_shot: int, repeat_idx: int, sample: RawMapSample) -> Path:
    return output_dir / "samples" / category / f"k{k_shot}" / f"repeat_{repeat_idx}" / f"{sample.defect_type}_{sample.sample_id}" / "workflow4_3_dense_overlapping_geo_maps.npz"


def existing_npz_complete(path: Path, specs: list[DenseVariantSpec]) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            if "pixel_gt" not in data.files:
                return False
            for spec in specs:
                name = spec.name
                required = [name, f"{name}__patch", f"{name}__region_fill_max", f"{name}__center_weighted", f"{name}__boxes", f"{name}__geo_observable_mask"]
                if any(key not in data.files for key in required):
                    return False
        return True
    except Exception:
        return False


def load_existing_payloads(
    path: Path,
    specs: list[DenseVariantSpec],
    pixel_gt: np.ndarray,
    raw_valid: np.ndarray,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, list[PatchMappingRecord]], dict[str, np.ndarray]]:
    variants: dict[str, dict[str, np.ndarray]] = {}
    mappings: dict[str, list[PatchMappingRecord]] = {}
    geo_masks: dict[str, np.ndarray] = {}
    with np.load(path) as data:
        for spec in specs:
            name = spec.name
            boxes = data[f"{name}__boxes"].astype(np.int32)
            geo = data[f"{name}__geo_observable_mask"].astype(bool)
            payload = {
                "patch": data[f"{name}__patch"].astype(np.float32),
                "dense": data[name].astype(np.float32),
                "region_fill_max": data[f"{name}__region_fill_max"].astype(np.float32),
                "region_fill_mean": data[f"{name}__region_fill_max"].astype(np.float32),
                "center_weighted": data[f"{name}__center_weighted"].astype(np.float32),
                "boxes": boxes,
                "valid_ratio": data[f"{name}__valid_ratio"].astype(np.float32) if f"{name}__valid_ratio" in data.files else valid_ratio_from_boxes(boxes, raw_valid),
            }
            variants[name] = payload
            mappings[name] = dense_mapping_from_boxes(boxes, pixel_gt, raw_valid)
            geo_masks[name] = geo
    return variants, mappings, geo_masks


def valid_ratio_from_boxes(boxes: np.ndarray, raw_valid: np.ndarray) -> np.ndarray:
    box_arr = np.asarray(boxes, dtype=np.int32)
    valid = np.asarray(raw_valid, dtype=bool)
    out = np.zeros(box_arr.shape[:2], dtype=np.float32)
    image_h, image_w = valid.shape
    for gy in range(box_arr.shape[0]):
        for gx in range(box_arr.shape[1]):
            x1, y1, x2, y2 = [int(v) for v in box_arr[gy, gx]]
            x1, x2 = max(0, min(image_w, x1)), max(0, min(image_w, x2))
            y1, y2 = max(0, min(image_h, y1)), max(0, min(image_h, y2))
            region = valid[y1:y2, x1:x2]
            out[gy, gx] = float(region.mean()) if region.size else 0.0
    return out


def save_visualization(
    output_dir: Path,
    category: str,
    sample: RawMapSample,
    variant: str,
    payload: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    geo_mask: np.ndarray,
    mapping: list[PatchMappingRecord],
    rgb: np.ndarray,
) -> list[dict[str, Any]]:
    out = output_dir / "visualizations" / category / f"{sample.defect_type}_{sample.sample_id}_{variant}.png"
    top5 = topk_hit_mask(payload["dense"], geo_mask, 0.05).astype(np.float32)
    top_patch = dense_top_patch_overlay(payload["patch"], payload["boxes"], pixel_gt.shape, ratio=0.05)
    grid = patch_grid_overlay(rgb, mapping, centers=False)
    centers = patch_grid_overlay(rgb, mapping, centers=True)
    draw_panel_resized(
        [
            ("RGB", rgb),
            ("GT", pixel_gt),
            ("geo obs", geo_mask.astype(np.float32)),
            ("grid", grid),
            ("centers", centers),
            ("patch map", payload["patch"]),
            ("region max", payload["region_fill_max"]),
            ("center weighted", payload["center_weighted"]),
            ("top5 pixel", top5),
            ("top5 patch", top_patch),
        ],
        out,
    )
    kind = "foam_failure_case" if category == "foam" else "workflow4_3_panel"
    return [{"kind": kind, "category": category, "defect_type": sample.defect_type, "sample_id": sample.sample_id, "variant": variant, "path": str(out)}]


def run_workflow4_3(args: argparse.Namespace) -> None:
    output_dir = repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records, grid_rows, runtime_rows, visual_rows = collect_real_records(args, output_dir)
    if not records:
        raise RuntimeError("No Workflow 4.3 dense overlapping geo records were produced.")
    summary_rows = summarize(records)
    category_rows = category_metrics(records)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_category_metrics.csv", category_rows)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_grid_diagnostics.csv", grid_rows)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_runtime.csv", runtime_rows)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_visualizations.csv", visual_rows)
    write_report(output_dir, summary_rows, category_rows)
    (output_dir / "workflow4_3_dense_overlapping_geo_run_config.json").write_text(json.dumps({"run_mode": "real_workflow4_3", **vars(args)}, indent=2, default=str), encoding="utf-8")


def run_workflow4_3_synthetic_smoke(output_dir: Path, save_visuals: bool = True) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    support_by_category, query_samples = make_synthetic_dataset(grid=4, seed=3)
    args = argparse.Namespace(num_points=12, token_dim=8, seed=3, save_visuals=save_visuals)
    specs = dense_variant_specs(args.num_points)[:4]
    records: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []
    for category, support in support_by_category.items():
        trained = train_dense_variants(support, specs, args.token_dim, args.seed)
        for tv in trained.values():
            runtime_rows.append(runtime_train_row(category, 1, 0, tv))
        category_queries = [s for s in query_samples if s.category == category]
        samples = [s for s in category_queries if safe_int(s.image_label) == 0][:1]
        samples.extend([s for s in category_queries if safe_int(s.image_label) == 1][:2])
        for sample in samples:
            pixel_gt = upsample_binary(sample.gt_mask, sample.xyz.shape[:2])
            raw_valid = sample.valid[..., 0].astype(bool)
            variants: dict[str, dict[str, np.ndarray]] = {}
            mappings: dict[str, list[PatchMappingRecord]] = {}
            geo_masks: dict[str, np.ndarray] = {}
            query_batches: dict[tuple[int, int, int, bool], DenseLocalPatchBatch] = {}
            query_mappings: dict[tuple[int, int, int, bool], list[PatchMappingRecord]] = {}
            query_geo_masks: dict[tuple[int, int, int, bool], np.ndarray] = {}
            for name, tv in trained.items():
                score_start = time.perf_counter()
                base_key = variant_base_key(tv.spec)
                if base_key not in query_batches:
                    query_batches[base_key] = tv.extractor.extract(sample.xyz[None], sample.depth[None], sample.normal[None], sample.valid[None])
                    query_mappings[base_key] = dense_mapping_from_boxes(query_batches[base_key].patch_receptive_field_box[0], pixel_gt, raw_valid)
                    query_geo_masks[base_key] = geo_observable_mask_from_mapping(query_mappings[base_key], pixel_gt.shape, min_valid_ratio=0.0)
                mapping = query_mappings[base_key]
                geo_mask = query_geo_masks[base_key]
                payload = score_dense_variant_from_batch(sample, tv, query_batches[base_key], pixel_gt, geo_mask)
                variants[name] = payload
                mappings[name] = mapping
                geo_masks[name] = geo_mask
                runtime_rows.append(runtime_score_row(category, 1, 0, sample, tv, time.perf_counter() - score_start))
            npz_path = save_workflow4_3_npz(output_dir, category, 1, 0, sample, variants, pixel_gt, geo_masks)
            for name, payload in variants.items():
                rec = metric_row(category, 1, 0, sample, name, payload, pixel_gt, geo_masks[name], mappings[name], npz_path)
                records.append(rec)
                grid_rows.append(grid_diag_row(category, 1, 0, sample, name, payload, rec))
                if save_visuals and safe_int(sample.image_label) == 1:
                    rgb = np.zeros((*pixel_gt.shape, 3), dtype=np.uint8)
                    visual_rows.extend(save_visualization(output_dir, category, sample, name, payload, pixel_gt, geo_masks[name], mappings[name], rgb))
    summary_rows = summarize(records)
    category_rows = category_metrics(records)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_category_metrics.csv", category_rows)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_grid_diagnostics.csv", grid_rows)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_runtime.csv", runtime_rows)
    write_csv(output_dir / "workflow4_3_dense_overlapping_geo_visualizations.csv", visual_rows)
    write_report(output_dir, summary_rows, category_rows)


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [summary_row("overall", variant, parts) for variant, parts in groupby(records, "variant").items()]


def category_metrics(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(str(rec["category"]), str(rec["variant"]))].append(rec)
    for (category, variant), parts in sorted(grouped.items()):
        row = summary_row("category", variant, parts)
        row["category"] = category
        out.append(row)
    return out


def summary_row(scope: str, variant: str, parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "scope": scope,
        "variant": variant,
        "n_samples": len(parts),
        "pixel_auroc": pooled_dense_auroc(parts, variant),
        "aupro": pooled_dense_aupro(parts, variant),
        "pixel_top5_precision": finite_mean(safe_float(p.get("pixel_top5_precision")) for p in parts if safe_int(p.get("image_label")) == 1),
        "patch_top5_any_overlap": finite_mean(safe_float(p.get("patch_top5_any_overlap")) for p in parts if safe_int(p.get("image_label")) == 1),
        "patch_top5_overlap_ratio_5": finite_mean(safe_float(p.get("patch_top5_overlap_ratio_5")) for p in parts if safe_int(p.get("image_label")) == 1),
        "GT_geo_observable_ratio": finite_mean(safe_float(p.get("GT_geo_observable_ratio")) for p in parts if safe_int(p.get("image_label")) == 1),
        "dense_patch_valid_ratio": finite_mean(safe_float(p.get("dense_patch_valid_ratio")) for p in parts),
        "num_dense_patches": finite_mean(safe_float(p.get("num_dense_patches")) for p in parts),
    }


def dense_pixel_auroc(dense: np.ndarray, gt: np.ndarray, geo_mask: np.ndarray) -> float:
    mask = np.asarray(geo_mask, dtype=bool) & np.isfinite(dense)
    return safe_auroc_ranked(np.asarray(gt)[mask].reshape(-1), np.asarray(dense)[mask].reshape(-1))


def dense_aupro(dense: np.ndarray, gt: np.ndarray, geo_mask: np.ndarray) -> float:
    try:
        return float(compute_aupro(dense[None], gt[None], geo_mask[None]))
    except Exception:
        return float("nan")


def pooled_dense_auroc(parts: list[dict[str, Any]], variant: str) -> float:
    scores, gt, geo = stacked_dense(parts, variant)
    if scores.size == 0:
        return float("nan")
    mask = geo.reshape(-1)
    return safe_auroc_ranked(gt.reshape(-1)[mask], scores.reshape(-1)[mask])


def pooled_dense_aupro(parts: list[dict[str, Any]], variant: str) -> float:
    scores, gt, geo = stacked_dense(parts, variant)
    if scores.size == 0:
        return float("nan")
    try:
        return float(compute_aupro(scores, gt, geo))
    except Exception:
        return float("nan")


def stacked_dense(parts: list[dict[str, Any]], variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores, gt, geo = [], [], []
    for rec in parts:
        path = Path(str(rec.get("workflow4_3_npz_path", "")))
        if not path.exists():
            continue
        with np.load(path) as data:
            if variant not in data.files:
                continue
            scores.append(data[variant].astype(np.float32))
            gt.append(data["pixel_gt"].astype(np.uint8))
            geo_key = f"{variant}__geo_observable_mask"
            geo.append(data[geo_key].astype(bool) if geo_key in data.files else np.ones_like(data[variant], dtype=bool))
    if not scores:
        return np.zeros((0,)), np.zeros((0,)), np.zeros((0,), dtype=bool)
    max_h = max(arr.shape[0] for arr in scores)
    max_w = max(arr.shape[1] for arr in scores)
    ps = np.zeros((len(scores), max_h, max_w), dtype=np.float32)
    pg = np.zeros((len(scores), max_h, max_w), dtype=np.uint8)
    pv = np.zeros((len(scores), max_h, max_w), dtype=bool)
    for idx, (s, g, v) in enumerate(zip(scores, gt, geo)):
        h, w = s.shape
        ps[idx, :h, :w] = s
        pg[idx, :h, :w] = g
        pv[idx, :h, :w] = v
    return ps, pg, pv


def safe_auroc_ranked(labels: list[float] | np.ndarray, scores: list[float] | np.ndarray) -> float:
    y = np.asarray(labels).reshape(-1)
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    pos_mask = y > 0.5
    n_pos = int(pos_mask.sum())
    n_neg = int((~pos_mask).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    sorted_pos = pos_mask[order]
    rank_sum_pos = 0.0
    i = 0
    total = sorted_scores.size
    while i < total:
        j = i + 1
        while j < total and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = (float(i + 1) + float(j)) * 0.5
        rank_sum_pos += avg_rank * float(sorted_pos[i:j].sum())
        i = j
    return float((rank_sum_pos - n_pos * (n_pos + 1) * 0.5) / max(float(n_pos * n_neg), 1.0))


def upsample_binary(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255)
    resized = image.resize((int(shape[1]), int(shape[0])), Image.Resampling.NEAREST)
    return (np.asarray(resized) > 0).astype(np.uint8)


def groupby(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key, ""))].append(row)
    return out


def finite_mean(values) -> float:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float32)
    return float(vals.mean()) if vals.size else float("nan")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pass_formal(row: dict[str, Any]) -> bool:
    return (
        safe_float(row.get("pixel_top5_precision")) >= 0.16
        and safe_float(row.get("pixel_auroc")) >= 0.80
        and safe_float(row.get("aupro")) >= 0.58
        and safe_float(row.get("patch_top5_any_overlap")) >= 0.16
    )


def pass_stage(row: dict[str, Any]) -> bool:
    return (
        safe_float(row.get("pixel_top5_precision")) >= 0.10
        and safe_float(row.get("pixel_auroc")) >= 0.80
        and safe_float(row.get("aupro")) >= 0.58
        and safe_float(row.get("patch_top5_any_overlap")) >= 0.16
    )


def write_report(output_dir: Path, summary_rows: list[dict[str, Any]], category_rows: list[dict[str, Any]]) -> None:
    best = max(summary_rows, key=lambda r: safe_float(r.get("pixel_top5_precision")), default={})
    b1 = find_variant(summary_rows, "B1_patch16_stride16_local_global")
    d1 = find_variant(summary_rows, "D1_patch16_stride8")
    d3 = find_variant(summary_rows, "D3_patch8_stride4")
    d6 = find_variant(summary_rows, "D6_patch16_stride8_without_local_global")
    d7 = find_variant(summary_rows, "D7_patch16_stride8_local_neighborhood_memory")
    formal = [row for row in summary_rows if pass_formal(row)]
    stage = [row for row in summary_rows if pass_stage(row)]
    invalid_summary = sum(1 for row in summary_rows if not np.isfinite(safe_float(row.get("aupro"))))
    invalid_category = sum(1 for row in category_rows if not np.isfinite(safe_float(row.get("aupro"))))
    foam_best = best_category_row(category_rows, "foam")
    previous_f5 = previous_workflow4_2_f5_reference()
    lines = [
        "# Workflow 4.3 Dense Overlapping Geo Report",
        "",
        "## Best Result",
        "",
        format_row("- Best pixel Top5", best),
        format_row("- Previous F5 token reference", previous_f5) if previous_f5 else "- Previous F5 token reference: not found.",
        f"- Stage-pass variant: `{stage[0].get('variant') if stage else 'none'}`.",
        f"- Formal-pass / 6-class candidate: `{formal[0].get('variant') if formal else 'none'}`.",
        f"- AUPRO invalid rows: summary={invalid_summary}, category={invalid_category}.",
        "",
        "## Required Answers",
        "",
        f"1. Dense overlapping grid significantly improves pixel Top5: {'yes' if safe_float(best.get('pixel_top5_precision')) >= 0.10 else 'no'}. Best={safe_float(best.get('pixel_top5_precision')):.4f}, previous Workflow 4.2 B1 reference=0.0438.",
        f"2. patch16_stride8 better than patch16_stride16: {yes_no_better(d1, b1, 'pixel_top5_precision')}.",
        f"3. patch8_stride4 further improves: {yes_no_better(d3, d1, 'pixel_top5_precision')}. D3 pixel={safe_float(d3.get('pixel_auroc')):.4f}, AUPRO={safe_float(d3.get('aupro')):.4f}.",
        f"4. local-to-global height helps in dense grid: {yes_no_better(d1, d6, 'pixel_top5_precision')}. D1={safe_float(d1.get('pixel_top5_precision')):.4f}, D6={safe_float(d6.get('pixel_top5_precision')):.4f}.",
        f"5. local-neighborhood memory helps position rigidity: {yes_no_better(d7, d1, 'pixel_top5_precision')}. D7={safe_float(d7.get('pixel_top5_precision')):.4f}.",
        f"6. foam pixel Top5 fixed: {'yes' if safe_float(foam_best.get('pixel_top5_precision')) >= 0.10 else 'no'}. Best foam row `{foam_best.get('variant', '')}` pixel_top5={safe_float(foam_best.get('pixel_top5_precision')):.4f}.",
        f"7. Enter 6-class shadow validation: {'yes' if formal else 'no'}.",
        "",
        "## Decision",
        "",
        "Run 6-class shadow validation only when a formal-pass variant exists.",
    ]
    (output_dir / "workflow4_3_dense_overlapping_geo_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_row(prefix: str, row: dict[str, Any]) -> str:
    return f"{prefix}: `{row.get('variant', '')}` pixel={safe_float(row.get('pixel_auroc')):.4f}, AUPRO={safe_float(row.get('aupro')):.4f}, pixel_top5={safe_float(row.get('pixel_top5_precision')):.4f}, patch_top5={safe_float(row.get('patch_top5_any_overlap')):.4f}."


def find_variant(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next((row for row in rows if str(row.get("variant")) == name), {})


def yes_no_better(a: dict[str, Any], b: dict[str, Any], key: str) -> str:
    if not a or not b:
        return "not available"
    return "yes" if safe_float(a.get(key)) > safe_float(b.get(key)) else "no"


def best_category_row(rows: list[dict[str, Any]], category: str) -> dict[str, Any]:
    subset = [row for row in rows if str(row.get("category")) == category]
    return max(subset, key=lambda r: safe_float(r.get("pixel_top5_precision")), default={})


def previous_workflow4_2_f5_reference() -> dict[str, Any]:
    path = ROOT / "outputs" / "workflow4_2_fine_grained_geo_bfp" / "workflow4_2_fine_grained_geo_summary.csv"
    for row in read_csv_rows(path):
        if str(row.get("variant")) == "F5_token_residual_gaussian_splatting":
            return row
    return {}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.synthetic_smoke:
        run_workflow4_3_synthetic_smoke(repo_path(args.output_dir), save_visuals=args.save_visuals)
        return
    run_workflow4_3(args)


if __name__ == "__main__":
    main()
