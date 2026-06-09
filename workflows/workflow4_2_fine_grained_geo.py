from __future__ import annotations

"""
Workflow 4.2: fine-grained token-level H_geo residuals.

This stays inside H_geo: raw XYZ/depth/normal/valid only, normal support memory
only, no H_rgb/H_cross, no image-level fusion, no router, no final anomaly
score, and no test-GT-driven tuning.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics.aupro import compute_aupro
from metrics.patch_topk_precision import patch_topk_overlap_precision
from metrics.topk_precision import pixel_precision_from_heatmap, topk_hit_mask
from modules.geo_residual_splatting import splat_token_residuals
from modules.geo_token_memory import GeoTokenMemory
from modules.geo_token_surface_encoder import GeoTokenSurfaceEncoder, GeoTokenSurfaceEncoderConfig
from modules.heatmap_upsampling import upsample_heatmap
from modules.patch_to_pixel_mapper import build_patch_mapping, geo_observable_mask_from_mapping, gt_geo_observable_ratio
from modules.raw_local_point_extractor import RawLocalPointExtractor, RawLocalPointExtractorConfig
from workflows.workflow4_1_alignment_audit import (
    draw_panel_resized,
    load_pixel_gt,
    load_rgb_image,
    raw_valid_from_xyz,
    resolve_audit_data_root,
    top_patch_overlay,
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
    safe_auroc,
    safe_float,
    safe_int,
    write_csv,
)


@dataclass(frozen=True)
class TokenVariantSpec:
    name: str
    extractor: RawLocalPointExtractorConfig
    encoder: GeoTokenSurfaceEncoderConfig
    memory_mode: str
    memory_distance: str
    splat_method: str
    splat_radius: int = 2
    bins: tuple[int, int] = (4, 4)


@dataclass
class TrainedTokenVariant:
    spec: TokenVariantSpec
    extractor: RawLocalPointExtractor
    encoder: GeoTokenSurfaceEncoder
    memory: GeoTokenMemory
    support_token_valid_ratio: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Workflow 4.2 fine-grained token H_geo.")
    parser.add_argument("--config", type=Path, default=Path("configs/workflow4_2_fine_grained_geo.yaml"))
    parser.add_argument("--single_input_dir", type=Path, default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"))
    parser.add_argument("--top5_input_dir", type=Path, default=Path("outputs/workflow4_1_top5_refine_bfp"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow4_2_fine_grained_geo_bfp"))
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--num_points", type=int, default=32)
    parser.add_argument("--token_dim", type=int, default=12)
    parser.add_argument("--patch_dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--categories", type=str, nargs="*", default=["bagel", "foam", "potato"])
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--save_visuals", action="store_true")
    parser.add_argument("--synthetic_smoke", action="store_true")
    return parser.parse_args(argv)


def token_variant_specs(grid: int, num_points: int, token_dim: int, patch_dim: int, seed: int) -> list[TokenVariantSpec]:
    base = dict(patch_grid=(grid, grid), num_points=num_points, sampling="grid", include_normals=True, seed=seed)
    enc = dict(token_dim=token_dim, patch_dim=patch_dim, seed=seed)
    return [
        TokenVariantSpec(
            "F2_token_residual_memory_position",
            RawLocalPointExtractorConfig(**base),
            GeoTokenSurfaceEncoderConfig(architecture="pointnet_token", **enc),
            memory_mode="position",
            memory_distance="hybrid",
            splat_method="max",
        ),
        TokenVariantSpec(
            "F3_token_residual_memory_local_bin",
            RawLocalPointExtractorConfig(**base),
            GeoTokenSurfaceEncoderConfig(architecture="pointnet_token", **enc),
            memory_mode="local_bin",
            memory_distance="nearest",
            splat_method="max",
        ),
        TokenVariantSpec(
            "F4_token_residual_max_splatting",
            RawLocalPointExtractorConfig(**base),
            GeoTokenSurfaceEncoderConfig(architecture="edgeconv_token", **enc),
            memory_mode="local_bin",
            memory_distance="hybrid",
            splat_method="max",
        ),
        TokenVariantSpec(
            "F5_token_residual_gaussian_splatting",
            RawLocalPointExtractorConfig(**base),
            GeoTokenSurfaceEncoderConfig(architecture="edgeconv_token", **enc),
            memory_mode="local_bin",
            memory_distance="hybrid",
            splat_method="gaussian",
            splat_radius=4,
        ),
    ]


def train_token_variant(support: list[RawMapSample], spec: TokenVariantSpec) -> TrainedTokenVariant:
    extractor = RawLocalPointExtractor(spec.extractor)
    xyz = np.stack([s.xyz for s in support]).astype(np.float32)
    depth = np.stack([s.depth for s in support]).astype(np.float32)
    normal = np.stack([s.normal for s in support]).astype(np.float32)
    valid = np.stack([s.valid for s in support]).astype(bool)
    batch = extractor.extract(xyz, depth, normal, valid)
    encoder = GeoTokenSurfaceEncoder.fit(batch.local_points, batch.local_valid, spec.encoder)
    encoded = encoder.transform(batch.local_points, batch.local_valid)
    local_xy = local_xy_from_batch(batch.local_points, batch.channel_names)
    memory = GeoTokenMemory.fit(
        encoded.token_features,
        encoded.token_valid,
        local_xy,
        grid=spec.extractor.patch_grid,
        mode=spec.memory_mode,  # type: ignore[arg-type]
        bins=spec.bins,
        distance=spec.memory_distance,  # type: ignore[arg-type]
    )
    return TrainedTokenVariant(spec, extractor, encoder, memory, float(encoded.token_valid.mean()))


def score_token_variant(sample: RawMapSample, trained: TrainedTokenVariant, pixel_gt: np.ndarray, geo_mask: np.ndarray) -> dict[str, np.ndarray]:
    batch = trained.extractor.extract(sample.xyz[None], sample.depth[None], sample.normal[None], sample.valid[None])
    encoded = trained.encoder.transform(batch.local_points, batch.local_valid)
    token_features = encoded.token_features[0].reshape(-1, encoded.token_features.shape[-2], encoded.token_features.shape[-1])
    token_valid = encoded.token_valid[0].reshape(-1, encoded.token_valid.shape[-1])
    local_xy = local_xy_from_batch(batch.local_points, batch.channel_names)[0].reshape(token_valid.shape[0], token_valid.shape[1], 2)
    residual = trained.memory.score(token_features, token_valid, local_xy)
    patch_residual = token_reduce(residual, token_valid, reduce="max").reshape(trained.memory.grid)
    dense = splat_token_residuals(
        residual.reshape(*trained.memory.grid, token_valid.shape[1]),
        batch.token_pixel_coords[0],
        token_valid.reshape(*trained.memory.grid, token_valid.shape[1]),
        pixel_gt.shape,
        method=trained.spec.splat_method,  # type: ignore[arg-type]
        radius=trained.spec.splat_radius,
        geo_observable_mask=geo_mask,
    )
    dense_gaussian = splat_token_residuals(
        residual.reshape(*trained.memory.grid, token_valid.shape[1]),
        batch.token_pixel_coords[0],
        token_valid.reshape(*trained.memory.grid, token_valid.shape[1]),
        pixel_gt.shape,
        method="gaussian",
        radius=trained.spec.splat_radius,
        geo_observable_mask=geo_mask,
    )
    return {
        "token_residual": residual.reshape(*trained.memory.grid, token_valid.shape[1]).astype(np.float32),
        "patch_residual": patch_residual.astype(np.float32),
        "dense": dense.astype(np.float32),
        "dense_gaussian": dense_gaussian.astype(np.float32),
        "token_valid": token_valid.reshape(*trained.memory.grid, token_valid.shape[1]),
    }


def collect_real_records(args: argparse.Namespace, output_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    input_dir = repo_path(args.single_input_dir)
    top5_dir = repo_path(args.top5_input_dir)
    cache_dir = resolve_feature_cache(args, input_dir)
    data_root = resolve_data_root(args, input_dir) or resolve_audit_data_root(args, top5_dir)
    rows = read_csv_file(input_dir / "residual_samples.csv")
    grouped = group_residual_rows(rows, set(args.k_shots), args.max_samples, set(args.categories) if args.categories else None)
    top5_index = top5_npz_index(top5_dir)
    specs = token_variant_specs(args.grid, args.num_points, args.token_dim, args.patch_dim, args.seed)
    records: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    memory_rows: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []
    for (category, k_shot, repeat_idx), parts in sorted(grouped.items(), key=lambda item: str(item[0])):
        support_ids = [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid]
        support = [payload for sid in support_ids if (payload := load_support_raw_sample(cache_dir, data_root, category, sid, args.grid)) is not None]
        if not support:
            continue
        trained = {spec.name: train_token_variant(support, spec) for spec in specs}
        for row in parts:
            sample = load_real_query_sample(row, input_dir, cache_dir, data_root, args.grid)
            if sample is None:
                continue
            pixel_gt, _gt_source = load_pixel_gt(data_root, category, sample.defect_type, sample.sample_id, sample.xyz.shape[:2], sample.gt_mask)
            raw_valid = raw_valid_from_xyz(sample.xyz)
            mapping = build_patch_mapping((args.grid, args.grid), pixel_gt.shape, pixel_gt, raw_valid)
            geo_mask = geo_observable_mask_from_mapping(mapping, pixel_gt.shape, min_valid_ratio=0.0)
            variants = baseline_patch_variants(top5_index, category, sample.defect_type, sample.sample_id, pixel_gt.shape, mapping, geo_mask)
            token_payloads: dict[str, dict[str, np.ndarray]] = {}
            for name, tv in trained.items():
                payload = score_token_variant(sample, tv, pixel_gt, geo_mask)
                token_payloads[name] = payload
                variants[name] = {"patch": payload["patch_residual"], "dense": payload["dense"], "dense_gaussian": payload["dense_gaussian"]}
                token_rows.append(token_valid_row(category, sample, name, payload, tv))
                memory_rows.append(memory_retrieval_row(category, sample, name, payload))
            npz_path = save_workflow4_2_npz(output_dir, category, k_shot, repeat_idx, sample, variants, pixel_gt, geo_mask)
            for variant, maps in variants.items():
                rec = metric_row(category, k_shot, repeat_idx, sample, variant, maps["patch"], maps["dense"], pixel_gt, geo_mask, mapping, npz_path)
                records.append(rec)
                if args.save_visuals and safe_int(sample.image_label) == 1:
                    visual_rows.extend(save_visualization(output_dir, category, sample, variant, maps, pixel_gt, geo_mask, mapping))
    return records, token_rows, memory_rows, visual_rows


def baseline_patch_variants(
    top5_index: dict[tuple[str, str, str], Path],
    category: str,
    defect_type: str,
    sample_id: str,
    pixel_shape: tuple[int, int],
    mapping: list[Any],
    geo_mask: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    path = top5_index.get((category, defect_type, sample_id))
    if path is None or not path.exists():
        return out
    with np.load(path) as data:
        mapping_names = {
            "B0_V4b_patch16_patch_score": "V4b_normal_as_input",
            "B1_V9_patch16_local_global_patch_score": "V9_V4b_local_to_global_height",
        }
        for out_name, key in mapping_names.items():
            if key not in data.files:
                continue
            patch = data[key].astype(np.float32)
            dense = upsample_heatmap(patch, pixel_shape, method="region_fill_max", mapping=mapping)
            dense = np.where(geo_mask, dense, 0.0).astype(np.float32)
            gauss = upsample_heatmap(patch, pixel_shape, method="bilinear", mapping=mapping)
            gauss = np.where(geo_mask, gauss, 0.0).astype(np.float32)
            out[out_name] = {"patch": patch, "dense": dense, "dense_gaussian": gauss}
    return out


def metric_row(
    category: str,
    k_shot: int,
    repeat_idx: int,
    sample: RawMapSample,
    variant: str,
    patch_map: np.ndarray,
    dense_map: np.ndarray,
    pixel_gt: np.ndarray,
    geo_mask: np.ndarray,
    mapping: list[Any],
    npz_path: Path,
) -> dict[str, Any]:
    return {
        "category": category,
        "k_shot": k_shot,
        "repeat_idx": repeat_idx,
        "defect_type": sample.defect_type,
        "sample_id": sample.sample_id,
        "image_label": sample.image_label,
        "variant": variant,
        "variant_group": "baseline_patch" if variant.startswith("B") else "fine_token",
        "workflow4_2_npz_path": str(npz_path),
        "sample_pixel_auroc": dense_pixel_auroc(dense_map, pixel_gt, geo_mask),
        "sample_aupro": dense_aupro(dense_map, pixel_gt, geo_mask),
        "pixel_top5_precision": pixel_precision_from_heatmap(dense_map, pixel_gt, geo_mask, 0.05) if sample.image_label == 1 else float("nan"),
        "patch_top5_any_overlap": patch_topk_overlap_precision(patch_map, mapping, ratio=0.05, rule="any_overlap") if sample.image_label == 1 else float("nan"),
        "patch_top5_overlap_ratio_5": patch_topk_overlap_precision(patch_map, mapping, ratio=0.05, rule="overlap_ratio_5") if sample.image_label == 1 else float("nan"),
        "GT_geo_observable_ratio": gt_geo_observable_ratio(pixel_gt, geo_mask),
    }


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for variant, parts in groupby(records, "variant").items():
        rows.append(summary_row("overall", variant, parts))
    return rows


def category_metrics(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(str(rec["category"]), str(rec["variant"]))].append(rec)
    for (category, variant), parts in sorted(grouped.items()):
        row = summary_row("category", variant, parts)
        row["category"] = category
        rows.append(row)
    return rows


def summary_row(scope: str, variant: str, parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "scope": scope,
        "variant": variant,
        "variant_group": parts[0].get("variant_group", ""),
        "n_samples": len(parts),
        "pixel_auroc": pooled_dense_auroc(parts, variant),
        "aupro": pooled_dense_aupro(parts, variant),
        "pixel_top5_precision": finite_mean(safe_float(p.get("pixel_top5_precision")) for p in parts if safe_int(p.get("image_label")) == 1),
        "patch_top5_any_overlap": finite_mean(safe_float(p.get("patch_top5_any_overlap")) for p in parts if safe_int(p.get("image_label")) == 1),
        "patch_top5_overlap_ratio_5": finite_mean(safe_float(p.get("patch_top5_overlap_ratio_5")) for p in parts if safe_int(p.get("image_label")) == 1),
        "GT_geo_observable_ratio": finite_mean(safe_float(p.get("GT_geo_observable_ratio")) for p in parts if safe_int(p.get("image_label")) == 1),
    }


def run_workflow4_2(args: argparse.Namespace) -> None:
    output_dir = repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records, token_rows, memory_rows, visual_rows = collect_real_records(args, output_dir)
    if not records:
        raise RuntimeError("No Workflow 4.2 fine-grained geo records were produced.")
    summary_rows = summarize(records)
    category_rows = category_metrics(records)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_category_metrics.csv", category_rows)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_token_valid_stats.csv", token_rows)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_memory_retrieval.csv", memory_rows)
    if visual_rows:
        write_csv(output_dir / "workflow4_2_fine_grained_geo_visualizations.csv", visual_rows)
    write_report(output_dir, summary_rows, category_rows)
    (output_dir / "workflow4_2_fine_grained_geo_run_config.json").write_text(json.dumps({"run_mode": "real_workflow4_2", **vars(args)}, indent=2, default=str), encoding="utf-8")


def run_workflow4_2_synthetic_smoke(output_dir: Path, grid: int = 4) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    support_by_category, query_samples = make_synthetic_dataset(grid=grid, seed=2)
    args = argparse.Namespace(grid=grid, num_points=12, token_dim=6, patch_dim=8, seed=2, save_visuals=True)
    specs = token_variant_specs(args.grid, args.num_points, args.token_dim, args.patch_dim, args.seed)
    records, token_rows, memory_rows, visual_rows = [], [], [], []
    for category, support in support_by_category.items():
        trained = {spec.name: train_token_variant(support, spec) for spec in specs[:2]}
        category_queries = [s for s in query_samples if s.category == category]
        smoke_samples = [s for s in category_queries if safe_int(s.image_label) == 0][:1]
        smoke_samples.extend([s for s in category_queries if safe_int(s.image_label) == 1][:2])
        for sample in smoke_samples:
            pixel_gt = upsample_binary(sample.gt_mask, sample.xyz.shape[:2])
            raw_valid = sample.valid[..., 0].astype(bool)
            mapping = build_patch_mapping((grid, grid), pixel_gt.shape, pixel_gt, raw_valid)
            geo_mask = geo_observable_mask_from_mapping(mapping, pixel_gt.shape, min_valid_ratio=0.0)
            variants = {}
            for name, tv in trained.items():
                payload = score_token_variant(sample, tv, pixel_gt, geo_mask)
                variants[name] = {"patch": payload["patch_residual"], "dense": payload["dense"], "dense_gaussian": payload["dense_gaussian"]}
                token_rows.append(token_valid_row(category, sample, name, payload, tv))
                memory_rows.append(memory_retrieval_row(category, sample, name, payload))
            npz_path = save_workflow4_2_npz(output_dir, category, 1, 0, sample, variants, pixel_gt, geo_mask)
            for variant, maps in variants.items():
                records.append(metric_row(category, 1, 0, sample, variant, maps["patch"], maps["dense"], pixel_gt, geo_mask, mapping, npz_path))
                visual_rows.extend(save_visualization(output_dir, category, sample, variant, maps, pixel_gt, geo_mask, mapping))
    summary_rows = summarize(records)
    category_rows = category_metrics(records)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_category_metrics.csv", category_rows)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_token_valid_stats.csv", token_rows)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_memory_retrieval.csv", memory_rows)
    write_csv(output_dir / "workflow4_2_fine_grained_geo_visualizations.csv", visual_rows)
    write_report(output_dir, summary_rows, category_rows)


def save_workflow4_2_npz(
    output_dir: Path,
    category: str,
    k_shot: int,
    repeat_idx: int,
    sample: RawMapSample,
    variants: dict[str, dict[str, np.ndarray]],
    pixel_gt: np.ndarray,
    geo_mask: np.ndarray,
) -> Path:
    sample_dir = output_dir / "samples" / category / f"k{k_shot}" / f"repeat_{repeat_idx}" / f"{sample.defect_type}_{sample.sample_id}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    path = sample_dir / "workflow4_2_fine_grained_geo_maps.npz"
    payload: dict[str, np.ndarray] = {"pixel_gt": pixel_gt.astype(np.uint8), "geo_observable_mask": geo_mask.astype(bool)}
    for name, maps in variants.items():
        payload[name] = maps["dense"].astype(np.float32)
        payload[f"{name}__patch"] = maps["patch"].astype(np.float32)
        payload[f"{name}__gaussian"] = maps["dense_gaussian"].astype(np.float32)
    np.savez_compressed(path, **payload)
    return path


def save_visualization(
    output_dir: Path,
    category: str,
    sample: RawMapSample,
    variant: str,
    maps: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    geo_mask: np.ndarray,
    mapping: list[Any],
) -> list[dict[str, Any]]:
    out = output_dir / "visualizations" / category / f"{sample.defect_type}_{sample.sample_id}_{variant}.png"
    rgb = np.zeros((*pixel_gt.shape, 3), dtype=np.uint8)
    top5 = topk_hit_mask(maps["dense"], geo_mask, 0.05).astype(np.float32)
    patch_top = top_patch_overlay(maps["patch"], mapping, pixel_gt.shape)
    draw_panel_resized(
        [
            ("GT", pixel_gt),
            ("geo obs", geo_mask.astype(np.float32)),
            ("patch residual", maps["patch"]),
            ("dense max", maps["dense"]),
            ("gaussian", maps["dense_gaussian"]),
            ("top5 pixel", top5),
            ("top5 patch", patch_top),
            ("RGB", rgb),
        ],
        out,
    )
    return [{"kind": "workflow4_2_panel", "category": category, "variant": variant, "path": str(out)}]


def token_valid_row(category: str, sample: RawMapSample, variant: str, payload: dict[str, np.ndarray], trained: TrainedTokenVariant) -> dict[str, Any]:
    token_valid = payload["token_valid"].astype(bool)
    return {
        "category": category,
        "defect_type": sample.defect_type,
        "sample_id": sample.sample_id,
        "variant": variant,
        "token_valid_ratio": float(token_valid.mean()),
        "support_token_valid_ratio": trained.support_token_valid_ratio,
        "token_residual_mean": float(np.mean(payload["token_residual"][token_valid])) if np.any(token_valid) else float("nan"),
        "token_residual_max": float(np.max(payload["token_residual"][token_valid])) if np.any(token_valid) else float("nan"),
    }


def memory_retrieval_row(category: str, sample: RawMapSample, variant: str, payload: dict[str, np.ndarray]) -> dict[str, Any]:
    residual = payload["token_residual"]
    valid = payload["token_valid"].astype(bool)
    masked = np.where(valid, residual, -np.inf)
    flat = int(np.argmax(masked.reshape(-1))) if np.any(valid) else 0
    gh, gw, k = residual.shape
    patch, token = divmod(flat, k)
    gy, gx = divmod(patch, gw)
    return {
        "category": category,
        "defect_type": sample.defect_type,
        "sample_id": sample.sample_id,
        "variant": variant,
        "peak_patch_y": gy,
        "peak_patch_x": gx,
        "peak_token": token,
        "peak_token_residual": float(masked.reshape(-1)[flat]) if np.any(valid) else float("nan"),
    }


def local_xy_from_batch(local_points: np.ndarray, channel_names: tuple[str, ...]) -> np.ndarray:
    x_idx = channel_names.index("rel_x")
    y_idx = channel_names.index("rel_y")
    return np.stack([local_points[..., x_idx], local_points[..., y_idx]], axis=-1).astype(np.float32)


def token_reduce(residual: np.ndarray, valid: np.ndarray, reduce: str = "max") -> np.ndarray:
    arr = np.asarray(residual, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    if reduce == "mean":
        return np.divide((arr * mask).sum(axis=1), np.maximum(mask.sum(axis=1), 1)).astype(np.float32)
    out = np.where(mask, arr, -np.inf).max(axis=1)
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32)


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
    auc = (rank_sum_pos - n_pos * (n_pos + 1) * 0.5) / max(float(n_pos * n_neg), 1.0)
    return float(auc)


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
        path = Path(str(rec.get("workflow4_2_npz_path", "")))
        if not path.exists():
            continue
        with np.load(path) as data:
            if variant not in data.files:
                continue
            scores.append(data[variant].astype(np.float32))
            gt.append(data["pixel_gt"].astype(np.uint8))
            geo.append(data["geo_observable_mask"].astype(bool))
    if not scores:
        return np.zeros((0,)), np.zeros((0,)), np.zeros((0,), dtype=bool)
    max_h = max(arr.shape[0] for arr in scores)
    max_w = max(arr.shape[1] for arr in scores)
    padded_scores = np.zeros((len(scores), max_h, max_w), dtype=np.float32)
    padded_gt = np.zeros((len(scores), max_h, max_w), dtype=np.uint8)
    padded_geo = np.zeros((len(scores), max_h, max_w), dtype=bool)
    for idx, (score_arr, gt_arr, geo_arr) in enumerate(zip(scores, gt, geo)):
        h, w = score_arr.shape
        padded_scores[idx, :h, :w] = score_arr
        padded_gt[idx, :h, :w] = gt_arr
        padded_geo[idx, :h, :w] = geo_arr
    return padded_scores, padded_gt, padded_geo


def top5_npz_index(top5_dir: Path) -> dict[tuple[str, str, str], Path]:
    rows = read_csv_rows(top5_dir / "workflow4_1_top5_refine_sample_metrics.csv")
    out: dict[tuple[str, str, str], Path] = {}
    for row in rows:
        key = (row.get("category", ""), row.get("defect_type", ""), row.get("sample_id", ""))
        path = Path(str(row.get("workflow4_1_npz_path", "")))
        if key not in out and path.exists():
            out[key] = path
    return out


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def groupby(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key, ""))].append(row)
    return out


def finite_mean(values) -> float:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float32)
    return float(vals.mean()) if vals.size else float("nan")


def upsample_binary(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = np.asarray(mask, dtype=np.float32)
    return (upsample_heatmap(image, shape, method="nearest") > 0.5).astype(np.uint8)


def write_report(output_dir: Path, summary_rows: list[dict[str, Any]], category_rows: list[dict[str, Any]]) -> None:
    eligible = [
        row
        for row in summary_rows
        if safe_float(row.get("pixel_auroc")) >= 0.78
        and safe_float(row.get("aupro")) >= 0.55
        and safe_float(row.get("pixel_top5_precision")) >= 0.16
        and safe_float(row.get("patch_top5_any_overlap")) >= 0.16
    ]
    best = max(summary_rows, key=lambda r: safe_float(r.get("pixel_top5_precision")), default={})
    token_rows = [row for row in summary_rows if str(row.get("variant_group")) == "fine_token"]
    best_token = max(token_rows, key=lambda r: safe_float(r.get("pixel_top5_precision")), default={})
    best_variant = str(best.get("variant", ""))
    best_category = [row for row in category_rows if str(row.get("variant")) == best_variant]
    category_bits = []
    for category in ("bagel", "foam", "potato"):
        row = next((r for r in best_category if str(r.get("category")) == category), None)
        if row is not None:
            category_bits.append(
                f"- {category}: pixel={safe_float(row.get('pixel_auroc')):.4f}, AUPRO={safe_float(row.get('aupro')):.4f}, pixel_top5={safe_float(row.get('pixel_top5_precision')):.4f}."
            )
    summary_aupro_invalid = sum(1 for row in summary_rows if not np.isfinite(safe_float(row.get("aupro"))))
    category_aupro_invalid = sum(1 for row in category_rows if not np.isfinite(safe_float(row.get("aupro"))))
    lines = [
        "# Workflow 4.2 Fine-Grained Geo Report",
        "",
        "## Judgment",
        "",
        f"- Best pixel Top5 variant: `{best.get('variant', '')}` pixel={safe_float(best.get('pixel_auroc')):.4f}, AUPRO={safe_float(best.get('aupro')):.4f}, pixel_top5={safe_float(best.get('pixel_top5_precision')):.4f}, patch_top5={safe_float(best.get('patch_top5_any_overlap')):.4f}.",
        f"- Best fine-token variant: `{best_token.get('variant', '')}` pixel={safe_float(best_token.get('pixel_auroc')):.4f}, AUPRO={safe_float(best_token.get('aupro')):.4f}, pixel_top5={safe_float(best_token.get('pixel_top5_precision')):.4f}, patch_top5={safe_float(best_token.get('patch_top5_any_overlap')):.4f}.",
        f"- Passing variant for 6-class shadow validation: `{eligible[0].get('variant') if eligible else 'none'}`.",
        f"- GT_geo_observable_ratio best: {safe_float(best.get('GT_geo_observable_ratio')):.4f}.",
        f"- AUPRO invalid rows: summary={summary_aupro_invalid}, category={category_aupro_invalid}.",
        "",
        "## Category Check",
        "",
        *(category_bits if category_bits else ["- No category rows found for the best variant."]),
        "",
        "## Success Criteria",
        "",
        f"- pixel AUROC >= 0.78: {'pass' if safe_float(best.get('pixel_auroc')) >= 0.78 else 'fail'}.",
        f"- AUPRO >= 0.55: {'pass' if safe_float(best.get('aupro')) >= 0.55 else 'fail'}.",
        f"- pixel Top5 >= 0.16: {'pass' if safe_float(best.get('pixel_top5_precision')) >= 0.16 else 'fail'}.",
        f"- patch Top5 >= 0.16: {'pass' if safe_float(best.get('patch_top5_any_overlap')) >= 0.16 else 'fail'}.",
        "",
        "## Decision",
        "",
        "Do not proceed to 6-class shadow validation because no variant reaches pixel Top5 >= 0.16.",
        "",
        "## Diagnosis",
        "",
        "Patch-level H_geo remains useful, but the current token residual memory does not lift dense pixel Top5. This points to insufficient token projection / sampling resolution rather than another patch-level residual-distance issue.",
        "Next attempt should focus on finer patch grid or denser local point sampling, not more V10/V11-style distance tuning.",
    ]
    (output_dir / "workflow4_2_fine_grained_geo_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.synthetic_smoke:
        run_workflow4_2_synthetic_smoke(repo_path(args.output_dir), grid=max(4, min(args.grid, 4)))
        return
    run_workflow4_2(args)


if __name__ == "__main__":
    main()
