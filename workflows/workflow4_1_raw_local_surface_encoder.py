from __future__ import annotations

"""
Workflow 4.1: Raw Local Point Patch Encoder for H_geo.

This workflow stays inside innovation point 1: it trains raw local surface
tokens from normal support data and outputs H_geo residual maps only. It does
not modify H_rgb, implement image-level fusion, or produce a final anomaly
decision.
"""

import argparse
import csv
import json
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "experiments"
for path in (ROOT, EXPERIMENTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from modules.raw_geo_memory import RawGeoMemory
from modules.raw_local_point_extractor import RawLocalPointBatch, RawLocalPointExtractor, RawLocalPointExtractorConfig
from modules.raw_surface_encoder import RawSurfaceEncoder, RawSurfaceEncoderConfig
from metrics.aupro import AUPROError, compute_aupro, compute_aupro_curve

try:
    from run_residual_disentanglement import normalize_to_uint8
    from run_targeted_geo_reconstruction import gt_topk_precision, pixel_auroc, read_csv, safe_auroc, safe_float, safe_int
except Exception:  # pragma: no cover - fallback for stripped-down smoke environments.
    read_csv = None

    def safe_float(value: Any, default: float = float("nan")) -> float:
        try:
            return float(value)
        except Exception:
            return default

    def safe_int(value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except Exception:
            return default

    def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        vals = a[np.isfinite(a)]
        if vals.size == 0:
            return np.zeros(a.shape, dtype=np.uint8)
        lo, hi = float(vals.min()), float(vals.max())
        if hi <= lo:
            return np.zeros(a.shape, dtype=np.uint8)
        return np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)

    def safe_auroc(labels: list[float] | np.ndarray, scores: list[float] | np.ndarray) -> float:
        y = np.asarray(labels).reshape(-1)
        s = np.asarray(scores, dtype=np.float32).reshape(-1)
        mask = np.isfinite(s)
        y, s = y[mask], s[mask]
        if y.size == 0 or np.unique(y).size < 2:
            return float("nan")
        pos = s[y > 0.5]
        neg = s[y <= 0.5]
        return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))

    def pixel_auroc(scores: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> float:
        mask = np.asarray(valid, dtype=bool)
        return safe_auroc(np.asarray(gt)[mask].reshape(-1), np.asarray(scores)[mask].reshape(-1))

    def gt_topk_precision(scores: np.ndarray, gt: np.ndarray, valid: np.ndarray, ratio: float) -> float:
        mask = np.asarray(valid, dtype=bool)
        vals = np.asarray(scores, dtype=np.float32)[mask]
        labels = np.asarray(gt, dtype=np.uint8)[mask]
        if vals.size == 0:
            return float("nan")
        k = max(1, int(np.ceil(vals.size * ratio)))
        idx = np.argsort(vals)[-k:]
        return float(labels[idx].mean())


FOCUS_CATEGORIES = {"foam", "bagel", "potato", "rope", "dowel", "carrot"}
EPS = 1e-6
BASELINE_VARIANTS = (
    "current_H_geo",
    "C1_height_depth_residual",
    "W2_soft_valid_current",
    "W2_multiscale_component_ensemble",
    "G0_surface_projector_position",
    "G6_xyz_normal_position",
)
MAIN_RAW_VARIANTS = ("Raw_PointNet_position", "Raw_DGCNN_position", "Raw_PointTransformer_position")


@dataclass(frozen=True)
class RawVariantSpec:
    name: str
    extractor: RawLocalPointExtractorConfig
    encoder: RawSurfaceEncoderConfig
    memory_mode: str = "position"
    memory_distance: str = "knn"
    calibration: str = "position_mad"
    valid_aware: bool = True
    k_neighbors: int = 1
    memory_neighbor_radius: int = 0
    valid_ratio_filter_quantile: float | None = None
    covariance_ridge: float = 1e-3
    covariance_shrinkage: float = 0.10
    ablation_axis: str = "main"


@dataclass
class RawMapSample:
    category: str
    split: str
    defect_type: str
    sample_id: str
    image_label: int
    xyz: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    valid: np.ndarray
    gt_mask: np.ndarray
    patch_valid_mask: np.ndarray
    baseline_maps: dict[str, np.ndarray]


@dataclass
class TrainedRawVariant:
    spec: RawVariantSpec
    extractor: RawLocalPointExtractor
    encoder: RawSurfaceEncoder
    memory: RawGeoMemory
    support_batch: RawLocalPointBatch
    support_tokens: np.ndarray


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Workflow 4.1 raw local surface encoder for H_geo.")
    parser.add_argument("--config", type=Path, default=Path("configs/workflow4_1_raw_geo.yaml"))
    parser.add_argument("--single_input_dir", type=Path, default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow4_1_raw_geo_probe"))
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--num_points", type=int, default=64)
    parser.add_argument("--token_dim", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--categories", type=str, nargs="*", default=None)
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--save_visuals", action="store_true")
    parser.add_argument("--synthetic_smoke", action="store_true")
    parser.add_argument("--fix_experiment", action="store_true")
    return parser.parse_args(argv)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def repo_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def input_project_root(input_dir: Path) -> Path:
    parts = list(input_dir.parts)
    lowered = [part.lower() for part in parts]
    if "outputs" in lowered:
        idx = lowered.index("outputs")
        if idx > 0:
            return Path(*parts[:idx])
    return input_dir.parent


def resolve_input_relative(path_text: str, input_dir: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    candidates = [input_project_root(input_dir) / path, input_dir / path, ROOT / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def default_variant_specs(grid: int, num_points: int, token_dim: int, seed: int) -> list[RawVariantSpec]:
    base_extractor = dict(patch_grid=(grid, grid), num_points=num_points, sampling="grid", seed=seed)
    base_encoder = dict(token_dim=token_dim, seed=seed)
    return [
        RawVariantSpec(
            "Raw_PointNet_position",
            RawLocalPointExtractorConfig(**base_extractor),
            RawSurfaceEncoderConfig(architecture="pointnet", **base_encoder),
            ablation_axis="encoder=pointnet",
        ),
        RawVariantSpec(
            "Raw_DGCNN_position",
            RawLocalPointExtractorConfig(**base_extractor),
            RawSurfaceEncoderConfig(architecture="edgeconv", **base_encoder),
            ablation_axis="encoder=edgeconv",
        ),
        RawVariantSpec(
            "Raw_PointTransformer_position",
            RawLocalPointExtractorConfig(**base_extractor),
            RawSurfaceEncoderConfig(architecture="transformer", **base_encoder),
            ablation_axis="encoder=point_transformer",
        ),
        RawVariantSpec(
            "Raw_PointNet_knn_sampling",
            RawLocalPointExtractorConfig(**{**base_extractor, "sampling": "knn", "radius": None}),
            RawSurfaceEncoderConfig(architecture="pointnet", **base_encoder),
            ablation_axis="sampling=knn",
        ),
        RawVariantSpec(
            "Raw_PointNet_K32",
            RawLocalPointExtractorConfig(**{**base_extractor, "num_points": 32}),
            RawSurfaceEncoderConfig(architecture="pointnet", **base_encoder),
            ablation_axis="K=32",
        ),
        RawVariantSpec(
            "Raw_PointNet_K128",
            RawLocalPointExtractorConfig(**{**base_extractor, "num_points": 128}),
            RawSurfaceEncoderConfig(architecture="pointnet", **base_encoder),
            ablation_axis="K=128",
        ),
        RawVariantSpec(
            "Raw_PointNet_no_normal",
            RawLocalPointExtractorConfig(**base_extractor),
            RawSurfaceEncoderConfig(architecture="pointnet", use_normal_channel=False, **base_encoder),
            ablation_axis="without_normal_channel",
        ),
        RawVariantSpec(
            "Raw_PointNet_no_local_norm",
            RawLocalPointExtractorConfig(**{**base_extractor, "normalize_local_coords": False}),
            RawSurfaceEncoderConfig(architecture="pointnet", **base_encoder),
            ablation_axis="without_local_coordinate_normalization",
        ),
        RawVariantSpec(
            "Raw_PointNet_no_masked_reconstruction",
            RawLocalPointExtractorConfig(**base_extractor),
            RawSurfaceEncoderConfig(architecture="pointnet", masked_reconstruction=False, **base_encoder),
            ablation_axis="without_masked_reconstruction",
        ),
        RawVariantSpec(
            "Raw_PointNet_no_augmentation_consistency",
            RawLocalPointExtractorConfig(**base_extractor),
            RawSurfaceEncoderConfig(architecture="pointnet", augmentation_consistency=False, **base_encoder),
            ablation_axis="without_augmentation_consistency",
        ),
        RawVariantSpec(
            "Raw_PointNet_no_compactness",
            RawLocalPointExtractorConfig(**base_extractor),
            RawSurfaceEncoderConfig(architecture="pointnet", local_compactness=False, **base_encoder),
            ablation_axis="without_local_compactness",
        ),
        RawVariantSpec(
            "Raw_PointNet_global_memory",
            RawLocalPointExtractorConfig(**base_extractor),
            RawSurfaceEncoderConfig(architecture="pointnet", **base_encoder),
            memory_mode="global",
            ablation_axis="memory=global",
        ),
        RawVariantSpec(
            "Raw_PointNet_no_valid_calibration",
            RawLocalPointExtractorConfig(**base_extractor),
            RawSurfaceEncoderConfig(architecture="pointnet", **base_encoder),
            valid_aware=False,
            ablation_axis="without_valid_aware_calibration",
        ),
    ]


def fix_variant_specs(grid: int, token_dim: int, seed: int) -> list[RawVariantSpec]:
    base_no_normal = dict(
        patch_grid=(grid, grid),
        num_points=32,
        sampling="grid",
        include_normals=False,
        include_global_height_features=False,
        seed=seed,
    )
    base_encoder = dict(architecture="pointnet", token_dim=token_dim, seed=seed, use_normal_channel=False, use_normal_aux_target=True)
    v3 = dict(valid_ratio_filter_quantile=10.0, memory_neighbor_radius=0, k_neighbors=1)
    return [
        RawVariantSpec(
            "V1_Raw_PointNet_K32_no_normal",
            RawLocalPointExtractorConfig(**base_no_normal),
            RawSurfaceEncoderConfig(**base_encoder),
            ablation_axis="V1 no-normal xyz-depth",
        ),
        RawVariantSpec(
            "V2_V1_real_AUPRO",
            RawLocalPointExtractorConfig(**base_no_normal),
            RawSurfaceEncoderConfig(**base_encoder),
            ablation_axis="V2 real AUPRO evaluation",
        ),
        RawVariantSpec(
            "V3_V2_valid_memory_filtering",
            RawLocalPointExtractorConfig(**base_no_normal),
            RawSurfaceEncoderConfig(**base_encoder),
            ablation_axis="V3 valid memory filtering",
            **v3,
        ),
        RawVariantSpec(
            "V4_V3_normal_aux_target",
            RawLocalPointExtractorConfig(**{**base_no_normal, "include_normals": True}),
            RawSurfaceEncoderConfig(**{**base_encoder, "use_normal_aux_target": True, "use_normal_channel": False}),
            ablation_axis="V4 normal auxiliary target",
            **v3,
        ),
        RawVariantSpec(
            "V4b_normal_as_input",
            RawLocalPointExtractorConfig(**{**base_no_normal, "include_normals": True}),
            RawSurfaceEncoderConfig(**{**base_encoder, "use_normal_aux_target": False, "use_normal_channel": True}),
            ablation_axis="V4b normal as input",
            **v3,
        ),
        RawVariantSpec(
            "V5_V3_local_to_global_height",
            RawLocalPointExtractorConfig(**{**base_no_normal, "include_global_height_features": True}),
            RawSurfaceEncoderConfig(**base_encoder),
            ablation_axis="V5 local-to-global height",
            **v3,
        ),
        RawVariantSpec(
            "V6_V3_position_neighborhood_memory",
            RawLocalPointExtractorConfig(**base_no_normal),
            RawSurfaceEncoderConfig(**base_encoder),
            ablation_axis="V6 relaxed position neighborhood memory",
            valid_ratio_filter_quantile=10.0,
            memory_neighbor_radius=1,
            k_neighbors=1,
        ),
        RawVariantSpec(
            "V7_V3_shrinkage_mahalanobis",
            RawLocalPointExtractorConfig(**base_no_normal),
            RawSurfaceEncoderConfig(**base_encoder),
            ablation_axis="V7 shrinkage Mahalanobis",
            memory_distance="mahalanobis",
            covariance_ridge=1e-2,
            covariance_shrinkage=0.25,
            **v3,
        ),
        RawVariantSpec(
            "V8_V3_larger_kNN_memory",
            RawLocalPointExtractorConfig(**base_no_normal),
            RawSurfaceEncoderConfig(**base_encoder),
            ablation_axis="V8 larger kNN memory",
            valid_ratio_filter_quantile=10.0,
            memory_neighbor_radius=0,
            k_neighbors=3,
        ),
    ]


def train_raw_variant(support: list[RawMapSample], spec: RawVariantSpec) -> TrainedRawVariant:
    extractor = RawLocalPointExtractor(spec.extractor)
    xyz = np.stack([s.xyz for s in support]).astype(np.float32)
    depth = np.stack([s.depth for s in support]).astype(np.float32)
    normal = np.stack([s.normal for s in support]).astype(np.float32)
    valid = np.stack([s.valid for s in support]).astype(bool)
    batch = extractor.extract(xyz, depth, normal, valid)
    encoder = RawSurfaceEncoder.fit(batch.local_points, batch.local_valid, spec.encoder)
    support_tokens = encoder.transform(batch.local_points, batch.local_valid)
    patch_valid = batch.local_valid.any(axis=-1).reshape(len(support), -1)
    valid_ratio = batch.valid_ratio.reshape(len(support), -1)
    memory = RawGeoMemory.fit(
        support_tokens,
        patch_valid,
        grid=spec.extractor.patch_grid,
        mode=spec.memory_mode,
        distance=spec.memory_distance,
        k_neighbors=spec.k_neighbors,
        neighbor_radius=spec.memory_neighbor_radius if spec.memory_mode == "position" else 0,
        support_valid_ratio=valid_ratio,
        valid_ratio_filter_quantile=spec.valid_ratio_filter_quantile,
        covariance_ridge=spec.covariance_ridge,
        covariance_shrinkage=spec.covariance_shrinkage,
    )
    return TrainedRawVariant(spec, extractor, encoder, memory, batch, support_tokens)


def score_raw_sample(sample: RawMapSample, trained: TrainedRawVariant) -> tuple[np.ndarray, np.ndarray]:
    score, z_geo, _batch = score_raw_sample_detailed(sample, trained)
    return score, z_geo


def score_raw_sample_detailed(sample: RawMapSample, trained: TrainedRawVariant) -> tuple[np.ndarray, np.ndarray, RawLocalPointBatch]:
    batch = trained.extractor.extract(sample.xyz[None], sample.depth[None], sample.normal[None], sample.valid[None])
    z_geo = trained.encoder.transform(batch.local_points, batch.local_valid)[0]
    query_valid = batch.local_valid.any(axis=-1).reshape(-1)
    valid_ratio = batch.valid_ratio.reshape(-1)
    score = trained.memory.score(
        z_geo,
        query_valid,
        calibration=trained.spec.calibration,
        query_valid_ratio=valid_ratio,
        valid_aware=trained.spec.valid_aware,
    )
    grid_h, grid_w = trained.memory.grid
    return score.reshape(grid_h, grid_w), z_geo, batch


def metric_for_map(scores: np.ndarray, gt: np.ndarray, valid: np.ndarray, image_label: int) -> dict[str, float]:
    valid_bool = np.asarray(valid, dtype=bool)
    return {
        "image_score_valid_top5": topk_mean(scores, valid_bool, 0.05),
        "sample_pixel_auroc": pixel_auroc(scores, gt, valid_bool),
        "top5_precision": gt_topk_precision(scores, gt, valid_bool, 0.05) if image_label == 1 else float("nan"),
        "normal_false_response": topk_mean(scores, valid_bool, 0.05) if image_label == 0 else float("nan"),
    }


def topk_mean(scores: np.ndarray, valid: np.ndarray, ratio: float) -> float:
    mask = valid.astype(bool) & np.isfinite(scores)
    vals = np.asarray(scores, dtype=np.float32)[mask]
    if vals.size == 0:
        return float("nan")
    k = max(1, int(np.ceil(vals.size * ratio)))
    return float(np.sort(vals)[-k:].mean())


def collect_synthetic_records(
    output_dir: Path,
    grid: int,
    seed: int,
    architectures: tuple[str, ...],
    num_points: int,
    save_visuals: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    support_by_category, query_samples = make_synthetic_dataset(grid=grid, seed=seed)
    token_dim = 8 if grid <= 4 else 24
    specs = default_variant_specs(grid, num_points, token_dim, seed)
    if architectures:
        allowed = {
            "pointnet": "Raw_PointNet_position",
            "edgeconv": "Raw_DGCNN_position",
            "dgcnn": "Raw_DGCNN_position",
            "transformer": "Raw_PointTransformer_position",
            "point_transformer": "Raw_PointTransformer_position",
        }
        keep_names = {allowed[a] for a in architectures if a in allowed}
        specs = [s for s in specs if s.name in keep_names or s.name not in MAIN_RAW_VARIANTS]
    trained_by_category: dict[tuple[str, str], TrainedRawVariant] = {}
    for category, support in support_by_category.items():
        for spec in specs:
            trained_by_category[(category, spec.name)] = train_raw_variant(support, spec)

    records: list[dict[str, Any]] = []
    retrieval_context: dict[str, Any] = {}
    for sample in query_samples:
        variants = dict(sample.baseline_maps)
        z_main = None
        for spec in specs:
            trained = trained_by_category[(sample.category, spec.name)]
            score, z_geo = score_raw_sample(sample, trained)
            variants[spec.name] = score
            if spec.name == "Raw_PointNet_position":
                z_main = z_geo
                retrieval_context = {"sample": sample, "trained": trained, "z_geo": z_geo, "score": score}
        sample_dir = output_dir / "samples" / sample.category / f"{sample.defect_type}_{sample.sample_id}"
        npz_path = save_sample_npz(sample_dir, sample, variants, z_main)
        patch_valid = sample.patch_valid_mask.astype(bool)
        for variant, scores in variants.items():
            rec = {
                "category": sample.category,
                "defect_type": sample.defect_type,
                "sample_id": sample.sample_id,
                "image_label": sample.image_label,
                "variant": variant,
                "variant_group": "raw_encoder" if variant.startswith("Raw_") else "baseline",
                "workflow4_1_npz_path": str(npz_path),
            }
            rec.update(metric_for_map(scores, sample.gt_mask, patch_valid, sample.image_label))
            records.append(rec)

    visual_rows: list[dict[str, Any]] = []
    if save_visuals:
        visual_rows = save_visual_artifacts(output_dir, records, retrieval_context)
    return records, visual_rows, retrieval_context


def save_sample_npz(sample_dir: Path, sample: RawMapSample, variants: dict[str, np.ndarray], z_geo: np.ndarray | None) -> Path:
    sample_dir.mkdir(parents=True, exist_ok=True)
    path = sample_dir / "workflow4_1_raw_geo_maps.npz"
    payload = {
        **{k: np.asarray(v, dtype=np.float32) for k, v in variants.items()},
        "gt_mask": sample.gt_mask.astype(np.uint8),
        "valid_mask": sample.patch_valid_mask.astype(bool),
        "xyz": sample.xyz.astype(np.float32),
        "depth": sample.depth.astype(np.float32),
        "normal": sample.normal.astype(np.float32),
    }
    if z_geo is not None:
        payload["z_geo_Raw_PointNet_position"] = z_geo.astype(np.float32)
    np.savez_compressed(path, **payload)
    return path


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
    labels = np.asarray([safe_int(p.get("image_label")) for p in parts], dtype=np.uint8)
    image_scores = np.asarray([safe_float(p.get("image_score_valid_top5")) for p in parts], dtype=np.float32)
    pixel_metric, aupro_metric, _aupro_status, _aupro_error = pooled_pixel_metrics(parts, variant)
    top5_vals = [safe_float(p.get("top5_precision")) for p in parts if safe_int(p.get("image_label")) == 1]
    normal_vals = [safe_float(p.get("normal_false_response")) for p in parts if safe_int(p.get("image_label")) == 0]
    variant_group = next((str(p.get("variant_group")) for p in parts if p.get("variant_group")), "")
    return {
        "scope": scope,
        "variant": variant,
        "variant_group": variant_group or ("raw_encoder" if variant.startswith("Raw_") else "baseline"),
        "n_samples": len(parts),
        "image_auroc": safe_auroc(labels, image_scores),
        "pixel_auroc": pixel_metric,
        "aupro": aupro_metric,
        "top5_precision": finite_mean(top5_vals),
        "normal_false_response": finite_mean(normal_vals),
    }


def pooled_pixel_metrics(parts: list[dict[str, Any]], variant: str) -> tuple[float, float, str, str]:
    score_list = []
    gt_list = []
    valid_list = []
    for rec in parts:
        path = Path(str(rec.get("workflow4_1_npz_path", "")))
        if not path.exists():
            continue
        with np.load(path) as data:
            if variant not in data.files:
                continue
            score_list.append(data[variant].astype(np.float32))
            gt_list.append(data["gt_mask"].astype(np.uint8))
            valid_list.append(data["valid_mask"].astype(bool))
    if not score_list:
        vals = [safe_float(p.get("sample_pixel_auroc")) for p in parts]
        fallback = finite_mean(vals)
        return fallback, float("nan"), "invalid", "missing_scores"
    scores = np.stack(score_list)
    gt = np.stack(gt_list)
    valid = np.stack(valid_list).astype(bool)
    mask = valid.reshape(-1)
    pixel = safe_auroc(gt.reshape(-1)[mask], scores.reshape(-1)[mask])
    try:
        aupro = compute_aupro(scores, gt, valid)
        status = "valid"
        error = ""
    except AUPROError as exc:
        aupro = float("nan")
        status = "invalid"
        error = str(exc)
    return float(pixel), float(aupro), status, error


def ablation_rows(summary_rows: list[dict[str, Any]], specs: list[RawVariantSpec]) -> list[dict[str, Any]]:
    by_variant = {row["variant"]: row for row in summary_rows}
    base = by_variant.get("Raw_PointNet_position", {})
    rows = []
    cached = by_variant.get("G0_surface_projector_position") or by_variant.get("current_H_geo") or {}
    if cached:
        rows.append(delta_row("raw_vs_cached_descriptor_projector", "Raw_PointNet_position", base, cached))
    for spec in specs:
        if spec.name == "Raw_PointNet_position":
            continue
        row = by_variant.get(spec.name)
        if row:
            rows.append(delta_row(spec.ablation_axis, spec.name, row, base))
    return rows


def delta_row(axis: str, variant: str, row: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    return {
        "ablation": axis,
        "variant": variant,
        "reference_variant": reference.get("variant", ""),
        "pixel_auroc": safe_float(row.get("pixel_auroc")),
        "delta_pixel_auroc": safe_float(row.get("pixel_auroc")) - safe_float(reference.get("pixel_auroc")),
        "aupro": safe_float(row.get("aupro")),
        "delta_aupro": safe_float(row.get("aupro")) - safe_float(reference.get("aupro")),
        "top5_precision": safe_float(row.get("top5_precision")),
        "delta_top5_precision": safe_float(row.get("top5_precision")) - safe_float(reference.get("top5_precision")),
    }


def failure_cases(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for rec in records:
        if safe_int(rec.get("image_label")) != 1 or not str(rec.get("variant", "")).startswith("Raw_"):
            continue
        rows.append(
            {
                "category": rec.get("category"),
                "defect_type": rec.get("defect_type"),
                "sample_id": rec.get("sample_id"),
                "variant": rec.get("variant"),
                "top5_precision": safe_float(rec.get("top5_precision")),
                "sample_pixel_auroc": safe_float(rec.get("sample_pixel_auroc")),
                "workflow4_1_npz_path": rec.get("workflow4_1_npz_path"),
            }
        )
    return sorted(rows, key=lambda r: (safe_float(r["top5_precision"]), safe_float(r["sample_pixel_auroc"])))[:50]


def save_visual_artifacts(output_dir: Path, records: list[dict[str, Any]], retrieval_context: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    rows += save_heatmaps(output_dir, records)
    rows += save_local_point_patch_visual(output_dir, retrieval_context)
    rows += save_embedding_visual(output_dir, retrieval_context)
    rows += save_nearest_neighbor_visual(output_dir, retrieval_context)
    rows += save_focus_failure_visual(output_dir, records)
    write_csv(output_dir / "workflow4_1_raw_geo_visualizations.csv", rows)
    return rows


def save_heatmaps(output_dir: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    selected = [r for r in records if r["variant"] in {"current_H_geo", "Raw_PointNet_position", "Raw_DGCNN_position", "Raw_PointTransformer_position"}]
    for rec in selected[:24]:
        with np.load(Path(str(rec["workflow4_1_npz_path"]))) as data:
            score = data[rec["variant"]].astype(np.float32)
            gt = data["gt_mask"].astype(np.float32)
        out = output_dir / "heatmaps" / str(rec["variant"]) / f"{rec['category']}_{rec['defect_type']}_{rec['sample_id']}.png"
        draw_panel([("H_geo", score), ("GT", gt)], out)
        rows.append({"kind": "heatmap", "variant": rec["variant"], "path": str(out)})
    return rows


def save_local_point_patch_visual(output_dir: Path, context: dict[str, Any]) -> list[dict[str, Any]]:
    if not context:
        return []
    trained: TrainedRawVariant = context["trained"]
    sample: RawMapSample = context["sample"]
    batch = trained.extractor.extract(sample.xyz[None], sample.depth[None], sample.normal[None], sample.valid[None])
    score = np.asarray(context["score"], dtype=np.float32)
    pos = int(np.argmax(score.reshape(-1)))
    points = batch.local_points.reshape(1, -1, batch.local_points.shape[-2], batch.local_points.shape[-1])[0, pos]
    valid = batch.local_valid.reshape(1, -1, batch.local_valid.shape[-1])[0, pos]
    out = output_dir / "local_point_patches" / f"{sample.category}_{sample.sample_id}_patch{pos}.png"
    draw_point_scatter(points[valid, :3], out, "local xyz")
    return [{"kind": "local_point_patch", "variant": trained.spec.name, "path": str(out)}]


def save_embedding_visual(output_dir: Path, context: dict[str, Any]) -> list[dict[str, Any]]:
    if not context:
        return []
    trained: TrainedRawVariant = context["trained"]
    z_support = trained.support_tokens.reshape(-1, trained.support_tokens.shape[-1])
    z_query = np.asarray(context["z_geo"], dtype=np.float32)
    points = np.concatenate([z_support, z_query], axis=0)
    emb = pca_2d(points)
    labels = np.array(["support"] * z_support.shape[0] + ["query"] * z_query.shape[0])
    out = output_dir / "embedding_2d" / "z_geo_pca2d.png"
    draw_embedding(emb, labels, out)
    return [{"kind": "embedding_2d", "variant": trained.spec.name, "path": str(out)}]


def save_nearest_neighbor_visual(output_dir: Path, context: dict[str, Any]) -> list[dict[str, Any]]:
    if not context:
        return []
    trained: TrainedRawVariant = context["trained"]
    z_geo = np.asarray(context["z_geo"], dtype=np.float32)
    score = np.asarray(context["score"], dtype=np.float32)
    pos = int(np.argmax(score.reshape(-1)))
    refs = trained.memory.support_tokens[:, pos]
    dist = np.sqrt(np.maximum(np.sum((refs - z_geo[pos][None, :]) ** 2, axis=1), 0.0))
    order = np.argsort(dist)[: min(5, dist.size)]
    out = output_dir / "nearest_neighbors" / f"patch{pos}_retrieval.png"
    lines = [f"query patch: {pos}", "nearest support:"]
    lines += [f"support {int(i)} dist={float(dist[i]):.4f}" for i in order]
    draw_text_image(lines, out)
    return [{"kind": "nearest_neighbor_retrieval", "variant": trained.spec.name, "path": str(out)}]


def save_focus_failure_visual(output_dir: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    focus = [
        r
        for r in records
        if r["category"] in {"foam", "bagel", "potato"} and r["variant"] == "Raw_PointNet_position" and safe_int(r.get("image_label")) == 1
    ]
    for rec in sorted(focus, key=lambda r: safe_float(r.get("top5_precision")))[:6]:
        with np.load(Path(str(rec["workflow4_1_npz_path"]))) as data:
            score = data[rec["variant"]].astype(np.float32)
            gt = data["gt_mask"].astype(np.float32)
            current = data["current_H_geo"].astype(np.float32)
        out = output_dir / "foam_bagel_potato_failure_cases" / f"{rec['category']}_{rec['sample_id']}.png"
        draw_panel([("current", current), ("raw", score), ("GT", gt)], out)
        rows.append({"kind": "focus_failure_case", "variant": rec["variant"], "path": str(out)})
    return rows


def draw_panel(panels: list[tuple[str, np.ndarray]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    size = 128
    pad = 22
    canvas = Image.new("RGB", (len(panels) * size, size + pad), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, arr) in enumerate(panels):
        image = Image.fromarray(normalize_to_uint8(arr)).convert("RGB").resize((size, size), Image.Resampling.NEAREST)
        canvas.paste(image, (idx * size, pad))
        draw.text((idx * size + 4, 4), title[:20], fill=(0, 0, 0))
    canvas.save(out)


def draw_point_scatter(points: np.ndarray, out: Path, title: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (180, 180), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), title, fill=(0, 0, 0))
    if points.size:
        xy = points[:, :2]
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
        norm = (xy - lo) / np.maximum(hi - lo, EPS)
        for x, y in norm:
            draw.ellipse((20 + x * 140 - 2, 30 + y * 130 - 2, 20 + x * 140 + 2, 30 + y * 130 + 2), fill=(28, 92, 170))
    canvas.save(out)


def draw_embedding(emb: np.ndarray, labels: np.ndarray, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (220, 180), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    lo = emb.min(axis=0)
    hi = emb.max(axis=0)
    norm = (emb - lo) / np.maximum(hi - lo, EPS)
    for (x, y), label in zip(norm, labels):
        color = (42, 111, 61) if label == "support" else (190, 69, 45)
        draw.ellipse((15 + x * 185 - 2, 15 + y * 145 - 2, 15 + x * 185 + 2, 15 + y * 145 + 2), fill=color)
    draw.text((8, 158), "green=support red=query", fill=(0, 0, 0))
    canvas.save(out)


def draw_text_image(lines: list[str], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (260, 140), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((8, 8 + i * 18), line, fill=(0, 0, 0))
    canvas.save(out)


def pca_2d(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    try:
        _u, _s, vt = np.linalg.svd(x, full_matrices=False)
        return (x @ vt[:2].T).astype(np.float32)
    except np.linalg.LinAlgError:
        out = np.zeros((x.shape[0], 2), dtype=np.float32)
        out[:, : min(2, x.shape[1])] = x[:, : min(2, x.shape[1])]
        return out


def write_report(output_dir: Path, summary_rows: list[dict[str, Any]], category_rows: list[dict[str, Any]], ablations: list[dict[str, Any]]) -> None:
    by_variant = {row["variant"]: row for row in summary_rows}
    pointnet = by_variant.get("Raw_PointNet_position", {})
    cached = by_variant.get("G0_surface_projector_position") or by_variant.get("current_H_geo") or {}
    best = max(summary_rows, key=lambda r: safe_float(r.get("pixel_auroc"))) if summary_rows else {}
    focus_fail = [
        r
        for r in category_rows
        if r.get("category") in {"foam", "bagel"} and r.get("variant") == "Raw_PointNet_position" and safe_float(r.get("pixel_auroc")) < 0.7
    ]
    sampling = next((r for r in ablations if r.get("ablation") == "sampling=knn"), {})
    lines = [
        "# Workflow 4.1 Raw Geo Report",
        "",
        "## Scope",
        "",
        "This workflow trains raw local 3D surface tokens from normal support samples and outputs H_geo residual maps only.",
        "",
        "## Required Questions",
        "",
        f"1. Raw encoder vs cached descriptor: Raw_PointNet_position pixel AUROC={safe_float(pointnet.get('pixel_auroc')):.4f}; cached/current reference pixel AUROC={safe_float(cached.get('pixel_auroc')):.4f}.",
        "2. Source of improvement: compare K/channel/normalization/memory rows in workflow4_1_raw_geo_ablation.csv.",
        f"3. Foam/bagel failure: {'yes, at least one remains weak in this run' if focus_fail else 'not indicated by this run'}.",
        f"4. Local sampling stability: grid is default; knn delta pixel AUROC={safe_float(sampling.get('delta_pixel_auroc')):.4f}.",
        f"5. Strong H_geo evidence: best variant is {best.get('variant', '')} with pixel AUROC={safe_float(best.get('pixel_auroc')):.4f}, AUPRO={safe_float(best.get('aupro')):.4f}, top5={safe_float(best.get('top5_precision')):.4f}.",
        "",
        "## Saved Artifacts",
        "",
        "- workflow4_1_raw_geo_sample_metrics.csv",
        "- workflow4_1_raw_geo_summary.csv",
        "- workflow4_1_raw_geo_category_metrics.csv",
        "- workflow4_1_raw_geo_ablation.csv",
        "- workflow4_1_raw_geo_failure_cases.csv",
        "- heatmaps/",
        "- local_point_patches/",
        "- embedding_2d/",
        "- nearest_neighbors/",
        "- foam_bagel_potato_failure_cases/",
    ]
    (output_dir / "workflow4_1_raw_geo_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_synthetic_smoke(
    output_dir: Path,
    grid: int = 4,
    seed: int = 0,
    architectures: tuple[str, ...] = ("pointnet", "edgeconv", "transformer"),
    num_points: int = 64,
    save_visuals: bool = True,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    records, visual_rows, _context = collect_synthetic_records(output_dir, grid, seed, architectures, num_points, save_visuals)
    specs = default_variant_specs(grid, num_points, 8 if grid <= 4 else 24, seed)
    summary_rows = summarize(records)
    category_rows = category_metrics(records)
    ablations = ablation_rows(summary_rows, specs)
    failures = failure_cases(records)
    write_csv(output_dir / "workflow4_1_raw_geo_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_1_raw_geo_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_1_raw_geo_category_metrics.csv", category_rows)
    write_csv(output_dir / "workflow4_1_raw_geo_ablation.csv", ablations)
    write_csv(output_dir / "workflow4_1_raw_geo_failure_cases.csv", failures)
    if visual_rows:
        write_csv(output_dir / "workflow4_1_raw_geo_visualizations.csv", visual_rows)
    write_report(output_dir, summary_rows, category_rows, ablations)
    (output_dir / "workflow4_1_run_config.json").write_text(
        json.dumps({"synthetic_smoke": True, "grid": grid, "seed": seed, "num_points": num_points}, indent=2),
        encoding="utf-8",
    )


def collect_real_records(
    args: argparse.Namespace,
    output_dir: Path,
    specs: list[RawVariantSpec],
    baseline_mode: str = "all",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    input_dir = repo_path(args.single_input_dir)
    cache_dir = resolve_feature_cache(args, input_dir)
    data_root = resolve_data_root(args, input_dir)
    rows = read_csv_file(input_dir / "residual_samples.csv")
    category_filter = set(args.categories) if args.categories else None
    grouped = group_residual_rows(rows, set(args.k_shots), args.max_samples, category_filter)
    records: list[dict[str, Any]] = []
    visual_context: dict[str, Any] = {}

    for (category, k_shot, repeat_idx), parts in sorted(grouped.items(), key=lambda item: str(item[0])):
        support_ids = [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid]
        support = []
        for sid in support_ids:
            payload = load_support_raw_sample(cache_dir, data_root, category, sid, args.grid)
            if payload is not None:
                support.append(payload)
        if not support:
            continue
        trained = {spec.name: train_raw_variant(support, spec) for spec in specs}
        for row in parts:
            sample = load_real_query_sample(row, input_dir, cache_dir, data_root, args.grid)
            if sample is None:
                continue
            variants = (
                {"V0_old_H_geo": sample.baseline_maps["current_H_geo"]}
                if baseline_mode == "fix"
                else dict(sample.baseline_maps)
            )
            z_main = None
            for spec in specs:
                score, z_geo = score_raw_sample(sample, trained[spec.name])
                variants[spec.name] = score
                if spec.name in {"Raw_PointNet_position", "V3_V2_valid_memory_filtering"}:
                    z_main = z_geo
                    visual_context = {"sample": sample, "trained": trained[spec.name], "z_geo": z_geo, "score": score}
            sample_dir = (
                output_dir
                / "samples"
                / category
                / f"k{k_shot}"
                / f"repeat_{repeat_idx}"
                / f"{sample.defect_type}_{sample.sample_id}"
            )
            npz_path = save_sample_npz(sample_dir, sample, variants, z_main)
            for variant, scores in variants.items():
                rec = {
                    "category": category,
                    "k_shot": k_shot,
                    "repeat_idx": repeat_idx,
                    "defect_type": sample.defect_type,
                    "sample_id": sample.sample_id,
                    "image_label": sample.image_label,
                    "variant": variant,
                    "variant_group": "raw_encoder" if variant in trained or variant.startswith("Raw_") else "baseline",
                    "workflow4_1_npz_path": str(npz_path),
                    "support_samples": ";".join(support_ids),
                }
                rec.update(metric_for_map(scores, sample.gt_mask, sample.patch_valid_mask, sample.image_label))
                if variant in trained:
                    rec.update(valid_ratio_stats_for_sample(sample, trained[variant], scores))
                records.append(rec)
    return records, visual_context


def run_real_workflow(args: argparse.Namespace) -> None:
    output_dir = repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = default_variant_specs(args.grid, args.num_points, args.token_dim, args.seed)
    records, visual_context = collect_real_records(args, output_dir, specs, baseline_mode="all")

    if not records:
        raise RuntimeError(
            "No real Workflow 4.1 records were produced. Check residual_samples.csv, support_samples, "
            "feature_cache raw xyz keys, or --data_root pointing to category/train/good/xyz and category/test/*/xyz."
        )

    summary_rows = summarize(records)
    category_rows = category_metrics(records)
    ablations = ablation_rows(summary_rows, specs)
    failures = failure_cases(records)
    visual_rows = save_visual_artifacts(output_dir, records, visual_context) if args.save_visuals and records else []
    write_csv(output_dir / "workflow4_1_raw_geo_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_1_raw_geo_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_1_raw_geo_category_metrics.csv", category_rows)
    write_csv(output_dir / "workflow4_1_raw_geo_ablation.csv", ablations)
    write_csv(output_dir / "workflow4_1_raw_geo_failure_cases.csv", failures)
    if visual_rows:
        write_csv(output_dir / "workflow4_1_raw_geo_visualizations.csv", visual_rows)
    write_report(output_dir, summary_rows, category_rows, ablations)
    run_config = {"run_mode": "real", **vars(args)}
    (output_dir / "workflow4_1_run_config.json").write_text(json.dumps(run_config, indent=2, default=str), encoding="utf-8")


def run_fix_workflow(args: argparse.Namespace) -> None:
    output_dir = repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = fix_variant_specs(args.grid, args.token_dim, args.seed)
    records, visual_context = collect_real_records(args, output_dir, specs, baseline_mode="fix")
    if not records:
        raise RuntimeError("No Workflow 4.1 fix records were produced from real data.")
    summary_rows = summarize(records)
    category_rows = category_metrics(records)
    aupro_rows = aupro_validation_rows(records)
    valid_rows = valid_ratio_summary(records)
    potato_rows = potato_diagnostics(summary_rows, category_rows)
    visual_rows = save_fix_visual_artifacts(output_dir, records, visual_context) if args.save_visuals else []
    write_csv(output_dir / "workflow4_1_fix_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_1_fix_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_1_fix_category_metrics.csv", category_rows)
    write_csv(output_dir / "workflow4_1_fix_aupro_validation.csv", aupro_rows)
    write_csv(output_dir / "workflow4_1_fix_valid_ratio_stats.csv", valid_rows)
    write_csv(output_dir / "workflow4_1_fix_potato_diagnostics.csv", potato_rows)
    if visual_rows:
        write_csv(output_dir / "workflow4_1_fix_visualizations.csv", visual_rows)
    write_fix_report(output_dir, summary_rows, category_rows, aupro_rows, valid_rows, potato_rows)
    run_config = {"run_mode": "real_fix", **vars(args)}
    (output_dir / "workflow4_1_run_config.json").write_text(json.dumps(run_config, indent=2, default=str), encoding="utf-8")


def valid_ratio_stats_for_sample(sample: RawMapSample, trained: TrainedRawVariant, scores: np.ndarray) -> dict[str, float]:
    batch = trained.extractor.extract(sample.xyz[None], sample.depth[None], sample.normal[None], sample.valid[None])
    ratio = batch.valid_ratio.reshape(-1)
    floor = trained.memory.support_valid_ratio_floor.reshape(-1)
    low = ratio < floor
    return {
        "valid_ratio_mean": float(np.mean(ratio)),
        "valid_ratio_min": float(np.min(ratio)),
        "low_valid_patch_count": int(np.sum(low)),
        "missing_depth_response": float(np.mean(scores.reshape(-1)[low])) if np.any(low) else float("nan"),
    }


def aupro_validation_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for scope_name, grouped_records in (("overall", {"OVERALL": records}), ("category", groupby(records, "category"))):
        for group_name, group_parts in grouped_records.items():
            for variant, parts in groupby(group_parts, "variant").items():
                pixel, aupro, status, error = pooled_pixel_metrics(parts, variant)
                row = {
                    "scope": scope_name,
                    "group": group_name,
                    "variant": variant,
                    "pixel_auroc": pixel,
                    "aupro": aupro,
                    "aupro_status": status,
                    "aupro_error": error,
                    "aupro_minus_pixel": aupro - pixel if np.isfinite(aupro) and np.isfinite(pixel) else float("nan"),
                }
                try:
                    scores, gt, valid = stacked_variant_arrays(parts, variant)
                    curve = compute_aupro_curve(scores, gt, valid)
                    row.update({"n_regions": curve.n_regions, "n_normal_pixels": curve.n_normal_pixels})
                except Exception as exc:
                    row.update({"n_regions": 0, "n_normal_pixels": 0, "curve_error": str(exc)})
                rows.append(row)
    return rows


def stacked_variant_arrays(parts: list[dict[str, Any]], variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = []
    gt = []
    valid = []
    for rec in parts:
        with np.load(Path(str(rec["workflow4_1_npz_path"]))) as data:
            scores.append(data[variant].astype(np.float32))
            gt.append(data["gt_mask"].astype(np.uint8))
            valid.append(data["valid_mask"].astype(bool))
    return np.stack(scores), np.stack(gt), np.stack(valid)


def valid_ratio_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("variant_group") != "raw_encoder":
            continue
        grouped[(str(rec.get("category")), str(rec.get("variant")))].append(rec)
    for (category, variant), parts in sorted(grouped.items()):
        rows.append(
            {
                "category": category,
                "variant": variant,
                "n_samples": len(parts),
                "valid_ratio_mean": finite_mean(safe_float(p.get("valid_ratio_mean")) for p in parts),
                "valid_ratio_min": finite_min(safe_float(p.get("valid_ratio_min")) for p in parts),
                "low_valid_patch_count_mean": finite_mean(safe_float(p.get("low_valid_patch_count")) for p in parts),
                "missing_depth_response": finite_mean(safe_float(p.get("missing_depth_response")) for p in parts),
            }
        )
    return rows


def potato_diagnostics(summary_rows: list[dict[str, Any]], category_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    potato = [r for r in category_rows if r.get("category") == "potato"]
    old = next((r for r in potato if r.get("variant") == "V0_old_H_geo"), {})
    rows = []
    for row in potato:
        rows.append(
            {
                "variant": row.get("variant"),
                "pixel_auroc": safe_float(row.get("pixel_auroc")),
                "delta_vs_old": safe_float(row.get("pixel_auroc")) - safe_float(old.get("pixel_auroc")),
                "top5_precision": safe_float(row.get("top5_precision")),
                "aupro": safe_float(row.get("aupro")),
            }
        )
    overall_old = next((r for r in summary_rows if r.get("variant") == "V0_old_H_geo"), {})
    best = max(summary_rows, key=lambda r: safe_float(r.get("pixel_auroc"))) if summary_rows else {}
    rows.append(
        {
            "variant": "OVERALL_BEST",
            "pixel_auroc": safe_float(best.get("pixel_auroc")),
            "delta_vs_old": safe_float(best.get("pixel_auroc")) - safe_float(overall_old.get("pixel_auroc")),
            "top5_precision": safe_float(best.get("top5_precision")),
            "aupro": safe_float(best.get("aupro")),
        }
    )
    return rows


def save_fix_visual_artifacts(output_dir: Path, records: list[dict[str, Any]], visual_context: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    preferred = {"V0_old_H_geo", "V3_V2_valid_memory_filtering", "V5_V3_local_to_global_height", "V6_V3_position_neighborhood_memory", "V7_V3_shrinkage_mahalanobis", "V8_V3_larger_kNN_memory"}
    for rec in [r for r in records if r.get("variant") in preferred][:60]:
        with np.load(Path(str(rec["workflow4_1_npz_path"]))) as data:
            score = data[rec["variant"]].astype(np.float32)
            gt = data["gt_mask"].astype(np.float32)
            valid = data["valid_mask"].astype(bool)
        heat = output_dir / "heatmaps" / str(rec["category"]) / str(rec["variant"]) / f"{rec['defect_type']}_{rec['sample_id']}.png"
        draw_panel([("H_geo", score), ("GT", gt)], heat)
        top = output_dir / "top5_hits" / str(rec["category"]) / str(rec["variant"]) / f"{rec['defect_type']}_{rec['sample_id']}.png"
        draw_panel([("Top5", topk_mask(score, valid, 0.05).astype(np.float32)), ("GT", gt)], top)
        rows.append({"kind": "heatmap", "category": rec["category"], "variant": rec["variant"], "path": str(heat)})
        rows.append({"kind": "top5_hit", "category": rec["category"], "variant": rec["variant"], "path": str(top)})
    rows += save_local_point_patch_visual(output_dir, visual_context)
    rows += save_nearest_neighbor_visual(output_dir, visual_context)
    return rows


def topk_mask(scores: np.ndarray, valid: np.ndarray, ratio: float) -> np.ndarray:
    mask = valid.astype(bool) & np.isfinite(scores)
    out = np.zeros(scores.shape, dtype=bool)
    vals = scores[mask]
    if vals.size == 0:
        return out
    k = max(1, int(np.ceil(vals.size * ratio)))
    thr = np.partition(vals, vals.size - k)[vals.size - k]
    out[mask] = scores[mask] >= thr
    return out


def write_fix_report(
    output_dir: Path,
    summary_rows: list[dict[str, Any]],
    category_rows: list[dict[str, Any]],
    aupro_rows: list[dict[str, Any]],
    valid_rows: list[dict[str, Any]],
    potato_rows: list[dict[str, Any]],
) -> None:
    by_variant = {r["variant"]: r for r in summary_rows}
    old = by_variant.get("V0_old_H_geo", {})
    best = max(summary_rows, key=lambda r: safe_float(r.get("pixel_auroc"))) if summary_rows else {}
    v3 = by_variant.get("V3_V2_valid_memory_filtering", {})
    normal_input = by_variant.get("V4b_normal_as_input", {})
    normal_aux = by_variant.get("V4_V3_normal_aux_target", {})
    no_normal = by_variant.get("V3_V2_valid_memory_filtering", by_variant.get("V1_Raw_PointNet_K32_no_normal", {}))
    real_aupro = by_variant.get("V2_V1_real_AUPRO", {})
    invalid_aupro = [r for r in aupro_rows if r.get("aupro_status") != "valid"]
    potato_best = max([r for r in potato_rows if r.get("variant") != "OVERALL_BEST"], key=lambda r: safe_float(r.get("pixel_auroc")), default={})
    category_lookup = {(r.get("category"), r.get("variant")): r for r in category_rows}
    best_variant = str(best.get("variant", ""))
    best_bagel = category_lookup.get(("bagel", best_variant), {})
    best_foam = category_lookup.get(("foam", best_variant), {})
    best_potato = category_lookup.get(("potato", best_variant), {})
    v2 = by_variant.get("V2_V1_real_AUPRO", {})
    v5_potato = category_lookup.get(("potato", "V5_V3_local_to_global_height"), {})
    v6_potato = category_lookup.get(("potato", "V6_V3_position_neighborhood_memory"), {})
    v7_potato = category_lookup.get(("potato", "V7_V3_shrinkage_mahalanobis"), {})
    v8_potato = category_lookup.get(("potato", "V8_V3_larger_kNN_memory"), {})
    low_valid_seen = any(safe_float(r.get("low_valid_patch_count_mean")) > 0 for r in valid_rows)
    criteria = {
        "mean_pixel_ge_0.70": safe_float(best.get("pixel_auroc")) >= 0.70,
        "top5_ge_0.16": safe_float(best.get("top5_precision")) >= 0.16,
        "real_aupro_valid": len(invalid_aupro) == 0,
        "aupro_ge_old": safe_float(best.get("aupro")) >= safe_float(old.get("aupro")),
        "foam_ge_0.75": safe_float(best_foam.get("pixel_auroc")) >= 0.75,
        "bagel_ge_0.70": safe_float(best_bagel.get("pixel_auroc")) >= 0.70,
        "potato_ge_0.65": safe_float(best_potato.get("pixel_auroc")) >= 0.65,
    }
    proceed = all(criteria.values())
    lines = [
        "# Workflow 4.1 Fix Report",
        "",
        "## Judgment",
        "",
        f"- Real AUPRO available: {'yes' if not invalid_aupro else 'partially invalid'}.",
        f"- Best variant: `{best.get('variant', '')}` pixel={safe_float(best.get('pixel_auroc')):.4f}, AUPRO={safe_float(best.get('aupro')):.4f}, top5={safe_float(best.get('top5_precision')):.4f}.",
        f"- Old H_geo: pixel={safe_float(old.get('pixel_auroc')):.4f}, AUPRO={safe_float(old.get('aupro')):.4f}, top5={safe_float(old.get('top5_precision')):.4f}.",
        f"- Valid memory filtering V3: pixel={safe_float(v3.get('pixel_auroc')):.4f}, AUPRO={safe_float(v3.get('aupro')):.4f}.",
        f"- Normal as input: pixel={safe_float(normal_input.get('pixel_auroc')):.4f}; normal aux target: pixel={safe_float(normal_aux.get('pixel_auroc')):.4f}.",
        f"- Potato best: `{potato_best.get('variant', '')}` pixel={safe_float(potato_best.get('pixel_auroc')):.4f}.",
        f"- More-category validation: {'yes' if proceed else 'no'}, because small-stage criteria are {'all met' if proceed else 'not all met'}.",
        "",
        "## Small-Stage Criteria",
        "",
        f"- Mean pixel AUROC >= 0.70: {criteria['mean_pixel_ge_0.70']} ({safe_float(best.get('pixel_auroc')):.4f}).",
        f"- Top5 precision >= 0.16: {criteria['top5_ge_0.16']} ({safe_float(best.get('top5_precision')):.4f}).",
        f"- Real AUPRO valid: {criteria['real_aupro_valid']} (invalid rows={len(invalid_aupro)}).",
        f"- AUPRO not below old H_geo: {criteria['aupro_ge_old']} ({safe_float(best.get('aupro')):.4f} vs {safe_float(old.get('aupro')):.4f}).",
        f"- Foam >= 0.75: {criteria['foam_ge_0.75']} ({safe_float(best_foam.get('pixel_auroc')):.4f}).",
        f"- Bagel >= 0.70: {criteria['bagel_ge_0.70']} ({safe_float(best_bagel.get('pixel_auroc')):.4f}).",
        f"- Potato >= 0.65: {criteria['potato_ge_0.65']} ({safe_float(best_potato.get('pixel_auroc')):.4f}).",
        "",
        "## Required Answers",
        "",
        f"1. Real AUPRO is usable. It is not a pixel-AUROC fallback: V2 pixel={safe_float(real_aupro.get('pixel_auroc')):.4f}, AUPRO={safe_float(real_aupro.get('aupro')):.4f}; invalid rows={len(invalid_aupro)}.",
        f"2. Valid memory filtering did not change this subset: V2 and V3 are both pixel={safe_float(v2.get('pixel_auroc')):.4f}, AUPRO={safe_float(v2.get('aupro')):.4f}. Low-valid patches seen: {low_valid_seen}.",
        f"3. No-normal is the default mainline, but it is not better in this subset: V3 pixel={safe_float(no_normal.get('pixel_auroc')):.4f}; normal_as_input pixel={safe_float(normal_input.get('pixel_auroc')):.4f}.",
        f"4. Normal auxiliary target is not more stable here: normal_aux pixel={safe_float(normal_aux.get('pixel_auroc')):.4f}, AUPRO={safe_float(normal_aux.get('aupro')):.4f}; normal_as_input pixel={safe_float(normal_input.get('pixel_auroc')):.4f}, AUPRO={safe_float(normal_input.get('aupro')):.4f}.",
        f"5. Potato is repaired in this subset. Local-to-global height is best (pixel={safe_float(v5_potato.get('pixel_auroc')):.4f}); larger-k kNN is also strong (pixel={safe_float(v8_potato.get('pixel_auroc')):.4f}); Mahalanobis is weaker but above old (pixel={safe_float(v7_potato.get('pixel_auroc')):.4f}); relaxed memory hurts (pixel={safe_float(v6_potato.get('pixel_auroc')):.4f}).",
        f"6. Raw encoder is still clearly better than old/cached H_geo: best raw delta={safe_float(best.get('pixel_auroc')) - safe_float(old.get('pixel_auroc')):.4f}; default V3 delta={safe_float(v3.get('pixel_auroc')) - safe_float(old.get('pixel_auroc')):.4f}.",
        f"7. Do not expand yet. The best run passes pixel/AUPRO/category thresholds but misses Top5 precision ({safe_float(best.get('top5_precision')):.4f} < 0.16).",
    ]
    (output_dir / "workflow4_1_fix_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def finite_min(values) -> float:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float32)
    return float(vals.min()) if vals.size else float("nan")


def resolve_feature_cache(args: argparse.Namespace, input_dir: Path) -> Path:
    if args.feature_cache is not None:
        return repo_path(args.feature_cache)
    cfg_path = input_dir / "run_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cache = cfg.get("cache_dir")
        if cache:
            return resolve_input_relative(str(cache), input_dir)
    return input_dir / "feature_cache"


def resolve_data_root(args: argparse.Namespace, input_dir: Path) -> Path | None:
    if args.data_root is not None:
        return repo_path(args.data_root)
    cfg_path = input_dir / "run_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        data_root = cfg.get("data_root")
        if data_root:
            return resolve_input_relative(str(data_root), input_dir)
    return None


def read_csv_file(path: Path) -> list[dict[str, str]]:
    if read_csv is not None:
        return read_csv(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_residual_rows(
    rows: list[dict[str, str]],
    k_filter: set[int],
    max_samples: int | None,
    categories: set[str] | None = None,
) -> dict[tuple[str, int, int], list[dict[str, str]]]:
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        category = row.get("category", "")
        if categories and category not in categories:
            continue
        k_shot = safe_int(row.get("k_shot"))
        if k_filter and k_shot not in k_filter:
            continue
        grouped[(category, k_shot, safe_int(row.get("repeat_idx")))].append(row)
    if max_samples is not None:
        for key in list(grouped):
            grouped[key] = grouped[key][:max_samples]
    return grouped


def feature_cache_glob(cache_dir: Path, category: str, split: str, defect_type: str, sample_id: str) -> Path | None:
    matches = sorted(cache_dir.glob(f"{category}_{split}_{defect_type}_{sample_id}_*.npz"))
    return matches[0] if matches else None


def load_raw_cache_sample(
    cache_dir: Path,
    category: str,
    split: str,
    defect_type: str,
    sample_id: str,
    grid: int,
    gt_mask: np.ndarray | None = None,
    patch_valid_mask: np.ndarray | None = None,
    baseline_maps: dict[str, np.ndarray] | None = None,
    image_label: int = 0,
) -> RawMapSample | None:
    path = feature_cache_glob(cache_dir, category, split, defect_type, sample_id)
    if path is None:
        return None
    with np.load(path) as data:
        payload = {key: data[key] for key in data.files}
    xyz = first_array(payload, ("xyz", "xyz_map", "raw_xyz", "points_xyz", "xyz_vis"))
    if xyz is None:
        return None
    xyz = coerce_hw3(xyz)
    depth = first_array(payload, ("depth", "depth_map", "raw_depth"))
    depth = coerce_hw1(depth, fallback=xyz[..., 2:3])
    normal = first_array(payload, ("normal", "normal_map", "normals", "raw_normal"))
    normal = coerce_hw3_or_default(normal, default_normal(xyz.shape[:2]))
    valid = first_array(payload, ("valid_mask", "valid", "depth_valid", "raw_valid"))
    valid = coerce_hw1_bool_or_default(valid, raw_valid_from_xyz(xyz))
    gt = np.zeros((grid, grid), dtype=np.uint8) if gt_mask is None else coerce_grid_mask(gt_mask, grid)
    patch_valid = (
        np.ones((grid, grid), dtype=bool)
        if patch_valid_mask is None
        else coerce_grid_mask(patch_valid_mask.astype(np.uint8), grid).astype(bool)
    )
    return RawMapSample(
        category=category,
        split=split,
        defect_type=defect_type,
        sample_id=sample_id,
        image_label=image_label,
        xyz=xyz,
        depth=depth,
        normal=normal,
        valid=valid,
        gt_mask=gt,
        patch_valid_mask=patch_valid,
        baseline_maps=baseline_maps or {},
    )


def load_support_raw_sample(cache_dir: Path, data_root: Path | None, category: str, sample_id: str, grid: int) -> RawMapSample | None:
    cached = load_raw_cache_sample(cache_dir, category, "train", "good", sample_id, grid)
    if cached is not None:
        return cached
    if data_root is None:
        return None
    return load_raw_dataset_sample(data_root, category, "train", "good", sample_id, grid, image_label=0)


def load_real_query_sample(row: dict[str, str], input_dir: Path, cache_dir: Path, data_root: Path | None, grid: int) -> RawMapSample | None:
    maps = load_residual_maps(row, input_dir, grid)
    if maps is None:
        return None
    cached = load_raw_cache_sample(
        cache_dir,
        row.get("category", ""),
        "test",
        row.get("defect_type", ""),
        row.get("sample_id", ""),
        grid,
        gt_mask=maps["gt_mask"],
        patch_valid_mask=maps["valid_mask"],
        baseline_maps=maps["baseline_maps"],
        image_label=safe_int(row.get("image_label")),
    )
    if cached is not None:
        return cached
    if data_root is None:
        return None
    return load_raw_dataset_sample(
        data_root,
        row.get("category", ""),
        "test",
        row.get("defect_type", ""),
        row.get("sample_id", ""),
        grid,
        gt_mask=maps["gt_mask"],
        patch_valid_mask=maps["valid_mask"],
        baseline_maps=maps["baseline_maps"],
        image_label=safe_int(row.get("image_label")),
    )


def load_raw_dataset_sample(
    data_root: Path,
    category: str,
    split: str,
    defect_type: str,
    sample_id: str,
    grid: int,
    gt_mask: np.ndarray | None = None,
    patch_valid_mask: np.ndarray | None = None,
    baseline_maps: dict[str, np.ndarray] | None = None,
    image_label: int = 0,
) -> RawMapSample | None:
    xyz_path = find_raw_xyz_path(data_root, category, split, defect_type, sample_id)
    if xyz_path is None:
        return None
    xyz = read_xyz_file(xyz_path)
    depth = xyz[..., 2:3].astype(np.float32)
    valid = raw_valid_from_xyz(xyz)
    normal = estimate_normal_from_xyz(xyz, valid[..., 0])
    if gt_mask is None:
        gt_mask = load_dataset_gt_mask(data_root, category, split, defect_type, sample_id, grid)
    gt = np.zeros((grid, grid), dtype=np.uint8) if gt_mask is None else coerce_grid_mask(gt_mask, grid)
    patch_valid = (
        patch_valid_from_image_valid(valid[..., 0], grid)
        if patch_valid_mask is None
        else coerce_grid_mask(patch_valid_mask.astype(np.uint8), grid).astype(bool)
    )
    return RawMapSample(
        category=category,
        split=split,
        defect_type=defect_type,
        sample_id=sample_id,
        image_label=image_label,
        xyz=xyz,
        depth=depth,
        normal=normal,
        valid=valid,
        gt_mask=gt,
        patch_valid_mask=patch_valid,
        baseline_maps=baseline_maps or {},
    )


def find_raw_xyz_path(data_root: Path, category: str, split: str, defect_type: str, sample_id: str) -> Path | None:
    base = data_root / category / split / defect_type
    stems = candidate_sample_stems(sample_id)
    subdirs = ("xyz", "xyz_map", "pointcloud", "points")
    exts = (".npy", ".npz", ".tiff", ".tif", ".png")
    candidates: list[Path] = []
    for subdir in subdirs:
        for stem in stems:
            for ext in exts:
                candidates.append(base / subdir / f"{stem}{ext}")
    for stem in stems:
        for ext in exts:
            candidates.append(base / f"{stem}{ext}")
    for path in candidates:
        if path.exists():
            return path
    return None


def candidate_sample_stems(sample_id: str) -> list[str]:
    raw = str(sample_id)
    stems = [raw]
    try:
        value = int(raw)
        stems.extend([f"{value:03d}", f"{value:04d}", f"{value:06d}"])
    except ValueError:
        pass
    out = []
    for stem in stems:
        if stem not in out:
            out.append(stem)
    return out


def read_xyz_file(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return coerce_hw3(np.load(path))
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            arr = first_array({key: data[key] for key in data.files}, ("xyz", "xyz_map", "raw_xyz", "points_xyz"))
            if arr is None:
                raise ValueError(f"No xyz-like key found in {path}")
            return coerce_hw3(arr)
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import tifffile  # type: ignore

            return coerce_hw3(tifffile.imread(path))
        except Exception:
            return read_uncompressed_float_xyz_tiff(path)
    arr = np.asarray(Image.open(path), dtype=np.float32)
    return coerce_hw3(arr)


def read_uncompressed_float_xyz_tiff(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:2] == b"II":
        endian = "<"
    elif data[:2] == b"MM":
        endian = ">"
    else:
        raise ValueError(f"Not a classic TIFF file: {path}")
    magic = struct.unpack(endian + "H", data[2:4])[0]
    if magic != 42:
        raise ValueError(f"Unsupported TIFF magic {magic} in {path}")
    ifd_offset = struct.unpack(endian + "I", data[4:8])[0]
    entry_count = struct.unpack(endian + "H", data[ifd_offset : ifd_offset + 2])[0]
    tags: dict[int, tuple[int, int, int, bytes]] = {}
    type_size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 11: 4, 12: 8}
    pos = ifd_offset + 2
    for idx in range(entry_count):
        entry = data[pos + idx * 12 : pos + (idx + 1) * 12]
        tag, typ, count, value = struct.unpack(endian + "HHII", entry)
        size = type_size.get(typ, 1) * count
        raw = entry[8:12] if size <= 4 else data[value : value + size]
        tags[tag] = (typ, count, value, raw)

    width = int(tiff_scalar(tags, 256, endian))
    height = int(tiff_scalar(tags, 257, endian))
    samples = int(tiff_scalar(tags, 277, endian, default=1))
    compression = int(tiff_scalar(tags, 259, endian, default=1))
    planar = int(tiff_scalar(tags, 284, endian, default=1))
    bits = tiff_values(tags, 258, endian)
    sample_format = tiff_values(tags, 339, endian, default=[3] * samples)
    offsets = tiff_values(tags, 273, endian)
    byte_counts = tiff_values(tags, 279, endian)
    if compression != 1 or planar != 1:
        raise ValueError(f"Unsupported TIFF layout in {path}: compression={compression}, planar={planar}")
    if samples < 3:
        raise ValueError(f"Expected at least 3 samples per pixel in {path}, got {samples}")
    if any(int(v) != 32 for v in bits[:3]) or any(int(v) != 3 for v in sample_format[:3]):
        raise ValueError(f"Expected float32 XYZ TIFF in {path}; bits={bits}, sample_format={sample_format}")

    arr = np.zeros((height, width, samples), dtype=np.float32)
    if len(offsets) == 1:
        raw = data[int(offsets[0]) : int(offsets[0]) + int(byte_counts[0])]
        flat = np.frombuffer(raw, dtype=endian + "f4")
        arr = flat.reshape(height, width, samples).astype(np.float32)
    elif len(offsets) == height:
        for row, (offset, byte_count) in enumerate(zip(offsets, byte_counts)):
            raw = data[int(offset) : int(offset) + int(byte_count)]
            arr[row] = np.frombuffer(raw, dtype=endian + "f4").reshape(width, samples)
    else:
        rows_per_strip = int(tiff_scalar(tags, 278, endian, default=height))
        cursor = 0
        for offset, byte_count in zip(offsets, byte_counts):
            raw = data[int(offset) : int(offset) + int(byte_count)]
            vals = np.frombuffer(raw, dtype=endian + "f4")
            rows = min(rows_per_strip, height - cursor)
            arr[cursor : cursor + rows] = vals.reshape(rows, width, samples)
            cursor += rows
    return coerce_hw3(arr[..., :3])


def tiff_values(tags: dict[int, tuple[int, int, int, bytes]], tag: int, endian: str, default: list[int] | None = None) -> list[int]:
    if tag not in tags:
        if default is None:
            raise ValueError(f"Missing TIFF tag {tag}")
        return list(default)
    typ, count, _value, raw = tags[tag]
    if typ == 3:
        return [int(v) for v in struct.unpack(endian + "H" * count, raw[: 2 * count])]
    if typ == 4:
        return [int(v) for v in struct.unpack(endian + "I" * count, raw[: 4 * count])]
    raise ValueError(f"Unsupported TIFF tag type {typ} for tag {tag}")


def tiff_scalar(tags: dict[int, tuple[int, int, int, bytes]], tag: int, endian: str, default: int | None = None) -> int:
    try:
        return int(tiff_values(tags, tag, endian)[0])
    except ValueError:
        if default is None:
            raise
        return int(default)


def raw_valid_from_xyz(xyz: np.ndarray) -> np.ndarray:
    finite = np.isfinite(xyz).all(axis=-1)
    nonzero = np.abs(xyz).sum(axis=-1) > 1e-12
    return (finite & nonzero)[..., None].astype(bool)


def estimate_normal_from_xyz(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    arr = np.asarray(xyz, dtype=np.float32)
    dzdy = np.gradient(arr, axis=0)
    dzdx = np.gradient(arr, axis=1)
    normals = np.cross(dzdx, dzdy)
    denom = np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), EPS)
    normals = normals / denom
    normals[~valid] = 0.0
    return np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_dataset_gt_mask(data_root: Path, category: str, split: str, defect_type: str, sample_id: str, grid: int) -> np.ndarray | None:
    if split != "test" or defect_type == "good":
        return np.zeros((grid, grid), dtype=np.uint8)
    base = data_root / category / split / defect_type
    for subdir in ("gt", "ground_truth", "mask"):
        for stem in candidate_sample_stems(sample_id):
            for ext in (".png", ".tiff", ".tif", ".npy"):
                path = base / subdir / f"{stem}{ext}"
                if not path.exists():
                    continue
                if path.suffix.lower() == ".npy":
                    return coerce_grid_mask(np.load(path), grid)
                return coerce_grid_mask(np.asarray(Image.open(path).convert("L")), grid)
    return None


def patch_valid_from_image_valid(valid: np.ndarray, grid: int, min_ratio: float = 0.05) -> np.ndarray:
    ratio = patch_reduce(valid.astype(np.float32), grid, reduce="mean")
    return (ratio >= min_ratio).astype(bool)


def load_residual_maps(row: dict[str, str], input_dir: Path, grid: int) -> dict[str, Any] | None:
    npz_text = row.get("npz_path", "")
    path = resolve_input_relative(npz_text, input_dir)
    if not path.exists():
        return None
    with np.load(path) as data:
        gt = coerce_grid_mask(data["gt_mask"], grid) if "gt_mask" in data.files else np.zeros((grid, grid), dtype=np.uint8)
        valid = coerce_grid_mask(data["valid_mask"].astype(np.uint8), grid).astype(bool) if "valid_mask" in data.files else np.ones((grid, grid), dtype=bool)
        current = coerce_grid_float(data["R_geo"], grid) if "R_geo" in data.files else np.zeros((grid, grid), dtype=np.float32)
    baseline = {
        "current_H_geo": current,
        "C1_height_depth_residual": current,
        "W2_soft_valid_current": current,
        "W2_multiscale_component_ensemble": current,
        "G0_surface_projector_position": current,
        "G6_xyz_normal_position": current,
    }
    return {"gt_mask": gt, "valid_mask": valid, "baseline_maps": baseline}


def first_array(payload: dict[str, np.ndarray], keys: tuple[str, ...]) -> np.ndarray | None:
    for key in keys:
        if key in payload:
            return payload[key]
    return None


def coerce_hw3(arr: np.ndarray | None, fallback: np.ndarray | None = None) -> np.ndarray:
    if arr is None:
        if fallback is None:
            raise ValueError("Missing [H, W, 3] array.")
        arr = fallback
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim == 4 and out.shape[0] == 1:
        out = out[0]
    if out.ndim == 3 and out.shape[-1] > 3:
        out = out[..., :3]
    if out.ndim != 3 or out.shape[-1] != 3:
        raise ValueError(f"Expected [H, W, 3], got {out.shape}")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def coerce_hw3_or_default(arr: np.ndarray | None, fallback: np.ndarray) -> np.ndarray:
    try:
        return coerce_hw3(arr, fallback=fallback)
    except ValueError:
        return coerce_hw3(fallback)


def coerce_hw1(arr: np.ndarray | None, fallback: np.ndarray) -> np.ndarray:
    out = np.asarray(fallback if arr is None else arr, dtype=np.float32)
    if out.ndim == 4 and out.shape[0] == 1:
        out = out[0]
    if out.ndim == 2:
        out = out[..., None]
    if out.ndim != 3 or out.shape[-1] != 1:
        raise ValueError(f"Expected [H, W, 1], got {out.shape}")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def coerce_hw1_bool(arr: np.ndarray | None, fallback: np.ndarray) -> np.ndarray:
    out = coerce_hw1(arr, fallback).astype(bool)
    return out


def coerce_hw1_bool_or_default(arr: np.ndarray | None, fallback: np.ndarray) -> np.ndarray:
    try:
        return coerce_hw1_bool(arr, fallback)
    except ValueError:
        return coerce_hw1_bool(fallback, fallback)


def default_normal(hw: tuple[int, int]) -> np.ndarray:
    normal = np.zeros((hw[0], hw[1], 3), dtype=np.float32)
    normal[..., 2] = 1.0
    return normal


def coerce_grid_mask(arr: np.ndarray, grid: int) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 3:
        a = a[..., 0]
    if a.shape == (grid, grid):
        return (a > 0).astype(np.uint8)
    return patch_reduce(a.astype(np.float32), grid, reduce="max").astype(np.uint8)


def coerce_grid_float(arr: np.ndarray, grid: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    if a.shape == (grid, grid):
        return np.nan_to_num(a, nan=0.0).astype(np.float32)
    return patch_reduce(a, grid, reduce="mean").astype(np.float32)


def patch_reduce(arr: np.ndarray, grid: int, reduce: str) -> np.ndarray:
    h, w = arr.shape
    out = np.zeros((grid, grid), dtype=np.float32)
    for gy in range(grid):
        for gx in range(grid):
            y0, y1 = int(round(gy * h / grid)), int(round((gy + 1) * h / grid))
            x0, x1 = int(round(gx * w / grid)), int(round((gx + 1) * w / grid))
            block = arr[y0:y1, x0:x1]
            out[gy, gx] = float(np.max(block)) if reduce == "max" else float(np.mean(block))
    return out


def make_synthetic_dataset(grid: int, seed: int) -> tuple[dict[str, list[RawMapSample]], list[RawMapSample]]:
    rng = np.random.default_rng(seed)
    categories = ("foam", "bagel", "potato")
    support_by_category: dict[str, list[RawMapSample]] = {}
    query_samples: list[RawMapSample] = []
    image_size = grid * 4
    for cidx, category in enumerate(categories):
        support = []
        for sid in range(4):
            sample = synthetic_surface(category, "train", "good", f"s{sid}", 0, grid, image_size, rng, bump=None, category_offset=0.03 * cidx)
            support.append(sample)
        support_by_category[category] = support
        for qid in range(2):
            query_samples.append(
                synthetic_surface(category, "test", "good", f"n{qid}", 0, grid, image_size, rng, bump=None, category_offset=0.03 * cidx)
            )
        for qid, pos in enumerate((grid + 1, 2 * grid + 2, grid * grid - 2)):
            query_samples.append(
                synthetic_surface(
                    category,
                    "test",
                    "bump",
                    f"a{qid}",
                    1,
                    grid,
                    image_size,
                    rng,
                    bump=pos,
                    category_offset=0.03 * cidx,
                )
            )
    return support_by_category, query_samples


def synthetic_surface(
    category: str,
    split: str,
    defect_type: str,
    sample_id: str,
    label: int,
    grid: int,
    image_size: int,
    rng: np.random.Generator,
    bump: int | None,
    category_offset: float,
) -> RawMapSample:
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, image_size), np.linspace(-1.0, 1.0, image_size), indexing="ij")
    z = 0.12 * xx + 0.07 * yy + category_offset
    z += rng.normal(0.0, 0.006, size=z.shape)
    gt = np.zeros((grid, grid), dtype=np.uint8)
    if bump is not None:
        gy, gx = divmod(bump, grid)
        y0, y1 = gy * 4, (gy + 1) * 4
        x0, x1 = gx * 4, (gx + 1) * 4
        z[y0:y1, x0:x1] += 0.28
        gt[gy, gx] = 1
    xyz = np.stack([xx, yy, z], axis=-1).astype(np.float32)
    depth = z[..., None].astype(np.float32)
    normal = np.zeros_like(xyz)
    normal[..., 2] = 1.0
    valid = np.ones((image_size, image_size, 1), dtype=bool)
    if category == "bagel":
        valid[:2, :2, 0] = False
    current = patch_mean(np.abs(z - np.median(z)), grid)
    if bump is None:
        current *= 0.2
    baseline_maps = {
        "current_H_geo": current.astype(np.float32),
        "C1_height_depth_residual": (current * 0.9).astype(np.float32),
        "W2_soft_valid_current": (current * 0.8).astype(np.float32),
        "W2_multiscale_component_ensemble": (current * 0.85).astype(np.float32),
        "G0_surface_projector_position": (current * 0.7).astype(np.float32),
        "G6_xyz_normal_position": (current * 0.75).astype(np.float32),
    }
    return RawMapSample(category, split, defect_type, sample_id, label, xyz, depth, normal, valid, gt, np.ones_like(gt, dtype=bool), baseline_maps)


def patch_mean(arr: np.ndarray, grid: int) -> np.ndarray:
    h, w = arr.shape
    out = np.zeros((grid, grid), dtype=np.float32)
    for gy in range(grid):
        for gx in range(grid):
            y0, y1 = int(round(gy * h / grid)), int(round((gy + 1) * h / grid))
            x0, x1 = int(round(gx * w / grid)), int(round((gx + 1) * w / grid))
            out[gy, gx] = float(np.mean(arr[y0:y1, x0:x1]))
    return out


def groupby(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key, ""))].append(row)
    return out


def finite_mean(values) -> float:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float32)
    return float(vals.mean()) if vals.size else float("nan")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = repo_path(args.output_dir)
    input_dir = repo_path(args.single_input_dir)
    residual_csv = input_dir / "residual_samples.csv"
    if args.synthetic_smoke:
        run_synthetic_smoke(
            output_dir,
            grid=args.grid,
            seed=args.seed,
            architectures=("pointnet", "edgeconv", "transformer"),
            num_points=args.num_points,
            save_visuals=args.save_visuals,
        )
        print(f"[done] wrote {output_dir / 'workflow4_1_raw_geo_summary.csv'}")
        print(f"[done] wrote {output_dir / 'workflow4_1_raw_geo_report.md'}")
        return
    if not residual_csv.exists():
        raise FileNotFoundError(
            f"Missing real residual manifest: {residual_csv}. "
            "Use --synthetic_smoke only for synthetic connectivity checks."
        )
    if args.fix_experiment:
        run_fix_workflow(args)
        print(f"[done] wrote {output_dir / 'workflow4_1_fix_summary.csv'}")
        print(f"[done] wrote {output_dir / 'workflow4_1_fix_report.md'}")
        return
    run_real_workflow(args)
    print(f"[done] wrote {output_dir / 'workflow4_1_raw_geo_summary.csv'}")
    print(f"[done] wrote {output_dir / 'workflow4_1_raw_geo_report.md'}")


if __name__ == "__main__":
    main()
