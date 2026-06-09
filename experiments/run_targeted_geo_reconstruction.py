from __future__ import annotations

"""
Run a compact targeted Geo reconstruction diagnostic over saved residual maps.

This script does not modify the original residual disentanglement pipeline. It
reads residual_maps.npz files and builds lightweight Geo variants to test whether
multi-scale surface cues and support-like normal-region standardization improve
Geo evidence and reliability-gated image-level detection.

Example:
python experiments/run_targeted_geo_reconstruction.py \
  --input_dir outputs/residual_disentanglement_dinov2_surface_adapter_vfilter \
  --output_dir outputs/targeted_geo_reconstruction_dinov2_vfilter

Smoke example:
python experiments/run_targeted_geo_reconstruction.py \
  --input_dir outputs/residual_disentanglement_dinov2_surface_adapter_vfilter \
  --output_dir outputs/targeted_geo_reconstruction_smoke \
  --max_samples 120 --bootstrap_iters 100
"""

import argparse
import csv
import math
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score

EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from run_residual_disentanglement import compute_aupro, normalize_to_uint8  # noqa: E402

VARIANTS = (
    "baseline_geo",
    "multiscale_surface_geo",
    "support_normalized_geo",
    "multiscale_support_norm_geo",
    "surface_adapter_geo",
    "adapter_support_norm_geo",
)
REPORT_SCOPES = ("overall", "category", "k_shot", "category_k_shot")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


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


def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        if value in (None, "", "nan", "None"):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    value = safe_float(value, float(default))
    if not np.isfinite(value):
        return default
    return int(value)


def finite_mean(values: Iterable[float]) -> float:
    vals = np.asarray(list(values), dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(vals.mean())


def finite_std(values: Iterable[float]) -> float:
    vals = np.asarray(list(values), dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size <= 1:
        return 0.0 if vals.size == 1 else float("nan")
    return float(vals.std(ddof=0))


def safe_auroc(labels: Iterable[int], scores: Iterable[float]) -> float:
    labels_arr = np.asarray(list(labels), dtype=np.uint8)
    scores_arr = np.asarray(list(scores), dtype=np.float32)
    finite = np.isfinite(scores_arr)
    labels_arr = labels_arr[finite]
    scores_arr = scores_arr[finite]
    if labels_arr.size == 0 or np.unique(labels_arr).size < 2:
        return float("nan")
    return float(roc_auc_score(labels_arr, scores_arr))


def resolve_output_path(raw: str, input_dir: Path) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    for candidate in (input_dir / path, input_dir.parent / path, input_dir.parent.parent / path):
        if candidate.exists():
            return candidate
    return path


def topk_ratio_from_name(name: str) -> float:
    if "top10" in name:
        return 0.10
    if "top1" in name:
        return 0.01
    return 0.05


def aggregate_image_score(values: np.ndarray, valid: np.ndarray | None, name: str) -> float:
    mask = np.isfinite(values)
    if name.startswith("valid_") and valid is not None:
        mask &= valid.astype(bool)
    vals = values[mask].astype(np.float32)
    if vals.size == 0 and name.startswith("valid_"):
        vals = values[np.isfinite(values)].astype(np.float32)
    if vals.size == 0:
        return float("nan")
    if name.endswith("mean"):
        return float(vals.mean())
    if name.endswith("max"):
        return float(vals.max())
    if "top" in name:
        ratio = topk_ratio_from_name(name)
        k = max(1, int(math.ceil(vals.size * ratio)))
        return float(np.partition(vals, -k)[-k:].mean())
    return float(vals.mean())


def topk_mask(values: np.ndarray, valid: np.ndarray | None, topk_ratio: float) -> np.ndarray:
    mask = np.isfinite(values)
    if valid is not None:
        mask &= valid.astype(bool)
    out = np.zeros(values.shape, dtype=bool)
    flat_idx = np.flatnonzero(mask.reshape(-1))
    if flat_idx.size == 0:
        return out
    k = max(1, int(math.ceil(flat_idx.size * topk_ratio)))
    flat_values = values.reshape(-1)[flat_idx]
    top_local = np.argpartition(flat_values, -k)[-k:]
    out.reshape(-1)[flat_idx[top_local]] = True
    return out


def gt_topk_precision(values: np.ndarray, gt: np.ndarray, valid: np.ndarray | None, topk_ratio: float = 0.05) -> float:
    top = topk_mask(values, valid, topk_ratio)
    denom = int(top.sum())
    if denom == 0:
        return float("nan")
    return float((top & gt.astype(bool)).sum() / max(denom, 1))


def pixel_auroc(values: np.ndarray, gt: np.ndarray, valid: np.ndarray | None) -> float:
    mask = np.isfinite(values)
    if valid is not None:
        mask &= valid.astype(bool)
    return safe_auroc(gt.astype(np.uint8)[mask], values.astype(np.float32)[mask])


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    mask = mask.astype(bool)
    seen = np.zeros(mask.shape, dtype=bool)
    comps: list[np.ndarray] = []
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            coords: list[tuple[int, int]] = []
            q: deque[tuple[int, int]] = deque([(y, x)])
            seen[y, x] = True
            while q:
                cy, cx = q.popleft()
                coords.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            comp = np.zeros(mask.shape, dtype=bool)
            yy, xx = zip(*coords)
            comp[np.asarray(yy), np.asarray(xx)] = True
            comps.append(comp)
    return comps


def topk_compactness(values: np.ndarray, valid: np.ndarray | None, topk_ratio: float = 0.05) -> float:
    top = topk_mask(values, valid, topk_ratio)
    total = int(top.sum())
    if total == 0:
        return float("nan")
    comps = connected_components(top)
    if not comps:
        return float("nan")
    return float(max(int(comp.sum()) for comp in comps) / total)


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    vals = values[np.isfinite(values)].astype(np.float32)
    if vals.size == 0:
        return 0.0, 1.0
    median = float(np.median(vals))
    mad = float(np.median(np.abs(vals - median)))
    scale = max(1.4826 * mad, float(vals.std(ddof=0)), 1e-6)
    return median, scale


def positive_robust_z(values: np.ndarray, valid: np.ndarray | None = None, max_z: float = 20.0) -> np.ndarray:
    mask = np.isfinite(values)
    if valid is not None:
        mask &= valid.astype(bool)
    median, scale = robust_location_scale(values[mask])
    out = np.maximum((values.astype(np.float32) - median) / scale, 0.0)
    out[~np.isfinite(out)] = 0.0
    return np.clip(out, 0.0, max_z).astype(np.float32)


def support_like_normalize(
    values: np.ndarray,
    valid: np.ndarray | None,
    reference_quantile: float = 0.70,
    max_z: float = 20.0,
) -> np.ndarray:
    mask = np.isfinite(values)
    if valid is not None:
        mask &= valid.astype(bool)
    vals = values[mask].astype(np.float32)
    if vals.size < 4:
        return positive_robust_z(values, valid)
    cutoff = float(np.quantile(vals, reference_quantile))
    ref = vals[vals <= cutoff]
    if ref.size < 4:
        ref = vals
    median, scale = robust_location_scale(ref)
    out = np.maximum((values.astype(np.float32) - median) / scale, 0.0)
    out[~np.isfinite(out)] = 0.0
    return np.clip(out, 0.0, max_z).astype(np.float32)


def local_mean(values: np.ndarray, kernel: int) -> np.ndarray:
    pad = kernel // 2
    padded = np.pad(values.astype(np.float32), pad, mode="reflect")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    total = integral[kernel:, kernel:] - integral[:-kernel, kernel:] - integral[kernel:, :-kernel] + integral[:-kernel, :-kernel]
    return (total / float(kernel * kernel)).astype(np.float32)


def local_std(values: np.ndarray, kernel: int) -> np.ndarray:
    mean = local_mean(values, kernel)
    mean_sq = local_mean(values.astype(np.float32) ** 2, kernel)
    return np.sqrt(np.maximum(mean_sq - mean**2, 0.0)).astype(np.float32)


def local_laplace(values: np.ndarray) -> np.ndarray:
    padded = np.pad(values.astype(np.float32), 1, mode="reflect")
    center = padded[1:-1, 1:-1]
    lap = -4.0 * center + padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
    return lap.astype(np.float32)


def load_npz_maps(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path) as data:
        maps = {
            "R_rgb": data["R_rgb"].astype(np.float32),
            "R_geo": data["R_geo"].astype(np.float32),
            "R_cross": data["R_cross"].astype(np.float32),
            "R_geo_raw": data["R_geo_raw"].astype(np.float32) if "R_geo_raw" in data.files else data["R_geo"].astype(np.float32),
            "gt_mask": data["gt_mask"].astype(np.uint8),
            "valid_mask": data["valid_mask"].astype(bool) if "valid_mask" in data.files else np.ones(data["gt_mask"].shape, dtype=bool),
            "rgb_image": data["rgb_image"] if "rgb_image" in data.files else np.zeros((*data["gt_mask"].shape, 3), dtype=np.uint8),
            "xyz_vis": data["xyz_vis"].astype(np.float32) if "xyz_vis" in data.files else np.zeros(data["gt_mask"].shape, dtype=np.float32),
            "W_geo": data["W_geo"].astype(np.float32) if "W_geo" in data.files else np.ones(data["gt_mask"].shape, dtype=np.float32),
            "W_cross": data["W_cross"].astype(np.float32) if "W_cross" in data.files else np.ones(data["gt_mask"].shape, dtype=np.float32),
        }
        for key in ("curvature_map", "boundary_distance_map", "point_sparsity_map", "texture_complexity_map"):
            maps[key] = data[key].astype(np.float32) if key in data.files else np.zeros(maps["gt_mask"].shape, dtype=np.float32)
    return maps


def align_to_shape(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    arr = values.astype(np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    if arr.shape == shape:
        return arr.astype(np.float32)
    h, w = arr.shape
    th, tw = shape
    if h % th == 0 and w % tw == 0:
        bh, bw = h // th, w // tw
        return arr.reshape(th, bh, tw, bw).mean(axis=(1, 3)).astype(np.float32)
    img = Image.fromarray(normalize_to_uint8(arr), mode="L").resize((tw, th), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def normalized_depth(xyz_vis: np.ndarray, valid: np.ndarray) -> np.ndarray:
    depth = align_to_shape(xyz_vis, valid.shape)
    if depth.ndim == 3:
        depth = depth.mean(axis=-1)
    mask = np.isfinite(depth) & valid.astype(bool)
    vals = depth[mask]
    if vals.size == 0:
        return np.zeros(depth.shape, dtype=np.float32)
    lo, hi = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
    if hi <= lo + 1e-6:
        return np.zeros(depth.shape, dtype=np.float32)
    out = (depth - lo) / (hi - lo)
    out = np.clip(out, 0.0, 1.0)
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32)


def surface_feature_stack(maps: dict[str, np.ndarray]) -> np.ndarray:
    valid = maps["valid_mask"].astype(bool)
    depth = normalized_depth(maps["xyz_vis"], valid)
    gy, gx = np.gradient(depth)
    grad = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    lap = np.abs(local_laplace(depth))
    depth_std3 = local_std(depth, 3)
    depth_std5 = local_std(depth, 5)
    height_contrast = np.abs(depth - local_mean(depth, 5)).astype(np.float32)
    curvature = positive_robust_z(maps["curvature_map"], valid)
    sparsity = np.clip(maps["point_sparsity_map"].astype(np.float32), 0.0, 1.0)
    boundary_risk = 1.0 - np.clip(maps["boundary_distance_map"].astype(np.float32), 0.0, 1.0)
    texture = positive_robust_z(maps["texture_complexity_map"], valid)
    features = [
        positive_robust_z(depth_std3, valid),
        positive_robust_z(depth_std5, valid),
        positive_robust_z(grad, valid),
        positive_robust_z(lap, valid),
        positive_robust_z(height_contrast, valid),
        curvature,
        sparsity,
        boundary_risk,
        texture,
    ]
    return np.stack(features, axis=-1).astype(np.float32)


def multiscale_surface_geo(maps: dict[str, np.ndarray], feats: np.ndarray | None = None) -> np.ndarray:
    valid = maps["valid_mask"].astype(bool)
    base = positive_robust_z(maps["R_geo"], valid)
    raw = positive_robust_z(maps["R_geo_raw"], valid)
    if feats is None:
        feats = surface_feature_stack(maps)
    surface = (
        0.18 * feats[..., 0]
        + 0.18 * feats[..., 1]
        + 0.16 * feats[..., 2]
        + 0.16 * feats[..., 3]
        + 0.16 * feats[..., 4]
        + 0.16 * feats[..., 5]
    )
    sparsity = np.clip(maps["point_sparsity_map"].astype(np.float32), 0.0, 1.0)
    boundary = np.clip(maps["boundary_distance_map"].astype(np.float32), 0.0, 1.0)
    reliability = valid.astype(np.float32) * (0.35 + 0.65 * boundary) * (1.0 - 0.70 * sparsity)
    out = 0.45 * base + 0.25 * raw + 0.30 * positive_robust_z(surface * reliability, valid)
    return np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def surface_adapter_geo(maps: dict[str, np.ndarray], feats: np.ndarray | None = None, ridge: float = 1e-2) -> np.ndarray:
    valid = maps["valid_mask"].astype(bool)
    target = positive_robust_z(maps["R_geo"], valid)
    if feats is None:
        feats = surface_feature_stack(maps)
    x = feats.reshape(-1, feats.shape[-1])
    y = target.reshape(-1)
    mask = valid.reshape(-1) & np.isfinite(y) & np.isfinite(x).all(axis=1)
    if int(mask.sum()) < feats.shape[-1] + 4:
        return support_like_normalize(target, valid)
    valid_y = y[mask]
    cutoff = float(np.quantile(valid_y, 0.70))
    ref = mask & (y <= cutoff)
    if int(ref.sum()) < feats.shape[-1] + 4:
        ref = mask
    x_ref = np.concatenate([x[ref], np.ones((int(ref.sum()), 1), dtype=np.float32)], axis=1)
    y_ref = y[ref].astype(np.float32)
    gram = x_ref.T @ x_ref
    reg = np.eye(gram.shape[0], dtype=np.float32) * ridge
    reg[-1, -1] = 0.0
    try:
        coef = np.linalg.solve(gram + reg, x_ref.T @ y_ref)
    except np.linalg.LinAlgError:
        coef = np.linalg.pinv(gram + reg) @ (x_ref.T @ y_ref)
    x_all = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float32)], axis=1)
    expected = (x_all @ coef).reshape(target.shape)
    residual = np.maximum(target - expected.astype(np.float32), 0.0)
    return support_like_normalize(residual, valid)


def build_geo_variants(maps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    baseline = maps["R_geo"].astype(np.float32)
    feats = surface_feature_stack(maps)
    multiscale = multiscale_surface_geo(maps, feats)
    support_norm = support_like_normalize(baseline, maps["valid_mask"])
    adapter = surface_adapter_geo(maps, feats)
    return {
        "baseline_geo": baseline,
        "multiscale_surface_geo": multiscale,
        "support_normalized_geo": support_norm,
        "multiscale_support_norm_geo": support_like_normalize(multiscale, maps["valid_mask"]),
        "surface_adapter_geo": adapter,
        "adapter_support_norm_geo": support_like_normalize(adapter, maps["valid_mask"]),
    }


def selected_rows(sample_rows: list[dict[str, str]], k_shots: set[int], max_samples: int | None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for row in sample_rows:
        if k_shots and safe_int(row.get("k_shot")) not in k_shots:
            continue
        rows.append(row)
        if max_samples is not None and len(rows) >= max_samples:
            break
    return rows


def collect_records(
    sample_rows: list[dict[str, str]],
    input_dir: Path,
    k_shots: set[int],
    max_samples: int | None,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(selected_rows(sample_rows, k_shots, max_samples)):
        npz_path = resolve_output_path(row.get("npz_path", ""), input_dir)
        if not npz_path.exists():
            continue
        maps = load_npz_maps(npz_path)
        variants = build_geo_variants(maps)
        valid = maps["valid_mask"].astype(bool)
        gt = maps["gt_mask"].astype(np.uint8)
        record: dict[str, Any] = {
            "dataset": row.get("dataset", ""),
            "category": row.get("category", ""),
            "k_shot": safe_int(row.get("k_shot")),
            "repeat_idx": safe_int(row.get("repeat_idx")),
            "seed": safe_int(row.get("seed")),
            "defect_type": row.get("defect_type", ""),
            "sample_id": row.get("sample_id", ""),
            "image_label": safe_int(row.get("image_label")),
            "npz_path": str(npz_path),
            "valid_ratio": float(valid.mean()),
            "rgb_score": aggregate_image_score(maps["R_rgb"], valid, args.rgb_aggregation),
            "rgb_mean_score": aggregate_image_score(maps["R_rgb"], valid, "mean"),
            "cross_score": aggregate_image_score(maps["R_cross"], valid, args.cross_aggregation),
            "cross_mean_score": aggregate_image_score(maps["R_cross"], valid, "mean"),
            "cross_compactness": topk_compactness(maps["R_cross"], valid, 0.05),
            "cross_weight_mean": float(np.nanmean(maps["W_cross"][valid])) if valid.any() else float(np.nanmean(maps["W_cross"])),
            "_variant_maps": variants,
            "_gt_mask": gt,
            "_valid_mask": valid,
        }
        rgb_precision = gt_topk_precision(maps["R_rgb"], gt, valid, 0.05)
        rgb_auc = pixel_auroc(maps["R_rgb"], gt, valid)
        record["rgb_top5_gt_precision"] = rgb_precision
        record["rgb_pixel_auroc_sample"] = rgb_auc
        for variant, geo_map in variants.items():
            record[f"{variant}_mean_score"] = aggregate_image_score(geo_map, valid, "mean")
            record[f"{variant}_valid_top5_score"] = aggregate_image_score(geo_map, valid, "valid_top5")
            record[f"{variant}_top5_gt_precision"] = gt_topk_precision(geo_map, gt, valid, 0.05)
            record[f"{variant}_pixel_auroc_sample"] = pixel_auroc(geo_map, gt, valid)
            record[f"{variant}_compactness"] = topk_compactness(geo_map, valid, 0.05)
            record[f"{variant}_weight_mean"] = (
                float(np.nanmean(maps["W_geo"][valid])) if variant == "baseline_geo" and valid.any() else 1.0
            )
            record[f"{variant}_unique_tp"] = int(
                safe_int(row.get("image_label")) == 1
                and record[f"{variant}_top5_gt_precision"] > max(rgb_precision, 0.0)
                and record[f"{variant}_pixel_auroc_sample"] > max(rgb_auc, 0.50)
            )
        records.append(record)
        if (idx + 1) % 1000 == 0:
            print(f"[progress] loaded {idx + 1} rows", flush=True)
    return records


def group_key(record: dict[str, Any], scope: str) -> tuple[Any, ...]:
    if scope == "overall":
        return ("OVERALL",)
    if scope == "category":
        return (record["category"],)
    if scope == "k_shot":
        return (record["k_shot"],)
    if scope == "category_k_shot":
        return (record["category"], record["k_shot"])
    raise ValueError(f"unknown scope {scope}")


def group_label(scope: str, key: tuple[Any, ...]) -> dict[str, Any]:
    if scope == "overall":
        return {"category": "OVERALL", "k_shot": "ALL"}
    if scope == "category":
        return {"category": key[0], "k_shot": "ALL"}
    if scope == "k_shot":
        return {"category": "ALL", "k_shot": key[0]}
    if scope == "category_k_shot":
        return {"category": key[0], "k_shot": key[1]}
    return {}


def compute_geo_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope in REPORT_SCOPES:
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            grouped[group_key(record, scope)].append(record)
        for key, parts in sorted(grouped.items(), key=lambda item: str(item[0])):
            for variant in VARIANTS:
                labels = [safe_int(row.get("image_label")) for row in parts]
                mean_scores = [safe_float(row.get(f"{variant}_mean_score")) for row in parts]
                top5_scores = [safe_float(row.get(f"{variant}_valid_top5_score")) for row in parts]
                normal_scores = [s for s, label in zip(mean_scores, labels) if label == 0]
                anomaly_scores = [s for s, label in zip(mean_scores, labels) if label == 1]
                scores: list[np.ndarray] = []
                gt: list[np.ndarray] = []
                valid: list[np.ndarray] = []
                for row in parts:
                    scores.append(row["_variant_maps"][variant])
                    gt.append(row["_gt_mask"])
                    valid.append(row["_valid_mask"])
                s_arr = np.stack(scores, axis=0).astype(np.float32)
                gt_arr = np.stack(gt, axis=0).astype(np.uint8)
                valid_arr = np.stack(valid, axis=0).astype(bool)
                mask = valid_arr.reshape(-1)
                rows.append(
                    {
                        "scope": scope,
                        **group_label(scope, key),
                        "variant": variant,
                        "n_images": len(parts),
                        "image_auroc_mean_agg": safe_auroc(labels, mean_scores),
                        "image_auroc_valid_top5": safe_auroc(labels, top5_scores),
                        "pixel_auroc": safe_auroc(gt_arr.reshape(-1)[mask], s_arr.reshape(-1)[mask]),
                        "aupro": compute_aupro(gt_arr, s_arr, valid_arr),
                        "top5_gt_precision_mean": finite_mean(
                            safe_float(row.get(f"{variant}_top5_gt_precision")) for row in parts if safe_int(row.get("image_label")) == 1
                        ),
                        "sample_pixel_auroc_mean": finite_mean(
                            safe_float(row.get(f"{variant}_pixel_auroc_sample")) for row in parts if safe_int(row.get("image_label")) == 1
                        ),
                        "normal_score_mean": finite_mean(normal_scores),
                        "normal_score_std": finite_std(normal_scores),
                        "anomaly_score_mean": finite_mean(anomaly_scores),
                        "anomaly_score_std": finite_std(anomaly_scores),
                        "score_gap": finite_mean(anomaly_scores) - finite_mean(normal_scores),
                        "unique_tp_count": len(
                            {
                                (row.get("category"), row.get("defect_type"), row.get("sample_id"))
                                for row in parts
                                if safe_int(row.get(f"{variant}_unique_tp")) == 1
                            }
                        ),
                    }
                )
    return rows


def compute_delta_vs_baseline(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    baseline: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in summary_rows:
        if row.get("variant") == "baseline_geo":
            baseline[(row.get("scope"), row.get("category"), row.get("k_shot"))] = row
    out: list[dict[str, Any]] = []
    fields = ["image_auroc_mean_agg", "image_auroc_valid_top5", "pixel_auroc", "aupro", "top5_gt_precision_mean", "unique_tp_count"]
    for row in summary_rows:
        base = baseline.get((row.get("scope"), row.get("category"), row.get("k_shot")))
        if base is None:
            continue
        record = {
            "scope": row.get("scope"),
            "category": row.get("category"),
            "k_shot": row.get("k_shot"),
            "variant": row.get("variant"),
        }
        for field in fields:
            record[field] = row.get(field)
            record[f"baseline_{field}"] = base.get(field)
            record[f"delta_{field}"] = safe_float(row.get(field)) - safe_float(base.get(field))
        out.append(record)
    return out


def normal_stats(rows: list[dict[str, Any]], field: str) -> tuple[float, float, float]:
    normals = [safe_float(row.get(field)) for row in rows if safe_int(row.get("image_label")) == 0]
    if len(normals) < 2:
        normals = [safe_float(row.get(field)) for row in rows]
    mean = finite_mean(normals)
    std = max(finite_std(normals), 1e-6)
    cv = float(std / max(abs(mean), 1e-6)) if np.isfinite(mean) else float("nan")
    return mean, std, cv


def zscore(value: float, mean: float, std: float) -> float:
    if not np.isfinite(value) or not np.isfinite(mean) or not np.isfinite(std) or std <= 1e-12:
        return 0.0
    return float((value - mean) / std)


def gate_value(row: dict[str, Any], variant: str, z: float, cv: float, args: argparse.Namespace) -> float:
    valid_ok = safe_float(row.get("valid_ratio")) >= args.gate_min_valid_ratio
    compact_ok = safe_float(row.get(f"{variant}_compactness")) >= args.gate_min_compactness
    z_ok = z >= args.gate_min_z
    stability_ok = (not np.isfinite(cv)) or cv <= args.gate_max_normal_cv
    weight = safe_float(row.get(f"{variant}_weight_mean"), 1.0)
    weight_ok = weight >= args.gate_min_branch_reliability if variant == "baseline_geo" else True
    if not (valid_ok and compact_ok and z_ok and stability_ok and weight_ok):
        return 0.0
    compact = min(max(safe_float(row.get(f"{variant}_compactness")), 0.0), 1.0)
    return float(compact * min(max(weight, 0.0), 1.0))


def cross_gate_value(row: dict[str, Any], z: float, cv: float, args: argparse.Namespace) -> float:
    valid_ok = safe_float(row.get("valid_ratio")) >= args.gate_min_valid_ratio
    compact_ok = safe_float(row.get("cross_compactness")) >= args.gate_min_compactness
    weight_ok = safe_float(row.get("cross_weight_mean")) >= args.gate_min_branch_reliability
    z_ok = z >= args.gate_min_z
    stability_ok = (not np.isfinite(cv)) or cv <= args.gate_max_normal_cv
    if not (valid_ok and compact_ok and weight_ok and z_ok and stability_ok):
        return 0.0
    return float(
        min(max(safe_float(row.get("cross_compactness")), 0.0), 1.0)
        * min(max(safe_float(row.get("cross_weight_mean")), 0.0), 1.0)
    )


def compute_fusion(records: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(str(row["category"]), safe_int(row["k_shot"]), safe_int(row["repeat_idx"]))].append(row)

    run_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for (category, k_shot, repeat_idx), rows in grouped.items():
        rgb_mean, rgb_std, _ = normal_stats(rows, "rgb_score")
        rgb_mean_score, rgb_mean_std, _ = normal_stats(rows, "rgb_mean_score")
        cross_mean, cross_std, cross_cv = normal_stats(rows, "cross_score")
        cross_mean_score, cross_mean_std, _ = normal_stats(rows, "cross_mean_score")
        labels = [safe_int(row.get("image_label")) for row in rows]
        method_scores: dict[str, list[float]] = {"rgb_only": [], "simple_average_mean": []}
        for variant in VARIANTS:
            method_scores[f"{variant}_gating"] = []
        variant_stats = {
            variant: {
                "top": normal_stats(rows, f"{variant}_{args.geo_fusion_aggregation}_score"),
                "mean": normal_stats(rows, f"{variant}_mean_score"),
            }
            for variant in VARIANTS
        }
        for row in rows:
            rgb_z = zscore(safe_float(row.get("rgb_score")), rgb_mean, rgb_std)
            rgb_mean_z = zscore(safe_float(row.get("rgb_mean_score")), rgb_mean_score, rgb_mean_std)
            cross_z = zscore(safe_float(row.get("cross_score")), cross_mean, cross_std)
            cross_mean_z = zscore(safe_float(row.get("cross_mean_score")), cross_mean_score, cross_mean_std)
            cross_gate = cross_gate_value(row, cross_z, cross_cv, args)
            sample_record = {
                "category": category,
                "k_shot": k_shot,
                "repeat_idx": repeat_idx,
                "defect_type": row.get("defect_type", ""),
                "sample_id": row.get("sample_id", ""),
                "image_label": row.get("image_label", 0),
                "npz_path": row.get("npz_path", ""),
                "valid_ratio": row.get("valid_ratio", ""),
                "rgb_only": rgb_z,
                "cross_gate": cross_gate,
            }
            method_scores["rgb_only"].append(rgb_z)
            for variant in VARIANTS:
                geo_mean, geo_std, geo_cv = variant_stats[variant]["top"]
                geo_z = zscore(safe_float(row.get(f"{variant}_{args.geo_fusion_aggregation}_score")), geo_mean, geo_std)
                geo_gate = gate_value(row, variant, geo_z, geo_cv, args)
                gated = rgb_z
                gated += args.gate_geo_weight * geo_gate * max(0.0, geo_z - rgb_z)
                gated += args.gate_cross_weight * cross_gate * max(0.0, cross_z - rgb_z)
                method = f"{variant}_gating"
                method_scores[method].append(gated)
                sample_record[f"{variant}_z"] = geo_z
                sample_record[f"{variant}_gate"] = geo_gate
                sample_record[method] = gated
            baseline_geo_mean, baseline_geo_std, _ = variant_stats["baseline_geo"]["mean"]
            baseline_geo_mean_z = zscore(safe_float(row.get("baseline_geo_mean_score")), baseline_geo_mean, baseline_geo_std)
            simple = float(np.mean([rgb_mean_z, baseline_geo_mean_z, cross_mean_z]))
            method_scores["simple_average_mean"].append(simple)
            sample_record["simple_average_mean"] = simple
            sample_rows.append(sample_record)
        for method, scores in method_scores.items():
            run_rows.append(
                {
                    "scope": "run",
                    "category": category,
                    "k_shot": k_shot,
                    "repeat_idx": repeat_idx,
                    "method": method,
                    "image_auroc": safe_auroc(labels, scores),
                    "n_images": len(rows),
                }
            )

    summary_rows = list(run_rows)
    for scope in REPORT_SCOPES:
        grouped_summary: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in run_rows:
            key = {
                "overall": ("OVERALL",),
                "category": (row["category"],),
                "k_shot": (row["k_shot"],),
                "category_k_shot": (row["category"], row["k_shot"]),
            }[scope]
            grouped_summary[(row["method"], *key)].append(row)
        for key, parts in sorted(grouped_summary.items(), key=lambda item: str(item[0])):
            method, *scope_key = key
            summary_rows.append(
                {
                    "scope": scope,
                    **group_label(scope, tuple(scope_key)),
                    "method": method,
                    "image_auroc_mean": finite_mean(safe_float(row.get("image_auroc")) for row in parts),
                    "image_auroc_std": finite_std(safe_float(row.get("image_auroc")) for row in parts),
                    "n_runs": len(parts),
                }
            )
    return summary_rows, sample_rows


def bootstrap_stability(fusion_rows: list[dict[str, Any]], bootstrap_iters: int, seed: int) -> list[dict[str, Any]]:
    run_rows = [row for row in fusion_rows if row.get("scope") == "run"]
    rgb_lookup = {
        (row.get("category"), row.get("k_shot"), row.get("repeat_idx")): safe_float(row.get("image_auroc"))
        for row in run_rows
        if row.get("method") == "rgb_only"
    }
    by_method: dict[str, list[float]] = defaultdict(list)
    for row in run_rows:
        method = str(row.get("method"))
        if method == "rgb_only":
            continue
        key = (row.get("category"), row.get("k_shot"), row.get("repeat_idx"))
        if key not in rgb_lookup:
            continue
        delta = safe_float(row.get("image_auroc")) - rgb_lookup[key]
        if np.isfinite(delta):
            by_method[method].append(delta)
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for method, deltas in sorted(by_method.items()):
        vals = np.asarray(deltas, dtype=np.float32)
        if vals.size == 0:
            continue
        boots = []
        for _ in range(max(1, bootstrap_iters)):
            sample = rng.choice(vals, size=vals.size, replace=True)
            boots.append(float(sample.mean()))
        boots_arr = np.asarray(boots, dtype=np.float32)
        out.append(
            {
                "method": method,
                "paired_runs": int(vals.size),
                "paired_delta_mean": float(vals.mean()),
                "paired_delta_std": float(vals.std(ddof=0)),
                "bootstrap_mean": float(boots_arr.mean()),
                "bootstrap_std": float(boots_arr.std(ddof=0)),
                "ci95_low": float(np.percentile(boots_arr, 2.5)),
                "ci95_high": float(np.percentile(boots_arr, 97.5)),
                "prob_delta_positive": float((boots_arr > 0).mean()),
            }
        )
    return out


def summarize_potato(records: list[dict[str, Any]], fusion_samples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    potato_records = [row for row in records if row.get("category") == "potato"]
    potato_fusion = [row for row in fusion_samples if row.get("category") == "potato"]
    rows: list[dict[str, Any]] = []
    for label_name, label_value in (("normal", 0), ("anomaly", 1), ("all", None)):
        parts = potato_records if label_value is None else [row for row in potato_records if safe_int(row.get("image_label")) == label_value]
        fusion_parts = potato_fusion if label_value is None else [row for row in potato_fusion if safe_int(row.get("image_label")) == label_value]
        record: dict[str, Any] = {"split": label_name, "n": len(parts)}
        for field in ("rgb_score", "cross_score", "valid_ratio"):
            record[f"{field}_mean"] = finite_mean(safe_float(row.get(field)) for row in parts)
            record[f"{field}_std"] = finite_std(safe_float(row.get(field)) for row in parts)
        record["cross_gate_mean"] = finite_mean(safe_float(row.get("cross_gate")) for row in fusion_parts)
        record["cross_gate_std"] = finite_std(safe_float(row.get("cross_gate")) for row in fusion_parts)
        for variant in VARIANTS:
            record[f"{variant}_score_mean"] = finite_mean(safe_float(row.get(f"{variant}_valid_top5_score")) for row in parts)
            record[f"{variant}_gate_mean"] = finite_mean(safe_float(row.get(f"{variant}_gate")) for row in fusion_parts)
        rows.append(record)
    failures = []
    for row in potato_fusion:
        margin = safe_float(row.get("baseline_geo_gating")) - safe_float(row.get("rgb_only"))
        if safe_int(row.get("image_label")) == 0 and margin > 0.0:
            failures.append({**row, "failure_type": "normal_score_inflated", "gating_minus_rgb": margin})
    failures.sort(key=lambda r: safe_float(r.get("gating_minus_rgb")), reverse=True)
    return rows, failures[:12]


def panel_from_array(arr: np.ndarray, size: int = 150, rgb: bool = False) -> Image.Image:
    if rgb:
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    else:
        img = Image.fromarray(normalize_to_uint8(arr), mode="L").convert("RGB")
    return img.resize((size, size), Image.Resampling.NEAREST if not rgb else Image.Resampling.BICUBIC)


def save_failure_sheet(row: dict[str, Any], out_path: Path) -> bool:
    npz_path = Path(str(row.get("npz_path", "")))
    if not npz_path.exists():
        return False
    maps = load_npz_maps(npz_path)
    variants = build_geo_variants(maps)
    panels = [
        ("RGB", panel_from_array(maps["rgb_image"], rgb=True)),
        ("Depth", panel_from_array(maps["xyz_vis"])),
        ("GT", panel_from_array(maps["gt_mask"])),
        ("R_rgb", panel_from_array(maps["R_rgb"])),
        ("R_geo", panel_from_array(maps["R_geo"])),
        ("R_cross", panel_from_array(maps["R_cross"])),
        ("multiscale", panel_from_array(variants["multiscale_surface_geo"])),
        ("support_norm", panel_from_array(variants["support_normalized_geo"])),
    ]
    label_h = 24
    title_h = 34
    w = 150 * len(panels)
    h = 150 + label_h + title_h
    sheet = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    title = (
        f"{row.get('failure_type','case')} {row.get('category','')} {row.get('defect_type','')} {row.get('sample_id','')} "
        f"gate-rgb={safe_float(row.get('gating_minus_rgb')):.3f}"
    )
    draw.text((4, 4), title[:190], fill=(0, 0, 0))
    for idx, (label, img) in enumerate(panels):
        x = idx * 150
        sheet.paste(img, (x, title_h))
        draw.text((x + 4, title_h + 152), label, fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return True


def save_failure_visuals(failures: list[dict[str, Any]], output_dir: Path, max_visuals: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(failures[:max_visuals]):
        out_path = (
            output_dir
            / "potato_failure_heatmaps"
            / f"{idx:02d}_{row.get('defect_type','defect')}_{row.get('sample_id','id')}.png"
        )
        if save_failure_sheet(row, out_path):
            rows.append(
                {
                    "failure_type": row.get("failure_type", ""),
                    "defect_type": row.get("defect_type", ""),
                    "sample_id": row.get("sample_id", ""),
                    "gating_minus_rgb": row.get("gating_minus_rgb", ""),
                    "source_npz": row.get("npz_path", ""),
                    "visual_path": str(out_path),
                }
            )
    return rows


def best_overall(rows: list[dict[str, Any]], key_field: str, value_field: str) -> dict[str, Any]:
    candidates = [
        row for row in rows if row.get("scope") == "overall" and row.get("category") == "OVERALL" and row.get("k_shot") == "ALL"
    ]
    if not candidates:
        return {}
    return max(candidates, key=lambda row: safe_float(row.get(value_field)))


def lookup_overall(rows: list[dict[str, Any]], field: str, value: str) -> dict[str, Any]:
    for row in rows:
        if row.get("scope") == "overall" and row.get("category") == "OVERALL" and row.get("k_shot") == "ALL" and row.get(field) == value:
            return row
    return {}


def write_report(
    output_dir: Path,
    geo_summary: list[dict[str, Any]],
    delta_rows: list[dict[str, Any]],
    fusion_rows: list[dict[str, Any]],
    stability_rows: list[dict[str, Any]],
    potato_summary: list[dict[str, Any]],
    failure_visuals: list[dict[str, Any]],
) -> None:
    def f(value: Any) -> str:
        val = safe_float(value)
        return "nan" if not np.isfinite(val) else f"{val:.4f}"

    overall = [
        row for row in geo_summary if row.get("scope") == "overall" and row.get("category") == "OVERALL" and row.get("k_shot") == "ALL"
    ]
    best_pixel = max(overall, key=lambda row: safe_float(row.get("pixel_auroc"))) if overall else {}
    best_precision = max(overall, key=lambda row: safe_float(row.get("top5_gt_precision_mean"))) if overall else {}
    baseline = lookup_overall(geo_summary, "variant", "baseline_geo")
    fusion_overall = [
        row for row in fusion_rows if row.get("scope") == "overall" and row.get("category") == "OVERALL" and row.get("k_shot") == "ALL"
    ]
    fusion_overall.sort(key=lambda row: safe_float(row.get("image_auroc_mean")), reverse=True)
    rgb = lookup_overall(fusion_rows, "method", "rgb_only")
    baseline_gate = lookup_overall(fusion_rows, "method", "baseline_geo_gating")
    best_gate = fusion_overall[0] if fusion_overall else {}
    stable = {row.get("method"): row for row in stability_rows}
    best_stability = stable.get(best_gate.get("method", ""), {})
    potato_all = next((row for row in potato_summary if row.get("split") == "all"), {})

    lines = [
        "# Targeted Geo Reconstruction Report",
        "",
        "## Geo Variants",
    ]
    for row in overall:
        lines.append(
            f"- {row.get('variant')}: mean image AUROC={f(row.get('image_auroc_mean_agg'))}, "
            f"valid_top5 image AUROC={f(row.get('image_auroc_valid_top5'))}, "
            f"pixel AUROC={f(row.get('pixel_auroc'))}, AUPRO={f(row.get('aupro'))}, "
            f"GT top5 precision={f(row.get('top5_gt_precision_mean'))}, unique TP={row.get('unique_tp_count')}"
        )
    lines.extend(
        [
            "",
            "## Fusion Stability",
        ]
    )
    for row in fusion_overall[:10]:
        stability = stable.get(row.get("method"), {})
        lines.append(
            f"- {row.get('method')}: image AUROC={f(row.get('image_auroc_mean'))} +- {f(row.get('image_auroc_std'))}; "
            f"paired delta vs RGB={f(stability.get('paired_delta_mean'))}, "
            f"95% CI=[{f(stability.get('ci95_low'))}, {f(stability.get('ci95_high'))}], "
            f"P(delta>0)={f(stability.get('prob_delta_positive'))}"
        )
    lines.extend(
        [
            "",
            "## Potato Diagnostic",
            f"- potato valid ratio mean={f(potato_all.get('valid_ratio_mean'))}; "
            f"baseline Geo gate mean={f(potato_all.get('baseline_geo_gate_mean'))}; "
            f"Cross gate mean={f(potato_all.get('cross_gate_mean'))}.",
            f"- saved potato failure heatmaps={len(failure_visuals)}.",
            "",
            "## Final Answers",
        ]
    )
    pixel_delta = safe_float(best_pixel.get("pixel_auroc")) - safe_float(baseline.get("pixel_auroc"))
    precision_delta = safe_float(best_precision.get("top5_gt_precision_mean")) - safe_float(baseline.get("top5_gt_precision_mean"))
    lines.append(
        f"1. Best pixel variant is {best_pixel.get('variant','NA')} with pixel AUROC {f(best_pixel.get('pixel_auroc'))} "
        f"(delta vs baseline {pixel_delta:.4f})."
    )
    lines.append(
        f"2. Best GT top5 precision variant is {best_precision.get('variant','NA')} with precision {f(best_precision.get('top5_gt_precision_mean'))} "
        f"(delta vs baseline {precision_delta:.4f})."
    )
    best_gate_delta = safe_float(best_gate.get("image_auroc_mean")) - safe_float(rgb.get("image_auroc_mean"))
    ci_low = safe_float(best_stability.get("ci95_low"))
    if np.isfinite(ci_low) and ci_low > 0.0:
        stability_text = "stable positive"
    elif np.isfinite(best_gate_delta) and best_gate_delta > 0.0:
        stability_text = "positive but not fully stable"
    else:
        stability_text = "not positive"
    lines.append(
        f"3. Best fusion is {best_gate.get('method','NA')} with AUROC {f(best_gate.get('image_auroc_mean'))}; "
        f"RGB-only is {f(rgb.get('image_auroc_mean'))}; gain={best_gate_delta:.4f}, judged {stability_text}."
    )
    if safe_int(potato_all.get("n")) == 0:
        lines.append("4. potato was not covered by this run, so the potato-specific failure conclusion is unavailable.")
    elif failure_visuals:
        lines.append("4. potato still needs stricter fallback analysis: failure heatmaps identify normal samples where gating raises the score.")
    else:
        lines.append("4. potato has no saved normal-score inflation cases under the current failure filter.")
    if pixel_delta > 0.005 or precision_delta > 0.005:
        lines.append("5. A heavier 3D encoder is not the immediate next step; first refine the winning lightweight Geo reconstruction.")
    else:
        lines.append("5. More complex 3D encoding is still needed because lightweight reconstruction did not clearly improve Geo localization.")
    (output_dir / "targeted_geo_reconstruction_report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compact targeted Geo reconstruction experiment.")
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--rgb_aggregation", choices=["valid_top1", "valid_top5"], default="valid_top5")
    parser.add_argument("--cross_aggregation", choices=["valid_top1", "valid_top5"], default="valid_top5")
    parser.add_argument("--geo_fusion_aggregation", choices=["mean", "valid_top5"], default="valid_top5")
    parser.add_argument("--bootstrap_iters", type=int, default=1000)
    parser.add_argument("--bootstrap_seed", type=int, default=0)
    parser.add_argument("--gate_min_valid_ratio", type=float, default=0.60)
    parser.add_argument("--gate_min_branch_reliability", type=float, default=0.85)
    parser.add_argument("--gate_min_compactness", type=float, default=0.20)
    parser.add_argument("--gate_min_z", type=float, default=0.50)
    parser.add_argument("--gate_max_normal_cv", type=float, default=2.50)
    parser.add_argument("--gate_geo_weight", type=float, default=0.25)
    parser.add_argument("--gate_cross_weight", type=float, default=0.35)
    parser.add_argument("--failure_visual_count", type=int, default=9)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = args.input_dir / "residual_samples.csv"
    if not sample_path.exists():
        raise FileNotFoundError(f"missing residual sample manifest: {sample_path}")
    records = collect_records(read_csv(sample_path), args.input_dir, set(args.k_shots), args.max_samples, args)
    if not records:
        raise RuntimeError("no records found for requested settings")
    geo_summary = compute_geo_summary(records)
    delta_rows = compute_delta_vs_baseline(geo_summary)
    fusion_rows, fusion_samples = compute_fusion(records, args)
    stability_rows = bootstrap_stability(fusion_rows, args.bootstrap_iters, args.bootstrap_seed)
    potato_summary, potato_failures = summarize_potato(records, fusion_samples)
    failure_visuals = save_failure_visuals(potato_failures, args.output_dir, args.failure_visual_count)

    public_records = [{k: v for k, v in row.items() if not k.startswith("_")} for row in records]
    write_csv(args.output_dir / "targeted_geo_variant_per_sample.csv", public_records)
    write_csv(args.output_dir / "targeted_geo_variant_metrics.csv", geo_summary)
    write_csv(args.output_dir / "targeted_geo_delta_vs_baseline.csv", delta_rows)
    write_csv(args.output_dir / "targeted_geo_fusion_metrics.csv", fusion_rows)
    write_csv(args.output_dir / "targeted_geo_fusion_per_sample.csv", fusion_samples)
    write_csv(args.output_dir / "targeted_geo_fusion_stability_bootstrap.csv", stability_rows)
    write_csv(args.output_dir / "potato_score_distribution.csv", potato_summary)
    write_csv(args.output_dir / "potato_failure_cases.csv", potato_failures)
    write_csv(args.output_dir / "potato_failure_visualizations_manifest.csv", failure_visuals)
    write_report(args.output_dir, geo_summary, delta_rows, fusion_rows, stability_rows, potato_summary, failure_visuals)
    print(f"[done] wrote {args.output_dir / 'targeted_geo_reconstruction_report.md'}")
    print(f"[done] wrote {args.output_dir / 'targeted_geo_variant_metrics.csv'}")
    print(f"[done] wrote {args.output_dir / 'targeted_geo_fusion_stability_bootstrap.csv'}")


if __name__ == "__main__":
    main()
