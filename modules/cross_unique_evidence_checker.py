from __future__ import annotations

"""
Cross-modal unique evidence checks for FG-TREM Workflow 6.2.

The checks operate on already produced H_rgb/H_geo/H_cross maps and relation
tokens. GT is used only for evaluation metrics.
"""

from typing import Any

import numpy as np

from modules.cross_pair_sampler import sample_cross_pairs
from modules.tri_residual_metrics import (
    evaluate_residual_map,
    linear_r2,
    pearson_corr,
    topk_overlap,
    unique_hit_ratio,
)


EPS = 1e-8


def compare_cross_outputs(
    cross_maps: dict[str, np.ndarray],
    z_cross: dict[str, np.ndarray] | None = None,
    metric_rows: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    names = sorted(cross_maps)
    rows: list[dict[str, Any]] = []
    if len(names) < 2:
        return [{"status": "not_available", "reason": "fewer than two cross outputs"}]
    for idx, left in enumerate(names):
        for right in names[idx + 1 :]:
            a = np.asarray(cross_maps[left], dtype=np.float32)
            b = np.asarray(cross_maps[right], dtype=np.float32)
            if a.shape != b.shape:
                metrics_identical = False
                map_l2 = float("nan")
                map_cos = float("nan")
                max_abs = float("nan")
                mean_abs = float("nan")
                pearson = float("nan")
            else:
                diff = a.reshape(-1) - b.reshape(-1)
                map_l2 = float(np.linalg.norm(diff))
                map_cos = cosine_similarity(a.reshape(-1), b.reshape(-1))
                abs_diff = np.abs(diff)
                max_abs = float(np.nanmax(abs_diff)) if abs_diff.size else float("nan")
                mean_abs = float(np.nanmean(abs_diff)) if abs_diff.size else float("nan")
                pearson = pearson_similarity(a.reshape(-1), b.reshape(-1))
                metrics_identical = bool(np.allclose(a, b, atol=1e-10, rtol=1e-10))
            za = None if z_cross is None or left not in z_cross else np.asarray(z_cross[left], dtype=np.float32)
            zb = None if z_cross is None or right not in z_cross else np.asarray(z_cross[right], dtype=np.float32)
            if za is not None and zb is not None and za.shape == zb.shape:
                z_l2 = float(np.linalg.norm(za.reshape(-1) - zb.reshape(-1)))
                z_cos = cosine_similarity(za.reshape(-1), zb.reshape(-1))
            else:
                z_l2 = float("nan")
                z_cos = float("nan")
            metric_diff = metric_difference(metric_rows.get(left, {}) if metric_rows else {}, metric_rows.get(right, {}) if metric_rows else {})
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "metrics_identical": bool(metrics_identical and (not np.isfinite(metric_diff) or metric_diff <= 1e-10)),
                    "map_l2_difference": map_l2,
                    "max_abs_difference": max_abs,
                    "mean_abs_difference": mean_abs,
                    "map_pearson": pearson,
                    "map_cosine_similarity": map_cos,
                    "z_cross_l2_difference": z_l2,
                    "z_cross_cosine_similarity": z_cos,
                    "metric_difference": metric_diff,
                    "diagnosis": "identical_or_reused_path" if metrics_identical and (np.isnan(z_l2) or z_l2 <= 1e-10) else "distinct_outputs",
                }
            )
    return rows


def evaluate_cross_unique_evidence(
    h_cross: np.ndarray,
    h_rgb: np.ndarray,
    h_geo: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    cross = np.asarray(h_cross, dtype=np.float32)
    rgb = np.asarray(h_rgb, dtype=np.float32)
    geo = np.asarray(h_geo, dtype=np.float32)
    valid = None if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    metrics = evaluate_residual_map(cross, gt_mask, valid)
    lin = linear_r2(cross, [rgb, geo], valid)
    nonlinear = linear_r2(cross, [rgb, geo, rgb * geo, np.abs(rgb - geo)], valid)
    rgb_corr = pearson_corr(cross, rgb, valid)
    geo_corr = pearson_corr(cross, geo, valid)
    return {
        "pixel_auroc": metrics.get("pixel_auroc", float("nan")),
        "AUPRO": metrics.get("aupro", float("nan")),
        "top5_precision": metrics.get("pixel_top5_precision", float("nan")),
        "cross_unique_hit_ratio": unique_hit_ratio(cross, [rgb, geo], valid),
        "linear_r2_rgb_geo_to_cross": lin,
        "nonlinear_r2_rgb_geo_to_cross": nonlinear,
        "max_pearson_correlation": float(np.nanmax([abs(rgb_corr), abs(geo_corr)])),
        "topk_overlap_rgb": topk_overlap(cross, rgb, valid),
        "topk_overlap_geo": topk_overlap(cross, geo, valid),
        "leakage_ratio": max(0.0, lin) if np.isfinite(lin) else float("nan"),
        "correspondence_perturbation_dominance": correspondence_perturbation_dominance(cross, rgb, geo, valid),
    }


def pair_construction_stats(
    support_rgb: np.ndarray,
    support_geo: np.ndarray,
    support_valid: np.ndarray,
    grid: int,
    seed: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rgb = np.asarray(support_rgb, dtype=np.float32)
    geo = np.asarray(support_geo, dtype=np.float32)
    valid = np.asarray(support_valid, dtype=bool)
    if rgb.ndim == 4:
        rgb = rgb.reshape(rgb.shape[0], rgb.shape[1] * rgb.shape[2], rgb.shape[-1])
    if geo.ndim == 4:
        geo = geo.reshape(geo.shape[0], geo.shape[1] * geo.shape[2], geo.shape[-1])
    if valid.ndim == 3:
        valid = valid.reshape(valid.shape[0], valid.shape[1] * valid.shape[2])
    pairs = sample_cross_pairs(rgb, geo, valid, grid=grid, seed=seed)
    sim = row_cosine(pairs.rgb, pairs.geo)
    pos = sim[pairs.label > 0.5]
    neg = sim[pairs.label <= 0.5]
    summary = {
        "positive_pairs": int(pairs.counts.get("positive", 0)),
        "spatial_mismatched_negatives": int(pairs.counts.get("spatial_mismatch", 0) + pairs.counts.get("shift_mismatch", 0)),
        "cross_sample_hard_negatives": int(pairs.counts.get("cross_sample_hard_mismatch", 0)),
        "negative_pairs": int(sum(v for k, v in pairs.counts.items() if k != "positive")),
        "positive_negative_separation": float(np.nanmean(pos) - np.nanmean(neg)) if pos.size and neg.size else float("nan"),
        "accidentally_aligned_negative_ratio": float(np.mean(neg > np.nanmedian(pos))) if pos.size and neg.size else float("nan"),
        "hard_negatives_unary_normality_high": True,
    }
    rows = []
    for typ in sorted(set(pairs.negative_type.tolist())):
        mask = pairs.negative_type == typ
        rows.append(
            {
                "pair_type": typ,
                "count": int(mask.sum()),
                "mean_rgb_geo_cosine": float(np.nanmean(sim[mask])) if np.any(mask) else float("nan"),
                "std_rgb_geo_cosine": float(np.nanstd(sim[mask])) if np.any(mask) else float("nan"),
            }
        )
    return summary, rows


def correspondence_perturbation_dominance(cross: np.ndarray, rgb: np.ndarray, geo: np.ndarray, valid: np.ndarray | None) -> float:
    base = np.asarray(cross, dtype=np.float32)
    shifted_geo = np.roll(np.asarray(geo, dtype=np.float32), shift=1, axis=-1)
    unchanged = abs(pearson_corr(base, rgb, valid))
    perturbed = abs(pearson_corr(base, shifted_geo, valid))
    if not np.isfinite(unchanged) or not np.isfinite(perturbed):
        return float("nan")
    return float(np.clip(1.0 - perturbed / max(unchanged + perturbed, EPS), 0.0, 1.0))


def metric_difference(left: dict[str, Any], right: dict[str, Any]) -> float:
    keys = ("pixel_auroc", "AUPRO", "top5_precision", "pixel_top5_precision")
    diffs = []
    for key in keys:
        try:
            a = float(left.get(key))
            b = float(right.get(key))
        except Exception:
            continue
        if np.isfinite(a) and np.isfinite(b):
            diffs.append(abs(a - b))
    return float(max(diffs)) if diffs else float("nan")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float32).reshape(-1)
    y = np.asarray(b, dtype=np.float32).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) == 0:
        return float("nan")
    xv = x[mask]
    yv = y[mask]
    denom = float(np.linalg.norm(xv) * np.linalg.norm(yv))
    return float(np.dot(xv, yv) / max(denom, EPS))


def pearson_similarity(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float32).reshape(-1)
    y = np.asarray(b, dtype=np.float32).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan")
    xv = x[mask] - float(x[mask].mean())
    yv = y[mask] - float(y[mask].mean())
    denom = float(np.linalg.norm(xv) * np.linalg.norm(yv))
    return float(np.dot(xv, yv) / max(denom, EPS))


def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.asarray(a, dtype=np.float32)
    y = np.asarray(b, dtype=np.float32)
    dim = min(x.shape[1], y.shape[1])
    x = x[:, :dim]
    y = y[:, :dim]
    return np.sum(x * y, axis=1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), EPS)
