from __future__ import annotations

"""
Evaluation helpers for FG-TREM tri-residual maps.

GT is used only for evaluation and diagnostics.
"""

from typing import Any

import numpy as np

from diagnostics.geometry_detectability_audit import evaluate_score_map


EPS = 1e-8


def evaluate_residual_map(score: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None) -> dict[str, float]:
    return evaluate_score_map(np.asarray(score, dtype=np.float32), np.asarray(gt, dtype=np.uint8), valid)


def pearson_corr(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
    x = np.asarray(a, dtype=np.float32)
    y = np.asarray(b, dtype=np.float32)
    mask = np.isfinite(x) & np.isfinite(y)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    if int(mask.sum()) < 3:
        return float("nan")
    xv = x[mask] - float(x[mask].mean())
    yv = y[mask] - float(y[mask].mean())
    denom = float(np.sqrt(np.sum(xv * xv) * np.sum(yv * yv)))
    return float(np.sum(xv * yv) / max(denom, EPS))


def spearman_corr(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
    x = np.asarray(a, dtype=np.float32)
    y = np.asarray(b, dtype=np.float32)
    mask = np.isfinite(x) & np.isfinite(y)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    if int(mask.sum()) < 3:
        return float("nan")
    return pearson_corr(rankdata(x[mask]), rankdata(y[mask]))


def topk_overlap(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None, ratio: float = 0.05) -> float:
    mask_a = topk_mask(a, valid, ratio)
    mask_b = topk_mask(b, valid, ratio)
    union = np.logical_or(mask_a, mask_b)
    if not np.any(union):
        return float("nan")
    return float(np.logical_and(mask_a, mask_b).sum() / max(union.sum(), 1))


def unique_hit_ratio(target: np.ndarray, others: list[np.ndarray], valid: np.ndarray | None = None, ratio: float = 0.05) -> float:
    target_top = topk_mask(target, valid, ratio)
    other = np.zeros(target_top.shape, dtype=bool)
    for arr in others:
        other |= topk_mask(arr, valid, ratio)
    if not np.any(target_top):
        return float("nan")
    return float(np.logical_and(target_top, ~other).sum() / max(target_top.sum(), 1))


def linear_r2(target: np.ndarray, predictors: list[np.ndarray], valid: np.ndarray | None = None) -> float:
    y = np.asarray(target, dtype=np.float32)
    mask = np.isfinite(y)
    cols = []
    for pred in predictors:
        p = np.asarray(pred, dtype=np.float32)
        mask &= np.isfinite(p)
        cols.append(p)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    if int(mask.sum()) < len(cols) + 2:
        return float("nan")
    yv = y[mask].reshape(-1, 1)
    x = np.stack([p[mask] for p in cols], axis=1)
    x = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float32)], axis=1)
    try:
        beta = np.linalg.lstsq(x, yv, rcond=None)[0]
        pred = x @ beta
    except np.linalg.LinAlgError:
        return float("nan")
    ss_res = float(np.sum((yv - pred) ** 2))
    ss_tot = float(np.sum((yv - yv.mean()) ** 2))
    return float(1.0 - ss_res / max(ss_tot, EPS))


def branch_nonredundancy(rgb: np.ndarray, geo: np.ndarray, cross: np.ndarray, valid: np.ndarray | None = None) -> dict[str, float]:
    return {
        "rgb_geo_pearson": pearson_corr(rgb, geo, valid),
        "rgb_cross_pearson": pearson_corr(rgb, cross, valid),
        "geo_cross_pearson": pearson_corr(geo, cross, valid),
        "rgb_geo_spearman": spearman_corr(rgb, geo, valid),
        "rgb_cross_spearman": spearman_corr(rgb, cross, valid),
        "geo_cross_spearman": spearman_corr(geo, cross, valid),
        "rgb_geo_top5_overlap": topk_overlap(rgb, geo, valid),
        "rgb_cross_top5_overlap": topk_overlap(rgb, cross, valid),
        "geo_cross_top5_overlap": topk_overlap(geo, cross, valid),
        "cross_r2_linear_rgb_geo": linear_r2(cross, [rgb, geo], valid),
        "cross_r2_nonlinear_rgb_geo": linear_r2(cross, [rgb, geo, rgb * geo, np.abs(rgb - geo)], valid),
        "cross_unique_hit_ratio": unique_hit_ratio(cross, [rgb, geo], valid),
        "leakage_ratio": max(0.0, linear_r2(cross, [rgb, geo], valid)),
    }


def topk_mask(score: np.ndarray, valid: np.ndarray | None = None, ratio: float = 0.05) -> np.ndarray:
    arr = np.asarray(score, dtype=np.float32)
    mask = np.isfinite(arr)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    out = np.zeros(arr.shape, dtype=bool)
    idx = np.flatnonzero(mask.reshape(-1))
    if idx.size == 0:
        return out
    vals = arr.reshape(-1)[idx]
    k = max(1, int(np.ceil(idx.size * ratio)))
    out.reshape(-1)[idx[np.argsort(vals, kind="mergesort")[-k:]]] = True
    return out


def rankdata(x: np.ndarray) -> np.ndarray:
    vals = np.asarray(x, dtype=np.float32).reshape(-1)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(vals.shape, dtype=np.float32)
    ranks[order] = np.arange(vals.size, dtype=np.float32)
    return ranks


def finite_mean(values: list[Any]) -> float:
    vals = []
    for value in values:
        try:
            v = float(value)
        except Exception:
            continue
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")
