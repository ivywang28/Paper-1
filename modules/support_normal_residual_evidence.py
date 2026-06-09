from __future__ import annotations

"""
Support-normal residual evidence helpers for Workflow 6.4.

The helpers operate on support/query feature tokens. They do not consume test
labels, do not fuse branches, and do not produce a final anomaly score.
"""

from typing import Any

import numpy as np
from scipy import ndimage as ndi

from modules.cross_relation_tokenizer_pool import add_bias, project_common_tokens


EPS = 1e-8


def flatten_token_grid(tokens: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim == 4:
        n, gh, gw, dim = arr.shape
        return arr.reshape(n, gh * gw, dim), (gh, gw)
    if arr.ndim == 3:
        n, patches, _dim = arr.shape
        side = int(round(np.sqrt(patches)))
        grid = (side, side) if side * side == patches else (patches, 1)
        return arr, grid
    if arr.ndim == 2:
        patches, _dim = arr.shape
        side = int(round(np.sqrt(patches)))
        grid = (side, side) if side * side == patches else (patches, 1)
        return arr[None, ...], grid
    raise ValueError(f"tokens must be [N,H,W,D], [N,P,D], or [P,D], got {arr.shape}")


def flatten_valid(valid: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if valid is None:
        return np.ones(shape, dtype=bool)
    return np.asarray(valid, dtype=bool).reshape(shape)


def nearest_residual_vectors(
    support_tokens: np.ndarray,
    query_tokens: np.ndarray,
    support_valid: np.ndarray | None = None,
    query_valid: np.ndarray | None = None,
    neighbor_radius: int = 0,
    k_neighbors: int = 1,
    mode: str = "position",
) -> dict[str, np.ndarray]:
    support, grid = flatten_token_grid(support_tokens)
    query, q_grid = flatten_token_grid(query_tokens)
    if q_grid != grid:
        raise ValueError(f"query grid must match support grid, got {q_grid} and {grid}")
    valid_support = flatten_valid(support_valid, support.shape[:2])
    valid_query = flatten_valid(query_valid, query.shape[:2])
    residual = np.zeros_like(query, dtype=np.float32)
    scores = np.zeros(query.shape[:2], dtype=np.float32)
    ref_counts = np.zeros(query.shape[:2], dtype=np.int32)
    for sample_idx in range(query.shape[0]):
        for pos in range(query.shape[1]):
            if not valid_query[sample_idx, pos]:
                continue
            refs = reference_tokens(support, valid_support, grid, pos, neighbor_radius, mode)
            ref_counts[sample_idx, pos] = int(refs.shape[0])
            if refs.size == 0:
                continue
            diff = refs - query[sample_idx, pos][None, :]
            dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0))
            kk = max(1, min(int(k_neighbors), dist.size))
            idx = np.argpartition(dist, kk - 1)[:kk]
            ref = refs[idx].mean(axis=0)
            residual[sample_idx, pos] = query[sample_idx, pos] - ref
            scores[sample_idx, pos] = float(dist[idx].mean())
    gh, gw = grid
    return {
        "residual_vectors": residual.reshape(query.shape[0], gh, gw, query.shape[-1]).astype(np.float32),
        "score": scores.reshape(query.shape[0], gh, gw).astype(np.float32),
        "ref_counts": ref_counts.reshape(query.shape[0], gh, gw).astype(np.int32),
    }


def reference_tokens(
    support: np.ndarray,
    valid: np.ndarray,
    grid: tuple[int, int],
    pos: int,
    neighbor_radius: int,
    mode: str,
) -> np.ndarray:
    if mode == "global":
        refs = support[valid]
        return np.asarray(refs, dtype=np.float32)
    gh, gw = grid
    y, x = divmod(pos, gw)
    blocks = []
    radius = max(0, int(neighbor_radius))
    for yy in range(max(0, y - radius), min(gh, y + radius + 1)):
        for xx in range(max(0, x - radius), min(gw, x + radius + 1)):
            p = yy * gw + xx
            mask = valid[:, p]
            if np.any(mask):
                blocks.append(support[:, p][mask])
    if not blocks:
        return np.asarray(support[valid], dtype=np.float32)
    return np.concatenate(blocks, axis=0).astype(np.float32)


def bidirectional_common_residuals(head: Any, query_rgb_tokens: np.ndarray, query_geo_tokens: np.ndarray) -> dict[str, np.ndarray]:
    projector = getattr(head.tokenizer, "projector", None)
    required = ("rgb_mean", "rgb_std", "geo_mean", "geo_std", "rgb_basis", "geo_basis", "rgb_to_geo", "geo_to_rgb")
    if projector is None or not all(hasattr(projector, name) for name in required):
        raise ValueError("bidirectional residuals require a fitted CRT-lite projector")
    rgb, grid = flatten_token_grid(query_rgb_tokens)
    geo, geo_grid = flatten_token_grid(query_geo_tokens)
    if geo_grid != grid:
        raise ValueError(f"rgb and geo grids must match, got {grid} and {geo_grid}")
    rows_rgb_to_geo = []
    rows_geo_to_rgb = []
    for idx in range(rgb.shape[0]):
        rgb_z = (rgb[idx] - projector.rgb_mean) / projector.rgb_std
        geo_z = (geo[idx] - projector.geo_mean) / projector.geo_std
        rgb_proj, geo_proj = project_common_tokens(
            rgb_z,
            geo_z,
            projector.rgb_basis,
            projector.geo_basis,
            projector.token_normalization,
        )
        pred_geo = add_bias(rgb_proj) @ projector.rgb_to_geo
        pred_rgb = add_bias(geo_proj) @ projector.geo_to_rgb
        rows_rgb_to_geo.append(np.linalg.norm(pred_geo - geo_proj, axis=1))
        rows_geo_to_rgb.append(np.linalg.norm(pred_rgb - rgb_proj, axis=1))
    gh, gw = grid
    rgb_to_geo = np.asarray(rows_rgb_to_geo, dtype=np.float32).reshape(rgb.shape[0], gh, gw)
    geo_to_rgb = np.asarray(rows_geo_to_rgb, dtype=np.float32).reshape(rgb.shape[0], gh, gw)
    return {
        "rgb_to_geo": rgb_to_geo,
        "geo_to_rgb": geo_to_rgb,
        "bidirectional": (0.5 * rgb_to_geo + 0.5 * geo_to_rgb).astype(np.float32),
    }


def normal_subspace_deviation(
    support_tokens: np.ndarray,
    query_tokens: np.ndarray,
    support_valid: np.ndarray | None = None,
    query_valid: np.ndarray | None = None,
    max_components: int = 8,
) -> np.ndarray:
    support, grid = flatten_token_grid(support_tokens)
    query, q_grid = flatten_token_grid(query_tokens)
    if q_grid != grid:
        raise ValueError(f"query grid must match support grid, got {q_grid} and {grid}")
    valid_support = flatten_valid(support_valid, support.shape[:2])
    valid_query = flatten_valid(query_valid, query.shape[:2])
    fit = support[valid_support]
    if fit.size == 0:
        return np.zeros(query.shape[:2], dtype=np.float32).reshape(query.shape[0], *grid)
    center = fit.mean(axis=0)
    centered = fit - center[None, :]
    try:
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        vt = np.zeros((0, fit.shape[1]), dtype=np.float32)
    dim = fit.shape[1]
    keep = max(1, min(int(max_components), max(1, dim - 1), vt.shape[0]))
    basis = vt[:keep].astype(np.float32)
    out = np.zeros(query.shape[:2], dtype=np.float32)
    for idx in range(query.shape[0]):
        q = query[idx] - center[None, :]
        if basis.size:
            proj = (q @ basis.T) @ basis
            perp = q - proj
        else:
            perp = q
        out[idx] = np.linalg.norm(perp, axis=1)
        out[idx, ~valid_query[idx]] = 0.0
    return out.reshape(query.shape[0], *grid).astype(np.float32)


def residual_energy(residual_vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(residual_vectors, dtype=np.float32)
    return np.sum(arr * arr, axis=-1).astype(np.float32)


def region_consistency(score: np.ndarray, kernel: int = 3) -> np.ndarray:
    arr = np.asarray(score, dtype=np.float32)
    if arr.ndim == 3:
        return np.asarray([region_consistency(x, kernel) for x in arr], dtype=np.float32)
    k = max(1, int(kernel))
    mean = ndi.uniform_filter(arr, size=k, mode="nearest")
    mean_sq = ndi.uniform_filter(arr * arr, size=k, mode="nearest")
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return (1.0 / (var + EPS)).astype(np.float32)


def support_neighbor_persistence(scores_by_k: dict[int, np.ndarray]) -> np.ndarray:
    if not scores_by_k:
        return np.asarray([], dtype=np.float32)
    maps = [minmax01(arr) for _k, arr in sorted(scores_by_k.items())]
    stack = np.stack(maps, axis=0)
    mean = stack.mean(axis=0)
    stability = 1.0 - minmax01(stack.std(axis=0))
    return np.clip(mean * stability, 0.0, 1.0).astype(np.float32)


def field_variants(
    magnitude: np.ndarray,
    residual_vectors: np.ndarray,
    deviation: np.ndarray,
    scores_by_k: dict[int, np.ndarray],
    consistency_kernel: int = 3,
) -> dict[str, np.ndarray]:
    mag = minmax01(magnitude)
    energy = minmax01(residual_energy(residual_vectors))
    dev = minmax01(deviation)
    consistency = minmax01(region_consistency(magnitude, consistency_kernel))
    persistence = support_neighbor_persistence(scores_by_k)
    return {
        "magnitude_only": mag,
        "energy_only": energy,
        "normal_subspace_deviation_only": dev,
        "region_consistency_weighted": np.clip(mag * consistency, 0.0, 1.0).astype(np.float32),
        "support_neighbor_persistence": persistence,
        "energy_plus_deviation": np.clip(0.5 * energy + 0.5 * dev, 0.0, 1.0).astype(np.float32),
        "energy_plus_deviation_plus_consistency": np.clip((energy + dev + consistency) / 3.0, 0.0, 1.0).astype(np.float32),
    }


def minmax01(arr: np.ndarray) -> np.ndarray:
    values = np.asarray(arr, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    return np.nan_to_num(((values - lo) / max(hi - lo, EPS)).astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)


def map_distribution(arr: np.ndarray, raw_map_path: str) -> dict[str, Any]:
    values = np.asarray(arr, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"status": "no_finite_values", "shape": list(values.shape), "raw_map_path": raw_map_path}
    return {
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "median": float(np.median(finite)),
        "p1": float(np.percentile(finite, 1)),
        "p5": float(np.percentile(finite, 5)),
        "p50": float(np.percentile(finite, 50)),
        "p95": float(np.percentile(finite, 95)),
        "p99": float(np.percentile(finite, 99)),
        "has_nan": bool(np.isnan(values).any()),
        "has_inf": bool(np.isinf(values).any()),
        "nonzero_ratio": float(np.mean(finite != 0)),
        "shape": list(values.shape),
        "raw_map_path": raw_map_path,
    }


def high_response_stats(arr: np.ndarray, valid: np.ndarray, percentile: float = 95.0) -> dict[str, Any]:
    values = minmax01(arr)
    valid_mask = np.asarray(valid, dtype=bool)
    vals = values[valid_mask & np.isfinite(values)]
    if vals.size == 0:
        return {"connected_components": 0, "high_response_area_ratio": 0.0}
    threshold = float(np.percentile(vals, percentile))
    high = (values >= threshold) & valid_mask
    return {
        "threshold": threshold,
        "connected_components": int(count_connected_components(high)),
        "high_response_area_ratio": float(int(high.sum()) / max(int(valid_mask.sum()), 1)),
    }


def count_connected_components(mask: np.ndarray) -> int:
    high = np.asarray(mask, dtype=bool)
    if high.ndim != 2 or not bool(high.any()):
        return 0
    seen = np.zeros_like(high, dtype=bool)
    components = 0
    height, width = high.shape
    for y in range(height):
        for x in range(width):
            if not high[y, x] or seen[y, x]:
                continue
            components += 1
            stack = [(y, x)]
            seen[y, x] = True
            while stack:
                cy, cx = stack.pop()
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < height and 0 <= nx < width and high[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
    return components
