from __future__ import annotations

"""
Normal-only RGB-3D patch pair sampler for correspondence learning.

Purpose:
Construct aligned positives and mismatched negatives from normal support
features only. It never uses test GT, anomaly labels, H_rgb, or H_geo maps.

Example:
pairs = sample_cross_pairs(support_rgb, support_geo, support_valid, grid=16)
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class CrossPairBatch:
    rgb: np.ndarray
    geo: np.ndarray
    pos: np.ndarray
    label: np.ndarray
    negative_type: np.ndarray
    counts: dict[str, int]


def sample_cross_pairs(
    support_rgb: np.ndarray,
    support_geo: np.ndarray,
    support_valid: np.ndarray,
    grid: int,
    seed: int = 0,
    max_pairs_per_type: int = 20000,
) -> CrossPairBatch:
    rgb = np.asarray(support_rgb, dtype=np.float32)
    geo = np.asarray(support_geo, dtype=np.float32)
    valid = np.asarray(support_valid, dtype=bool)
    if rgb.shape[:2] != geo.shape[:2] or rgb.shape[:2] != valid.shape:
        raise ValueError("support_rgb, support_geo and support_valid must share [N, P].")
    rng = np.random.default_rng(seed)
    positives = [(i, p, i, p, "positive") for i in range(rgb.shape[0]) for p in range(grid * grid) if valid[i, p]]
    local_neg = []
    shift_neg = []
    cross_neg = []
    for i in range(rgb.shape[0]):
        for p in range(grid * grid):
            if not valid[i, p]:
                continue
            neigh = [q for q in patch_neighbors(p, grid, 1) if q != p and valid[i, q]]
            if neigh:
                q = int(rng.choice(neigh))
                local_neg.append((i, p, i, q, "spatial_mismatch"))
            y, x = divmod(p, grid)
            q = y * grid + ((x + 1) % grid)
            if q != p and valid[i, q]:
                shift_neg.append((i, p, i, q, "shift_mismatch"))
            if rgb.shape[0] > 1:
                j = int(rng.integers(0, rgb.shape[0] - 1))
                if j >= i:
                    j += 1
                candidates = np.flatnonzero(valid[j])
                if candidates.size:
                    q = int(rng.choice(candidates))
                    cross_neg.append((i, p, j, q, "cross_sample_hard_mismatch"))
    rows = subsample(positives, max_pairs_per_type, rng)
    rows += subsample(local_neg, max_pairs_per_type, rng)
    rows += subsample(shift_neg, max_pairs_per_type, rng)
    rows += subsample(cross_neg, max_pairs_per_type, rng)
    if not rows:
        raise ValueError("No valid correspondence pairs could be sampled.")
    rgb_rows = []
    geo_rows = []
    pos_rows = []
    labels = []
    types = []
    for ri, rp, gi, gp, typ in rows:
        rgb_rows.append(rgb[ri, rp])
        geo_rows.append(geo[gi, gp])
        pos_rows.append(rp)
        labels.append(1.0 if typ == "positive" else 0.0)
        types.append(typ)
    type_arr = np.asarray(types, dtype=object)
    counts = {name: int(np.sum(type_arr == name)) for name in sorted(set(types))}
    return CrossPairBatch(
        rgb=np.asarray(rgb_rows, dtype=np.float32),
        geo=np.asarray(geo_rows, dtype=np.float32),
        pos=np.asarray(pos_rows, dtype=np.int64),
        label=np.asarray(labels, dtype=np.float32),
        negative_type=type_arr,
        counts=counts,
    )


def patch_neighbors(pos: int, grid: int, radius: int) -> list[int]:
    y, x = divmod(pos, grid)
    out = []
    for yy in range(max(0, y - radius), min(grid, y + radius + 1)):
        for xx in range(max(0, x - radius), min(grid, x + radius + 1)):
            out.append(yy * grid + xx)
    return out


def subsample(rows: list[tuple[int, int, int, int, str]], limit: int, rng: np.random.Generator) -> list[tuple[int, int, int, int, str]]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    idx = rng.choice(len(rows), size=limit, replace=False)
    return [rows[int(i)] for i in idx]

