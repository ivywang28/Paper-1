from __future__ import annotations

"""
Patch-level TopK precision using patch receptive-field overlap.
"""

from typing import Literal

import numpy as np

from modules.patch_to_pixel_mapper import PatchMappingRecord


PatchRule = Literal["any_overlap", "overlap_ratio_5"]


def patch_topk_overlap_precision(
    patch_scores: np.ndarray,
    mapping: list[PatchMappingRecord],
    ratio: float = 0.05,
    rule: PatchRule = "any_overlap",
) -> float:
    scores = np.asarray(patch_scores, dtype=np.float32)
    flat_scores = scores.reshape(-1)
    valid_indices = np.asarray([row.patch_index for row in mapping if np.isfinite(flat_scores[row.patch_index])], dtype=np.int64)
    if valid_indices.size == 0:
        return float("nan")
    k = max(1, int(np.ceil(valid_indices.size * float(ratio))))
    chosen = top_indices(flat_scores, valid_indices, k)
    return precision_for_indices(chosen, mapping, rule)


def patch_topk_fixed(
    patch_scores: np.ndarray,
    mapping: list[PatchMappingRecord],
    k: int = 5,
    rule: PatchRule = "any_overlap",
) -> float:
    scores = np.asarray(patch_scores, dtype=np.float32).reshape(-1)
    valid_indices = np.asarray([row.patch_index for row in mapping if np.isfinite(scores[row.patch_index])], dtype=np.int64)
    if valid_indices.size == 0:
        return float("nan")
    chosen = top_indices(scores, valid_indices, max(1, min(int(k), valid_indices.size)))
    return precision_for_indices(chosen, mapping, rule)


def top_indices(scores: np.ndarray, valid_indices: np.ndarray, k: int) -> np.ndarray:
    vals = scores[valid_indices]
    order = np.argsort(vals, kind="mergesort")[-k:]
    return valid_indices[order]


def precision_for_indices(indices: np.ndarray, mapping: list[PatchMappingRecord], rule: PatchRule) -> float:
    by_index = {row.patch_index: row for row in mapping}
    hits = []
    for idx in indices:
        row = by_index[int(idx)]
        hits.append(row.gt_any_overlap if rule == "any_overlap" else row.gt_overlap_ratio_5)
    return float(np.mean(hits)) if hits else float("nan")
