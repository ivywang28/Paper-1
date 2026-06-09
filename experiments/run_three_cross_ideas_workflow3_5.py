from __future__ import annotations

"""
Workflow 3.5: compare three Cross-only correspondence residual ideas.

Purpose:
Evaluate Cross-modal correspondence residual variants for innovation point 1
without changing frozen RGB/Geo residual maps, without image-level fusion, and
without reliability gating or innovation point 2 logic.

Example:
python experiments/run_three_cross_ideas_workflow3_5.py \
  --single_input_dir outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe \
  --multi_input_dir outputs/residual_disentanglement_dinov2_multilayer_surface_adapter_vfilter_probe \
  --enhanced_input_dir outputs/enhanced_decoupled_residual_evidence_probe \
  --workflow3_dir outputs/cross_relation_decoupling_workflow3_probe \
  --perturbation_dir outputs/residual_perturbation_probe_dinov2_vfilter_pure_cross \
  --output_dir outputs/workflow3_5_three_cross_ideas_probe \
  --k_shots 1 --save_heatmaps
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from enhanced_decoupled_residual_evidence import load_feature_payload, patch_neighbors, row_key  # noqa: E402
from run_cross_relation_decoupling_workflow3 import (  # noqa: E402
    draw_panel,
    leakage_ratio,
    load_enhanced_maps,
    load_perturbation_matrix,
)
from run_geo_regression_diagnostic import enhanced_rows_by_key, selected_rows  # noqa: E402
from run_residual_disentanglement import compute_aupro  # noqa: E402
from run_targeted_geo_reconstruction import (  # noqa: E402
    aggregate_image_score,
    finite_mean,
    gt_topk_precision,
    positive_robust_z,
    read_csv,
    safe_auroc,
    safe_float,
    safe_int,
    support_like_normalize,
    topk_mask,
)
from stronger_decoupled_residuals import fit_relation_projection, linear_r2, relation_features, safe_corr, tiny_kcentroids, topk_jaccard  # noqa: E402


BASELINE_EXPECTED = {
    "B0_baseline_H_cross": {
        "pixel_auroc": 0.8402,
        "aupro": 0.5783,
        "top5_precision": 0.1688,
        "cross_r2_linear_rgb_geo": 0.3876,
        "cross_r2_nonlinear_rgb_geo": 0.4079,
        "leakage_ratio": 0.0369,
    },
    "B1_X2_mad_z_cross": {
        "pixel_auroc": 0.8399,
        "aupro": 0.5853,
        "top5_precision": 0.1688,
        "cross_r2_linear_rgb_geo": 0.3456,
        "cross_r2_nonlinear_rgb_geo": 0.3673,
    },
}

A_VARIANTS = (
    "A_P0_compatibility",
    "A_P1_relation_memory_l2",
    "A_P2_relation_memory_cosine",
    "A_P3_position_aware_relation_memory",
    "A_P4_kcentroid_relation_memory",
    "A_P5_relation_classifier_residual",
    "A_P6_hybrid_relation_residual",
)
BASELINE_VARIANTS = ("B0_baseline_H_cross", "B1_X2_mad_z_cross")
FIXED_A_FOR_B = "A_P6_hybrid_relation_residual"
FIXED_A_FOR_C = "A_P6_hybrid_relation_residual"
FIXED_B_FOR_C = "B_A1_anchor_baseB1_A_P6_m0_0.4_lam_0.1_q95_a5"
FIXED_C_FOR_COMBO = "C_R2_B1_joint_guided_r1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Workflow 3.5 Cross-only A/B/C comparison.")
    parser.add_argument(
        "--single_input_dir",
        type=Path,
        default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"),
    )
    parser.add_argument(
        "--multi_input_dir",
        type=Path,
        default=Path("outputs/residual_disentanglement_dinov2_multilayer_surface_adapter_vfilter_probe"),
    )
    parser.add_argument("--enhanced_input_dir", type=Path, default=Path("outputs/enhanced_decoupled_residual_evidence_probe"))
    parser.add_argument("--workflow3_dir", type=Path, default=Path("outputs/cross_relation_decoupling_workflow3_probe"))
    parser.add_argument("--perturbation_dir", type=Path, default=Path("outputs/residual_perturbation_probe_dinov2_vfilter_pure_cross"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow3_5_three_cross_ideas_probe"))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--relation_dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_perturbation_samples", type=int, default=20)
    parser.add_argument("--max_visuals_per_variant", type=int, default=2)
    parser.add_argument("--save_heatmaps", action="store_true")
    return parser.parse_args(argv)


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


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / np.maximum(np.linalg.norm(x.astype(np.float32), axis=1, keepdims=True), 1e-6)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float32), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def sample_key(row: dict[str, str]) -> str:
    return "|".join(map(str, row_key(row)))


def group_rows(rows: list[dict[str, str]]) -> dict[tuple[str, int, int], list[dict[str, str]]]:
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("category", ""), safe_int(row.get("k_shot")), safe_int(row.get("repeat_idx")))].append(row)
    return grouped


def cosine_global_memory(support: np.ndarray, query: np.ndarray) -> np.ndarray:
    ref = l2_normalize(support.reshape(-1, support.shape[-1]))
    q = l2_normalize(query)
    out = np.zeros((query.shape[0],), dtype=np.float32)
    for start in range(0, query.shape[0], 64):
        sims = q[start : start + 64] @ ref.T
        out[start : start + sims.shape[0]] = 1.0 - np.max(sims, axis=1)
    return np.maximum(out, 0.0).astype(np.float32)


def global_memory_l2(support: np.ndarray, query: np.ndarray) -> np.ndarray:
    ref = support.reshape(-1, support.shape[-1]).astype(np.float32)
    out = np.zeros((query.shape[0],), dtype=np.float32)
    for start in range(0, query.shape[0], 64):
        q = query[start : start + 64].astype(np.float32)
        diff = q[:, None, :] - ref[None, :, :]
        out[start : start + q.shape[0]] = np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0)).min(axis=1)
    return out


def position_memory_l2(support: np.ndarray, query: np.ndarray, grid: int, radius: int = 1) -> np.ndarray:
    out = np.zeros((grid * grid,), dtype=np.float32)
    for pos in range(grid * grid):
        refs = support[:, patch_neighbors(pos, grid, radius), :].reshape(-1, support.shape[-1])
        diff = refs - query[pos : pos + 1]
        out[pos] = float(np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0)).min())
    return out


def position_kcentroid_l2(support: np.ndarray, query: np.ndarray, grid: int, k: int = 3) -> np.ndarray:
    out = np.zeros((grid * grid,), dtype=np.float32)
    for pos in range(grid * grid):
        refs = support[:, pos, :].reshape(-1, support.shape[-1])
        centroids = tiny_kcentroids(refs, min(k, max(1, refs.shape[0]))) if refs.shape[0] > 1 else refs
        diff = centroids - query[pos : pos + 1]
        out[pos] = float(np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0)).min())
    return out


def projected_modalities(
    rgb: np.ndarray,
    geo: np.ndarray,
    rgb_basis: np.ndarray,
    geo_basis: np.ndarray,
    rgb_stats: np.ndarray,
    geo_stats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rgb_mean, rgb_std = rgb_stats[:1], rgb_stats[1:]
    geo_mean, geo_std = geo_stats[:1], geo_stats[1:]
    rgb_proj = ((rgb.astype(np.float32) - rgb_mean) / rgb_std) @ rgb_basis
    geo_proj = ((geo.astype(np.float32) - geo_mean) / geo_std) @ geo_basis
    return l2_normalize(rgb_proj), l2_normalize(geo_proj)


def negative_pair_counts(n_support: int, patches: int, grid: int) -> dict[str, int]:
    far = 0
    local = 0
    shift = 0
    for pos in range(patches):
        y, x = divmod(pos, grid)
        shifted = (y * grid + ((x + 1) % grid)) != pos
        shift += int(shifted)
        for q in range(patches):
            qy, qx = divmod(q, grid)
            if q == pos:
                continue
            dist = abs(qy - y) + abs(qx - x)
            far += int(dist >= 4)
            local += int(dist <= 2)
    return {
        "positive_pairs": n_support * patches,
        "spatial_shift_negative_pairs": n_support * shift,
        "same_object_far_negative_pairs": n_support * far,
        "local_neighbor_negative_pairs": n_support * local,
        "support_to_support_negative_pairs": max(n_support * (n_support - 1), 0) * patches,
        "shuffled_geo_negative_pairs": n_support * patches,
    }


def make_shifted_geo(geo: np.ndarray, grid: int, shift: int = 1) -> np.ndarray:
    arr = geo.reshape(grid, grid, geo.shape[-1])
    return np.roll(arr, shift=shift, axis=1).reshape(grid * grid, geo.shape[-1])


def make_far_geo(geo: np.ndarray, grid: int) -> np.ndarray:
    arr = geo.reshape(grid, grid, geo.shape[-1])
    return np.roll(np.roll(arr, shift=max(grid // 2, 1), axis=0), shift=max(grid // 2, 1), axis=1).reshape(grid * grid, geo.shape[-1])


def make_local_geo(geo: np.ndarray, grid: int) -> np.ndarray:
    arr = geo.reshape(grid, grid, geo.shape[-1])
    return np.roll(arr, shift=1, axis=0).reshape(grid * grid, geo.shape[-1])


def fit_relation_classifier(
    support_rgb: np.ndarray,
    support_geo: np.ndarray,
    rgb_basis: np.ndarray,
    geo_basis: np.ndarray,
    rgb_stats: np.ndarray,
    geo_stats: np.ndarray,
    grid: int,
) -> tuple[np.ndarray, dict[str, int]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    neg_counts = negative_pair_counts(support_rgb.shape[0], support_rgb.shape[1], grid)
    for idx in range(support_rgb.shape[0]):
        rgb = support_rgb[idx]
        geo = support_geo[idx]
        pos = relation_features(rgb, geo, rgb_basis, geo_basis, rgb_stats, geo_stats)
        neg_shift = relation_features(rgb, make_shifted_geo(geo, grid, 1), rgb_basis, geo_basis, rgb_stats, geo_stats)
        neg_far = relation_features(rgb, make_far_geo(geo, grid), rgb_basis, geo_basis, rgb_stats, geo_stats)
        neg_local = relation_features(rgb, make_local_geo(geo, grid), rgb_basis, geo_basis, rgb_stats, geo_stats)
        xs.extend([pos, neg_shift, neg_far, neg_local])
        ys.extend(
            [
                np.ones((pos.shape[0],), dtype=np.float32),
                np.zeros((neg_shift.shape[0],), dtype=np.float32),
                np.zeros((neg_far.shape[0],), dtype=np.float32),
                np.zeros((neg_local.shape[0],), dtype=np.float32),
            ]
        )
    x = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.float32)
    x_mean = x.mean(axis=0, keepdims=True)
    x_std = np.maximum(x.std(axis=0, keepdims=True), 1e-6)
    xz = (x - x_mean) / x_std
    design = np.concatenate([xz, np.ones((xz.shape[0], 1), dtype=np.float32)], axis=1).astype(np.float64)
    reg = np.eye(design.shape[1], dtype=np.float64) * 1e-3
    reg[-1, -1] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y.astype(np.float64))
    packed = np.concatenate([x_mean.reshape(-1), x_std.reshape(-1), coef.astype(np.float32)], axis=0).astype(np.float32)
    neg_counts["classifier_training_pairs"] = int(y.size)
    neg_counts["classifier_positive_pairs"] = int(y.sum())
    neg_counts["classifier_negative_pairs"] = int(y.size - y.sum())
    return packed, neg_counts


def classifier_residual(rel: np.ndarray, packed: np.ndarray) -> np.ndarray:
    dim = rel.shape[1]
    x_mean = packed[:dim].reshape(1, dim)
    x_std = packed[dim : 2 * dim].reshape(1, dim)
    coef = packed[2 * dim :]
    xz = (rel.astype(np.float32) - x_mean) / np.maximum(x_std, 1e-6)
    design = np.concatenate([xz, np.ones((xz.shape[0], 1), dtype=np.float32)], axis=1)
    prob = sigmoid(design @ coef)
    return (1.0 - prob).astype(np.float32)


def fit_support_projector(group: list[dict[str, str]], cache_dir: Path, grid: int, relation_dim: int) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    first = group[0]
    category = first.get("category", "")
    support_ids = [sid for sid in str(first.get("support_samples", "")).split(";") if sid]
    payloads = [load_feature_payload(cache_dir, category, "train", "good", sid) for sid in support_ids]
    payloads = [p for p in payloads if p is not None and "rgb_feat" in p and "geo_feat" in p]
    if not payloads:
        return None, {"projector_status": "missing_support_payload", "category": category}
    support_rgb = np.stack([p["rgb_feat"] for p in payloads], axis=0).astype(np.float32)
    support_geo = np.stack([p["geo_feat"] for p in payloads], axis=0).astype(np.float32)
    rgb_basis, geo_basis, rgb_stats, geo_stats = fit_relation_projection(support_rgb, support_geo, relation_dim)
    support_rel = np.stack(
        [relation_features(support_rgb[i], support_geo[i], rgb_basis, geo_basis, rgb_stats, geo_stats) for i in range(support_rgb.shape[0])],
        axis=0,
    ).astype(np.float32)
    support_rgb_proj = []
    support_geo_proj = []
    for i in range(support_rgb.shape[0]):
        zr, zg = projected_modalities(support_rgb[i], support_geo[i], rgb_basis, geo_basis, rgb_stats, geo_stats)
        support_rgb_proj.append(zr)
        support_geo_proj.append(zg)
    clf, pair_counts = fit_relation_classifier(support_rgb, support_geo, rgb_basis, geo_basis, rgb_stats, geo_stats, grid)
    pos_cls = np.concatenate([classifier_residual(support_rel[i], clf) for i in range(support_rel.shape[0])], axis=0)
    pos_compat = []
    for zr, zg in zip(support_rgb_proj, support_geo_proj):
        pos_compat.append(1.0 - np.sum(zr * zg, axis=1))
    support_tail = np.concatenate([pos_cls, *pos_compat], axis=0).astype(np.float32)
    pair_counts["requested_relation_dim"] = int(relation_dim)
    pair_counts["actual_relation_dim"] = int(rgb_basis.shape[1])
    pair_counts["negative_positive_ratio"] = float(
        sum(pair_counts[k] for k in pair_counts if k.endswith("negative_pairs")) / max(pair_counts["positive_pairs"], 1)
    )
    state = {
        "support_rgb": support_rgb,
        "support_geo": support_geo,
        "support_relation": support_rel,
        "support_rgb_proj": np.stack(support_rgb_proj, axis=0).astype(np.float32),
        "support_geo_proj": np.stack(support_geo_proj, axis=0).astype(np.float32),
        "rgb_basis": rgb_basis,
        "geo_basis": geo_basis,
        "rgb_stats": rgb_stats,
        "geo_stats": geo_stats,
        "classifier": clf,
        "support_tail": support_tail,
    }
    status = {"projector_status": "ok", "category": category, **pair_counts}
    return state, status


def build_a_variants(query_rgb: np.ndarray, query_geo: np.ndarray, state: dict[str, Any], valid: np.ndarray, grid: int) -> dict[str, np.ndarray]:
    rgb_basis = state["rgb_basis"]
    geo_basis = state["geo_basis"]
    rgb_stats = state["rgb_stats"]
    geo_stats = state["geo_stats"]
    rel = relation_features(query_rgb, query_geo, rgb_basis, geo_basis, rgb_stats, geo_stats)
    zr, zg = projected_modalities(query_rgb, query_geo, rgb_basis, geo_basis, rgb_stats, geo_stats)
    compat = (1.0 - np.sum(zr * zg, axis=1)).reshape(grid, grid).astype(np.float32)
    mem_l2 = global_memory_l2(state["support_relation"], rel).reshape(grid, grid)
    mem_cos = cosine_global_memory(state["support_relation"], rel).reshape(grid, grid)
    pos_mem = position_memory_l2(state["support_relation"], rel, grid, radius=1).reshape(grid, grid)
    kcent = position_kcentroid_l2(state["support_relation"], rel, grid, k=3).reshape(grid, grid)
    cls = classifier_residual(rel, state["classifier"]).reshape(grid, grid)
    hybrid = 0.55 * support_like_normalize(pos_mem, valid) + 0.45 * support_like_normalize(cls, valid)
    return {
        "A_P0_compatibility": compat,
        "A_P1_relation_memory_l2": mem_l2.astype(np.float32),
        "A_P2_relation_memory_cosine": mem_cos.astype(np.float32),
        "A_P3_position_aware_relation_memory": pos_mem.astype(np.float32),
        "A_P4_kcentroid_relation_memory": kcent.astype(np.float32),
        "A_P5_relation_classifier_residual": cls.astype(np.float32),
        "A_P6_hybrid_relation_residual": hybrid.astype(np.float32),
    }


def anchor_residual(base: np.ndarray, rel: np.ndarray, support_tail: np.ndarray, valid: np.ndarray, m0: float, lambda_rel: float, q: float, a: float) -> np.ndarray:
    ref = support_tail[np.isfinite(support_tail)].astype(np.float32)
    if ref.size < 4:
        ref = rel[valid.astype(bool) & np.isfinite(rel)].astype(np.float32)
    tau = max(float(np.quantile(ref, q)) if ref.size else 1.0, 1e-6)
    z_rel = np.maximum(rel.astype(np.float32) / tau, 0.0)
    mask = sigmoid(a * (z_rel - 1.0))
    out = base.astype(np.float32) * (m0 + (1.0 - m0) * mask) + float(lambda_rel) * support_like_normalize(rel, valid)
    return np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def build_b_variants(b0: np.ndarray, b1: np.ndarray, a_maps: dict[str, np.ndarray], state: dict[str, Any], valid: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    rel = a_maps.get(FIXED_A_FOR_B, a_maps["A_P3_position_aware_relation_memory"])
    for base_name, base, prefix in (("baseB0", b0, "B_A0_anchor_baseB0"), ("baseB1", b1, "B_A1_anchor_baseB1")):
        for m0 in (0.3, 0.4, 0.5):
            for lam in (0.0, 0.1, 0.2):
                for q, qname in ((0.95, "q95"), (0.99, "q99")):
                    for a in (5.0, 10.0):
                        name = f"{prefix}_A_P6_m0_{m0:.1f}_lam_{lam:.1f}_{qname}_a{int(a)}"
                        out[name] = anchor_residual(base, rel, state["support_tail"], valid, m0, lam, q, a)
    return out


def guided_refine(
    heatmap: np.ndarray,
    rgb_feat: np.ndarray,
    geo_feat: np.ndarray,
    valid: np.ndarray,
    grid: int,
    radius: int,
    guidance: str,
    edge_aware: bool = False,
) -> np.ndarray:
    rgb_n = l2_normalize(rgb_feat)
    geo_n = l2_normalize(geo_feat)
    values = heatmap.reshape(-1).astype(np.float32)
    out = np.zeros_like(values, dtype=np.float32)
    valid_flat = valid.reshape(-1).astype(bool)
    for pos in range(grid * grid):
        neigh = patch_neighbors(pos, grid, radius)
        weights = np.ones((len(neigh),), dtype=np.float32)
        if guidance in {"rgb", "joint"}:
            weights *= np.maximum((rgb_n[neigh] @ rgb_n[pos]) + 1.0, 0.0) * 0.5
        if guidance in {"geo", "joint"}:
            weights *= np.maximum((geo_n[neigh] @ geo_n[pos]) + 1.0, 0.0) * 0.5
        weights *= valid_flat[neigh].astype(np.float32)
        if edge_aware:
            center = values[pos]
            diff = np.abs(values[neigh] - center)
            scale = max(float(np.nanmedian(diff) + 1e-6), 1e-6)
            weights *= np.exp(-diff / scale).astype(np.float32)
        if float(weights.sum()) <= 1e-8:
            out[pos] = values[pos]
        else:
            out[pos] = float(np.sum(weights * values[neigh]) / max(float(weights.sum()), 1e-8))
    return out.reshape(grid, grid).astype(np.float32)


def build_c_variants(
    b0: np.ndarray,
    b1: np.ndarray,
    a_maps: dict[str, np.ndarray],
    b_maps: dict[str, np.ndarray],
    query_rgb: np.ndarray,
    query_geo: np.ndarray,
    valid: np.ndarray,
    grid: int,
) -> dict[str, np.ndarray]:
    a_fixed = a_maps.get(FIXED_A_FOR_C, a_maps["A_P3_position_aware_relation_memory"])
    b_fixed = b_maps.get(FIXED_B_FOR_C, next(iter(b_maps.values()))) if b_maps else b1
    specs = [
        ("C_R0_B0_rgb_guided_r1", b0, "rgb", 1, False),
        ("C_R1_B0_joint_guided_r1", b0, "joint", 1, False),
        ("C_R2_B1_joint_guided_r1", b1, "joint", 1, False),
        ("C_R3_A_best_joint_guided_r1", a_fixed, "joint", 1, False),
        ("C_R4_B_best_joint_guided_r1", b_fixed, "joint", 1, False),
        ("C_R5_B1_rgb_guided_r2", b1, "rgb", 2, False),
        ("C_R6_B1_geo_guided_r2", b1, "geo", 2, False),
        ("C_R7_B1_joint_guided_r2", b1, "joint", 2, False),
        ("C_R8_B1_joint_edgeaware_r1", b1, "joint", 1, True),
    ]
    return {name: guided_refine(base, query_rgb, query_geo, valid, grid, radius, guide, edge) for name, base, guide, radius, edge in specs}


def build_combo_variants(a_maps: dict[str, np.ndarray], b_maps: dict[str, np.ndarray], c_maps: dict[str, np.ndarray], query_rgb: np.ndarray, query_geo: np.ndarray, valid: np.ndarray, grid: int) -> dict[str, np.ndarray]:
    a = a_maps.get(FIXED_A_FOR_C, next(iter(a_maps.values())))
    b = b_maps.get(FIXED_B_FOR_C, next(iter(b_maps.values()))) if b_maps else a
    c = c_maps.get(FIXED_C_FOR_COMBO, next(iter(c_maps.values()))) if c_maps else b
    ab = anchor_residual(b, a, np.asarray([0.5], dtype=np.float32), valid, 0.4, 0.1, 0.95, 5.0)
    ac = guided_refine(a, query_rgb, query_geo, valid, grid, 1, "joint")
    bc = guided_refine(b, query_rgb, query_geo, valid, grid, 1, "joint")
    abc = guided_refine(ab, query_rgb, query_geo, valid, grid, 1, "joint")
    return {
        "COM_A_best_only": a.astype(np.float32),
        "COM_B_best_only": b.astype(np.float32),
        "COM_C_best_only": c.astype(np.float32),
        "COM_A_B": ab.astype(np.float32),
        "COM_A_C": ac.astype(np.float32),
        "COM_B_C": bc.astype(np.float32),
        "COM_A_B_C": abc.astype(np.float32),
    }


def build_all_cross_variants(
    frozen_maps: dict[str, np.ndarray],
    query_rgb: np.ndarray,
    query_geo: np.ndarray,
    state: dict[str, Any],
    valid: np.ndarray,
    grid: int,
) -> dict[str, np.ndarray]:
    b0 = frozen_maps["H_cross"].astype(np.float32)
    b1 = positive_robust_z(b0, valid)
    a_maps = build_a_variants(query_rgb, query_geo, state, valid, grid)
    b_maps = build_b_variants(b0, b1, a_maps, state, valid)
    c_maps = build_c_variants(b0, b1, a_maps, b_maps, query_rgb, query_geo, valid, grid)
    combo_maps = build_combo_variants(a_maps, b_maps, c_maps, query_rgb, query_geo, valid, grid)
    return {
        "B0_baseline_H_cross": b0,
        "B1_X2_mad_z_cross": b1,
        **a_maps,
        **b_maps,
        **c_maps,
        **combo_maps,
    }


def perturb_features(rgb: np.ndarray, geo: np.ndarray, grid: int, perturbation_type: str) -> tuple[np.ndarray, np.ndarray]:
    prgb = rgb.astype(np.float32).copy()
    pgeo = geo.astype(np.float32).copy()
    block = []
    start = max(grid // 2 - 2, 0)
    end = min(start + 4, grid)
    for y in range(start, end):
        for x in range(start, end):
            block.append(y * grid + x)
    idx = np.asarray(block, dtype=np.int64)
    if perturbation_type == "rgb_only_texture_feature":
        scale = np.maximum(np.std(prgb, axis=0, keepdims=True), 1e-6)
        pattern = np.sin(np.arange(prgb.shape[1], dtype=np.float32))[None, :]
        prgb[idx] = prgb[idx] + 0.20 * scale * pattern
    elif perturbation_type == "geo_only_height_feature":
        scale = np.maximum(np.std(pgeo, axis=0, keepdims=True), 1e-6)
        pgeo[idx] = pgeo[idx] + 0.35 * scale
    elif perturbation_type == "cross_only_shift_1":
        pgeo = make_shifted_geo(pgeo, grid, 1)
    elif perturbation_type == "cross_only_shift_2":
        pgeo = make_shifted_geo(pgeo, grid, 2)
    elif perturbation_type == "cross_only_shift_4":
        pgeo = make_shifted_geo(pgeo, grid, 4)
    elif perturbation_type == "cross_only_block_shuffle":
        arr = pgeo.reshape(grid, grid, pgeo.shape[-1])
        arr[start:end, start:end] = arr[start:end, start:end][::-1, ::-1]
        pgeo = arr.reshape(grid * grid, pgeo.shape[-1])
    return prgb.astype(np.float32), pgeo.astype(np.float32)


def perturb_candidate_names() -> set[str]:
    return {
        *A_VARIANTS,
        FIXED_B_FOR_C,
        "C_R0_B0_rgb_guided_r1",
        "C_R1_B0_joint_guided_r1",
        "C_R2_B1_joint_guided_r1",
        "C_R3_A_best_joint_guided_r1",
        "C_R4_B_best_joint_guided_r1",
        "C_R5_B1_rgb_guided_r2",
        "C_R6_B1_geo_guided_r2",
        "C_R7_B1_joint_guided_r2",
        "C_R8_B1_joint_edgeaware_r1",
        "COM_A_best_only",
        "COM_B_best_only",
        "COM_C_best_only",
        "COM_A_B",
        "COM_A_C",
        "COM_B_C",
        "COM_A_B_C",
    }


def collect_feature_perturbations(
    row: dict[str, str],
    frozen_maps: dict[str, np.ndarray],
    payload: dict[str, np.ndarray],
    state: dict[str, Any],
    original_variants: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    valid = frozen_maps["valid_mask"].astype(bool)
    out: list[dict[str, Any]] = []
    names = set(original_variants)
    names.discard("B0_baseline_H_cross")
    names.discard("B1_X2_mad_z_cross")
    perturb_types = (
        "rgb_only_texture_feature",
        "geo_only_height_feature",
        "cross_only_shift_1",
        "cross_only_shift_2",
        "cross_only_shift_4",
        "cross_only_block_shuffle",
    )
    for ptype in perturb_types:
        prgb, pgeo = perturb_features(payload["rgb_feat"], payload["geo_feat"], args.grid, ptype)
        perturbed = build_all_cross_variants(frozen_maps, prgb, pgeo, state, valid, args.grid)
        for variant in sorted(names):
            if variant not in original_variants or variant not in perturbed:
                continue
            orig = original_variants[variant].astype(np.float32)
            new = perturbed[variant].astype(np.float32)
            orig_score = aggregate_image_score(orig, valid, "valid_top5")
            new_score = aggregate_image_score(new, valid, "valid_top5")
            delta = float(new_score - orig_score)
            scale = max(float(np.nanstd(orig[valid])), 1e-6) if valid.any() else 1.0
            is_cross_only = ptype.startswith("cross_only")
            out.append(
                {
                    "source": "workflow3_5_feature_level_probe",
                    "scope": "sample",
                    "variant": variant,
                    "category": row.get("category", ""),
                    "defect_type": row.get("defect_type", ""),
                    "sample_id": row.get("sample_id", ""),
                    "perturbation_type": ptype,
                    "perturbation_family": "cross_only" if is_cross_only else ("rgb_only" if ptype.startswith("rgb_only") else "geo_only"),
                    "delta_rgb_z": 0.0 if is_cross_only else float("nan"),
                    "delta_geo_z": 0.0 if is_cross_only else float("nan"),
                    "delta_cross_score": delta,
                    "z_cross_increase": delta / scale,
                    "dominance_branch": "cross" if is_cross_only and delta > 0.0 else "",
                    "cross_dominant": int(is_cross_only and delta > 0.0),
                    "cross_geo_response_ratio": (abs(delta) / 1e-6) if is_cross_only else float("nan"),
                }
            )
    return out


def summarize_feature_perturbations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("variant")), str(row.get("perturbation_family")), str(row.get("perturbation_type")))].append(row)
    out: list[dict[str, Any]] = []
    for (variant, family, ptype), parts in sorted(grouped.items()):
        out.append(
            {
                "source": "workflow3_5_feature_level_probe",
                "scope": "type",
                "variant": variant,
                "perturbation_family": family,
                "perturbation_type": ptype,
                "n": len(parts),
                "delta_cross_mean": finite_mean(safe_float(p.get("delta_cross_score")) for p in parts),
                "delta_cross_std": float(np.nanstd([safe_float(p.get("delta_cross_score")) for p in parts])) if parts else float("nan"),
                "z_cross_mean": finite_mean(safe_float(p.get("z_cross_increase")) for p in parts),
                "cross_dominance_rate": finite_mean(safe_float(p.get("cross_dominant")) for p in parts),
                "cross_geo_response_ratio_mean": finite_mean(safe_float(p.get("cross_geo_response_ratio")) for p in parts),
            }
        )
    by_variant_family: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_variant_family[(str(row.get("variant")), str(row.get("perturbation_family")))].append(row)
    for (variant, family), parts in sorted(by_variant_family.items()):
        out.append(
            {
                "source": "workflow3_5_feature_level_probe",
                "scope": "family",
                "variant": variant,
                "perturbation_family": family,
                "perturbation_type": f"ALL_{family.upper()}",
                "n": len(parts),
                "delta_cross_mean": finite_mean(safe_float(p.get("delta_cross_score")) for p in parts),
                "delta_cross_std": float(np.nanstd([safe_float(p.get("delta_cross_score")) for p in parts])) if parts else float("nan"),
                "z_cross_mean": finite_mean(safe_float(p.get("z_cross_increase")) for p in parts),
                "cross_dominance_rate": finite_mean(safe_float(p.get("cross_dominant")) for p in parts),
                "cross_geo_response_ratio_mean": finite_mean(safe_float(p.get("cross_geo_response_ratio")) for p in parts),
            }
        )
    return out


def metric_for_map(cross: np.ndarray, rgb: np.ndarray, geo: np.ndarray, gt: np.ndarray, valid: np.ndarray, label: int) -> dict[str, float]:
    return {
        "image_score_valid_top5": aggregate_image_score(cross, valid, "valid_top5"),
        "image_score_mean": aggregate_image_score(cross, valid, "mean"),
        "sample_pixel_auroc": safe_auroc(gt[valid].reshape(-1), cross[valid].reshape(-1)) if valid.any() else float("nan"),
        "top1_precision": gt_topk_precision(cross, gt, valid, 0.01) if label == 1 else float("nan"),
        "top5_precision": gt_topk_precision(cross, gt, valid, 0.05) if label == 1 else float("nan"),
        "top10_precision": gt_topk_precision(cross, gt, valid, 0.10) if label == 1 else float("nan"),
        "normal_false_response": aggregate_image_score(cross, valid, "valid_top5") if label == 0 else float("nan"),
        "normal_high_response_area": float(topk_mask(cross, valid, 0.05).sum() / max(int(valid.sum()), 1)) if label == 0 else float("nan"),
        "rgb_cross_pearson": safe_corr(rgb, cross, valid),
        "geo_cross_pearson": safe_corr(geo, cross, valid),
        "rgb_cross_spearman": safe_corr(rgb, cross, valid, spearman=True),
        "geo_cross_spearman": safe_corr(geo, cross, valid, spearman=True),
        "rgb_cross_top5_overlap": topk_jaccard(rgb, cross, valid, 0.05),
        "geo_cross_top5_overlap": topk_jaccard(geo, cross, valid, 0.05),
        "cross_r2_linear_rgb_geo": linear_r2(cross, [rgb, geo], valid),
        "cross_r2_nonlinear_rgb_geo": linear_r2(cross, [rgb, geo, rgb * geo, np.abs(rgb - geo)], valid),
        "leakage_ratio": leakage_ratio(cross, valid),
        "cross_unique_hit": int(
            label == 1
            and gt_topk_precision(cross, gt, valid, 0.05)
            > max(gt_topk_precision(rgb, gt, valid, 0.05), gt_topk_precision(geo, gt, valid, 0.05), 0.0)
        ),
    }


def variant_group(name: str) -> str:
    if name.startswith("B0") or name.startswith("B1"):
        return "baseline"
    if name.startswith("A_"):
        return "idea_A_projector"
    if name.startswith("B_A"):
        return "idea_B_anchor"
    if name.startswith("C_"):
        return "idea_C_refinement"
    if name.startswith("COM_"):
        return "combination"
    return "other"


def summarize(records: list[dict[str, Any]], map_store: dict[str, dict[str, list[np.ndarray]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for scope in ("overall", "category", "k_shot", "category_k_shot"):
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            if scope == "overall":
                key = ("OVERALL",)
            elif scope == "category":
                key = (record["category"],)
            elif scope == "k_shot":
                key = (record["k_shot"],)
            else:
                key = (record["category"], record["k_shot"])
            grouped[key].append(record)
        for key, parts in sorted(grouped.items(), key=lambda item: str(item[0])):
            by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for part in parts:
                by_variant[str(part["variant"])].append(part)
            for variant, vparts in sorted(by_variant.items()):
                scores = np.stack([p["map"] for p in vparts]).astype(np.float32)
                gt = np.stack([p["gt"] for p in vparts]).astype(np.uint8)
                valid = np.stack([p["valid"] for p in vparts]).astype(bool)
                mask = valid.reshape(-1)
                labels = [safe_int(p.get("image_label")) for p in vparts]
                image_scores = [safe_float(p.get("image_score_valid_top5")) for p in vparts]
                row = {
                    "scope": scope,
                    "variant": variant,
                    "variant_group": variant_group(variant),
                    "n_samples": len(vparts),
                    "image_auroc": safe_auroc(labels, image_scores),
                    "pixel_auroc": safe_auroc(gt.reshape(-1)[mask], scores.reshape(-1)[mask]),
                    "aupro": compute_aupro(gt, scores, valid),
                    "top1_precision": finite_mean(safe_float(p.get("top1_precision")) for p in vparts if safe_int(p.get("image_label")) == 1),
                    "top5_precision": finite_mean(safe_float(p.get("top5_precision")) for p in vparts if safe_int(p.get("image_label")) == 1),
                    "top10_precision": finite_mean(safe_float(p.get("top10_precision")) for p in vparts if safe_int(p.get("image_label")) == 1),
                    "normal_false_response": finite_mean(safe_float(p.get("normal_false_response")) for p in vparts if safe_int(p.get("image_label")) == 0),
                    "normal_high_response_area": finite_mean(
                        safe_float(p.get("normal_high_response_area")) for p in vparts if safe_int(p.get("image_label")) == 0
                    ),
                    "cross_unique_hit_ratio": finite_mean(safe_float(p.get("cross_unique_hit")) for p in vparts),
                    "cross_r2_linear_rgb_geo": finite_mean(safe_float(p.get("cross_r2_linear_rgb_geo")) for p in vparts),
                    "cross_r2_nonlinear_rgb_geo": finite_mean(safe_float(p.get("cross_r2_nonlinear_rgb_geo")) for p in vparts),
                    "rgb_cross_pearson": finite_mean(safe_float(p.get("rgb_cross_pearson")) for p in vparts),
                    "geo_cross_pearson": finite_mean(safe_float(p.get("geo_cross_pearson")) for p in vparts),
                    "rgb_cross_spearman": finite_mean(safe_float(p.get("rgb_cross_spearman")) for p in vparts),
                    "geo_cross_spearman": finite_mean(safe_float(p.get("geo_cross_spearman")) for p in vparts),
                    "rgb_cross_top5_overlap": finite_mean(safe_float(p.get("rgb_cross_top5_overlap")) for p in vparts),
                    "geo_cross_top5_overlap": finite_mean(safe_float(p.get("geo_cross_top5_overlap")) for p in vparts),
                    "leakage_ratio": finite_mean(safe_float(p.get("leakage_ratio")) for p in vparts),
                }
                row["max_abs_corr_rgb_geo"] = max(abs(safe_float(row["rgb_cross_pearson"])), abs(safe_float(row["geo_cross_pearson"])))
                row["max_top5_overlap_rgb_geo"] = max(safe_float(row["rgb_cross_top5_overlap"]), safe_float(row["geo_cross_top5_overlap"]))
                if scope in {"category", "category_k_shot"}:
                    row["category"] = key[0]
                if scope in {"k_shot", "category_k_shot"}:
                    row["k_shot"] = key[-1]
                out.append(row)
    return out


def target_flags(row: dict[str, Any], dominance: float = float("nan")) -> dict[str, Any]:
    pixel = safe_float(row.get("pixel_auroc"))
    aupro = safe_float(row.get("aupro"))
    top5 = safe_float(row.get("top5_precision"))
    unique = safe_float(row.get("cross_unique_hit_ratio"))
    r2l = safe_float(row.get("cross_r2_linear_rgb_geo"))
    r2n = safe_float(row.get("cross_r2_nonlinear_rgb_geo"))
    corr = safe_float(row.get("max_abs_corr_rgb_geo"))
    leak = safe_float(row.get("leakage_ratio"))
    return {
        "pixel_target": int(pixel >= 0.85),
        "aupro_target": int(aupro >= 0.62),
        "top5_target": int(top5 >= 0.18),
        "unique_target": int(unique >= 0.12),
        "linear_r2_target": int(r2l <= 0.35),
        "nonlinear_r2_target": int(r2n <= 0.35),
        "corr_target": int(corr <= 0.45),
        "leakage_target": int(leak <= 0.05),
        "dominance_target": int(np.isfinite(dominance) and dominance >= 0.90),
    }


def composite_score(row: dict[str, Any]) -> float:
    return (
        2.0 * safe_float(row.get("pixel_auroc"))
        + 2.0 * safe_float(row.get("aupro"))
        + safe_float(row.get("top5_precision"))
        + safe_float(row.get("cross_unique_hit_ratio"))
        - 0.7 * max(safe_float(row.get("cross_r2_linear_rgb_geo")), 0.0)
        - 0.7 * max(safe_float(row.get("cross_r2_nonlinear_rgb_geo")), 0.0)
        - 0.4 * max(safe_float(row.get("max_abs_corr_rgb_geo")), 0.0)
    )


def selection_priority(row: dict[str, Any], dominance: float) -> tuple[Any, ...]:
    pixel = safe_float(row.get("pixel_auroc"))
    aupro = safe_float(row.get("aupro"))
    top5 = safe_float(row.get("top5_precision"))
    unique = safe_float(row.get("cross_unique_hit_ratio"))
    r2l = safe_float(row.get("cross_r2_linear_rgb_geo"))
    r2n = safe_float(row.get("cross_r2_nonlinear_rgb_geo"))
    corr = safe_float(row.get("max_abs_corr_rgb_geo"))
    leak = safe_float(row.get("leakage_ratio"))
    return (
        int(pixel >= 0.85),
        int(aupro >= 0.62),
        int(r2l <= 0.35 and r2n <= 0.35),
        int(leak <= 0.05),
        int(np.isfinite(dominance) and dominance >= 0.90),
        int(unique >= 0.12),
        int(top5 >= 0.18),
        -max(r2l, r2n),
        -corr,
        pixel,
        aupro,
        top5,
        unique,
    )


def split_overall(summary_rows: list[dict[str, Any]], group: str) -> list[dict[str, Any]]:
    return [r for r in summary_rows if r.get("scope") == "overall" and r.get("variant_group") == group]


def write_run_config(args: argparse.Namespace) -> Path:
    path = args.output_dir / "workflow3_5_run_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "workflow": "Workflow 3.5 three Cross-only ideas comparison",
        "scope": "Cross branch only; frozen H_rgb and H_geo are not modified",
        "single_input_dir": str(args.single_input_dir),
        "multi_input_dir": str(args.multi_input_dir),
        "enhanced_input_dir": str(args.enhanced_input_dir),
        "workflow3_dir": str(args.workflow3_dir),
        "perturbation_dir": str(args.perturbation_dir),
        "k_shots": args.k_shots,
        "relation_dim": args.relation_dim,
        "seed": args.seed,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def save_sample_npz(sample_dir: Path, maps: dict[str, np.ndarray], variants: dict[str, np.ndarray]) -> Path:
    sample_dir.mkdir(parents=True, exist_ok=True)
    path = sample_dir / "workflow3_5_cross_maps.npz"
    np.savez_compressed(
        path,
        **{k: v.astype(np.float32) for k, v in variants.items()},
        H_rgb=maps["H_rgb"].astype(np.float32),
        H_geo=maps["H_geo"].astype(np.float32),
        H_cross=maps["H_cross"].astype(np.float32),
        gt_mask=maps["gt_mask"].astype(np.uint8),
        valid_mask=maps["valid_mask"].astype(bool),
        rgb_image=maps["rgb_image"].astype(np.uint8),
        xyz_vis=maps["xyz_vis"].astype(np.float32),
    )
    return path


def save_case_visuals(records: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if not args.save_heatmaps:
        return []
    saved: list[dict[str, Any]] = []
    overall_variants = sorted({str(r["variant"]) for r in records})
    for variant in overall_variants:
        parts = [r for r in records if r["variant"] == variant]
        anomaly = [r for r in parts if safe_int(r.get("image_label")) == 1]
        normal = [r for r in parts if safe_int(r.get("image_label")) == 0]
        candidates = []
        candidates.extend(sorted(anomaly, key=lambda r: safe_float(r.get("top5_precision")), reverse=True)[: args.max_visuals_per_variant])
        candidates.extend(sorted(anomaly, key=lambda r: safe_float(r.get("sample_pixel_auroc")))[: args.max_visuals_per_variant])
        candidates.extend(sorted(normal, key=lambda r: safe_float(r.get("normal_false_response")), reverse=True)[: args.max_visuals_per_variant])
        seen: set[tuple[str, str, str, str]] = set()
        for rec in candidates:
            key = (rec["category"], rec["defect_type"], rec["sample_id"], variant)
            if key in seen:
                continue
            seen.add(key)
            with np.load(Path(str(rec["workflow3_5_npz_path"]))) as data:
                rgb = data["rgb_image"].astype(np.uint8)
                xyz = data["xyz_vis"].astype(np.float32)
                gt = data["gt_mask"].astype(np.uint8)
                valid = data["valid_mask"].astype(bool)
                base = data["B0_baseline_H_cross"].astype(np.float32)
                target = data[variant].astype(np.float32)
                top = topk_mask(target, valid, 0.05).astype(np.uint8)
            out = (
                args.output_dir
                / "case_visualizations"
                / variant
                / f"{rec['category']}_{rec['defect_type']}_{rec['sample_id']}_label{rec['image_label']}.png"
            )
            draw_panel([("RGB", rgb), ("Depth", xyz), ("GT", gt), ("Valid", valid.astype(np.uint8)), ("B0", base), ("Variant", target), ("Top5", top)], out)
            saved.append({"variant": variant, "category": rec["category"], "defect_type": rec["defect_type"], "sample_id": rec["sample_id"], "path": str(out)})
    return saved


def collect_records(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[np.ndarray]]], list[dict[str, Any]], list[dict[str, Any]]]:
    single_rows = selected_rows(read_csv(args.single_input_dir / "residual_samples.csv"), set(args.k_shots), args.max_samples)
    enhanced_by_key = enhanced_rows_by_key(args.enhanced_input_dir)
    grouped = group_rows(single_rows)
    cache_dir = args.multi_input_dir / "feature_cache"
    records: list[dict[str, Any]] = []
    map_store: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: {"scores": [], "gt": [], "valid": []})
    pair_rows: list[dict[str, Any]] = []
    perturb_raw_rows: list[dict[str, Any]] = []
    perturb_sample_count = 0

    for group_idx, ((_category, _k, _repeat), group) in enumerate(sorted(grouped.items(), key=lambda item: str(item[0]))):
        state, pair_status = fit_support_projector(group, cache_dir, args.grid, args.relation_dim)
        pair_rows.append({"group_index": group_idx, **pair_status, "k_shot": _k, "repeat_idx": _repeat})
        if state is None:
            print(f"[warn] skip group {group_idx + 1}: {pair_status.get('projector_status')}", flush=True)
            continue
        for row in group:
            e_row = enhanced_by_key.get(row_key(row))
            if not e_row:
                continue
            frozen_maps, sources = load_enhanced_maps(e_row, args.enhanced_input_dir)
            if frozen_maps is None:
                continue
            payload = load_feature_payload(cache_dir, row.get("category", ""), "test", row.get("defect_type", ""), row.get("sample_id", ""))
            if payload is None or "rgb_feat" not in payload or "geo_feat" not in payload:
                continue
            valid = frozen_maps["valid_mask"].astype(bool)
            gt = frozen_maps["gt_mask"].astype(np.uint8)
            label = safe_int(row.get("image_label"))
            variants = build_all_cross_variants(frozen_maps, payload["rgb_feat"], payload["geo_feat"], state, valid, args.grid)
            if label == 0 and perturb_sample_count < args.max_perturbation_samples:
                perturb_raw_rows.extend(collect_feature_perturbations(row, frozen_maps, payload, state, variants, args))
                perturb_sample_count += 1
            sample_dir = (
                args.output_dir
                / "samples"
                / row.get("category", "")
                / f"k{row.get('k_shot')}"
                / f"repeat_{row.get('repeat_idx')}"
                / f"{row.get('defect_type')}_{row.get('sample_id')}"
            )
            sample_npz = save_sample_npz(sample_dir, frozen_maps, variants)
            for variant, cross in variants.items():
                metrics = metric_for_map(cross, frozen_maps["H_rgb"], frozen_maps["H_geo"], gt, valid, label)
                rec = {
                    "category": row.get("category", ""),
                    "k_shot": safe_int(row.get("k_shot")),
                    "repeat_idx": safe_int(row.get("repeat_idx")),
                    "seed": safe_int(row.get("seed")),
                    "defect_type": row.get("defect_type", ""),
                    "sample_id": row.get("sample_id", ""),
                    "image_label": label,
                    "variant": variant,
                    "variant_group": variant_group(variant),
                    "workflow3_5_npz_path": str(sample_npz),
                    **sources,
                    **pair_status,
                    **metrics,
                    "map": cross.astype(np.float32),
                    "gt": gt,
                    "valid": valid,
                }
                records.append(rec)
                map_store[variant]["scores"].append(cross.astype(np.float32))
                map_store[variant]["gt"].append(gt)
                map_store[variant]["valid"].append(valid)
        print(f"[progress] workflow3.5 group {group_idx + 1}/{len(grouped)}", flush=True)
    write_csv(args.output_dir / "workflow3_5_pair_construction.csv", pair_rows)
    write_csv(args.output_dir / "workflow3_5_perturbation_samples.csv", perturb_raw_rows)
    return records, map_store, pair_rows, perturb_raw_rows


def baseline_mismatch_rows(overall: list[dict[str, Any]], tolerance: float = 0.01) -> list[dict[str, Any]]:
    by_variant = {str(row.get("variant")): row for row in overall}
    out = []
    for variant, expected in BASELINE_EXPECTED.items():
        actual = by_variant.get(variant, {})
        for metric, exp in expected.items():
            got = safe_float(actual.get(metric))
            out.append(
                {
                    "variant": variant,
                    "metric": metric,
                    "expected": exp,
                    "actual": got,
                    "abs_diff": abs(got - exp) if np.isfinite(got) else float("nan"),
                    "within_tolerance": int(np.isfinite(got) and abs(got - exp) <= tolerance),
                }
            )
    return out


def attach_perturbation(rows: list[dict[str, Any]], summary_rows: list[dict[str, Any]], perturb_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing_cross = [
        r for r in perturb_rows if str(r.get("scope")) == "overall" and str(r.get("source")) == "existing_feature_cross_only_probe"
    ]
    dominance = safe_float(existing_cross[0].get("cross_dominance_rate")) if existing_cross else float("nan")
    out = []
    for row in rows:
        item = dict(row)
        item["perturbation_source"] = "existing pure-cross probe copied from frozen baseline"
        item["cross_dominance_rate"] = dominance
        item["dominance_valid_for_new_variant"] = int(row.get("variant") in BASELINE_VARIANTS)
        out.append(item)
    return out


def dominance_by_variant(perturb_rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in perturb_rows:
        if str(row.get("scope")) != "family":
            continue
        if str(row.get("perturbation_family")) != "cross_only":
            continue
        variant = str(row.get("variant", ""))
        if variant:
            out[variant] = safe_float(row.get("cross_dominance_rate"))
    existing = [
        r for r in perturb_rows if str(r.get("scope")) == "overall" and str(r.get("source")) == "existing_feature_cross_only_probe"
    ]
    if existing:
        value = safe_float(existing[0].get("cross_dominance_rate"))
        out.setdefault("B0_baseline_H_cross", value)
        out.setdefault("B1_X2_mad_z_cross", value)
    return out


def per_class_best(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        if row.get("scope") == "category":
            by_cat[str(row.get("category"))].append(row)
    out = []
    for cat, rows in sorted(by_cat.items()):
        base = next((r for r in rows if r.get("variant") == "B0_baseline_H_cross"), {})
        best = max(rows, key=composite_score)
        out.append(
            {
                "category": cat,
                "best_variant": best.get("variant", ""),
                "best_group": best.get("variant_group", ""),
                "pixel_auroc": safe_float(best.get("pixel_auroc")),
                "aupro": safe_float(best.get("aupro")),
                "top5_precision": safe_float(best.get("top5_precision")),
                "baseline_pixel_auroc": safe_float(base.get("pixel_auroc")),
                "baseline_aupro": safe_float(base.get("aupro")),
                "baseline_top5_precision": safe_float(base.get("top5_precision")),
                "improvement_over_baseline_pixel": safe_float(best.get("pixel_auroc")) - safe_float(base.get("pixel_auroc")),
                "improvement_over_baseline_aupro": safe_float(best.get("aupro")) - safe_float(base.get("aupro")),
                "failure_reason_if_weak": failure_reason(best),
            }
        )
    return out


def failure_reason(row: dict[str, Any]) -> str:
    reasons = []
    if safe_float(row.get("pixel_auroc")) < 0.85:
        reasons.append("pixel")
    if safe_float(row.get("aupro")) < 0.62:
        reasons.append("aupro")
    if safe_float(row.get("top5_precision")) < 0.18:
        reasons.append("top5")
    if safe_float(row.get("cross_r2_linear_rgb_geo")) > 0.35:
        reasons.append("linear_r2")
    if safe_float(row.get("cross_r2_nonlinear_rgb_geo")) > 0.35:
        reasons.append("nonlinear_r2")
    if safe_float(row.get("max_abs_corr_rgb_geo")) > 0.45:
        reasons.append("corr")
    return "ok" if not reasons else ",".join(reasons)


def final_selection(summary_rows: list[dict[str, Any]], perturb_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    overall = [r for r in summary_rows if r.get("scope") == "overall"]
    dominance_map = dominance_by_variant(perturb_rows)
    out = []
    sorted_rows = sorted(overall, key=lambda r: selection_priority(r, dominance_map.get(str(r.get("variant")), float("nan"))), reverse=True)
    for row in sorted_rows:
        dominance = dominance_map.get(str(row.get("variant")), float("nan"))
        flags = target_flags(row, dominance)
        all_targets = int(
            flags["pixel_target"]
            and flags["aupro_target"]
            and flags["unique_target"]
            and flags["linear_r2_target"]
            and flags["nonlinear_r2_target"]
            and flags["leakage_target"]
            and flags["dominance_target"]
        )
        out.append(
            {
                "variant": row.get("variant"),
                "variant_group": row.get("variant_group"),
                "composite_score": composite_score(row),
                "pixel_auroc": safe_float(row.get("pixel_auroc")),
                "aupro": safe_float(row.get("aupro")),
                "top5_precision": safe_float(row.get("top5_precision")),
                "cross_unique_hit_ratio": safe_float(row.get("cross_unique_hit_ratio")),
                "cross_r2_linear_rgb_geo": safe_float(row.get("cross_r2_linear_rgb_geo")),
                "cross_r2_nonlinear_rgb_geo": safe_float(row.get("cross_r2_nonlinear_rgb_geo")),
                "max_abs_corr_rgb_geo": safe_float(row.get("max_abs_corr_rgb_geo")),
                "leakage_ratio": safe_float(row.get("leakage_ratio")),
                "cross_dominance_rate": dominance,
                **flags,
                "all_targets_met": all_targets,
                "unmet_items": failure_reason(row),
            }
        )
    return out


def table_lines(rows: list[dict[str, Any]], columns: list[str], max_rows: int | None = None) -> list[str]:
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows[:max_rows]:
        vals = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, (float, np.floating)):
                vals.append("nan" if not np.isfinite(value) else f"{float(value):.4f}")
            else:
                vals.append(str(value))
        lines.append("|" + "|".join(vals) + "|")
    return lines


def make_report(
    args: argparse.Namespace,
    summary_rows: list[dict[str, Any]],
    mismatch_rows: list[dict[str, Any]],
    per_class_rows: list[dict[str, Any]],
    final_rows: list[dict[str, Any]],
    perturb_rows: list[dict[str, Any]],
    visual_rows: list[dict[str, Any]],
) -> str:
    overall = [r for r in summary_rows if r.get("scope") == "overall"]
    baselines = [r for r in overall if r.get("variant_group") == "baseline"]
    idea_a = [r for r in overall if r.get("variant_group") == "idea_A_projector"]
    idea_b = [r for r in overall if r.get("variant_group") == "idea_B_anchor"]
    idea_c = [r for r in overall if r.get("variant_group") == "idea_C_refinement"]
    combos = [r for r in overall if r.get("variant_group") == "combination"]
    best = final_rows[0] if final_rows else {}
    mismatch_ok = all(safe_int(r.get("within_tolerance")) == 1 for r in mismatch_rows)
    lines = [
        "# Workflow 3.5 Three Cross Ideas Comparison Report",
        "",
        "## Scope",
        "",
        "- Only Cross branch candidates were changed.",
        "- Frozen H_rgb and H_geo maps were loaded from enhanced outputs and were not modified.",
        "- No image-level fusion, reliability gating, router, or innovation point 2 logic was used.",
        "- Idea A uses a compact support-only CCA/ridge projector-classifier approximation; no heavy neural InfoNCE/BCE training sweep was run in this script.",
        "",
        "## Table 1: Baseline Reproduction",
        "",
        *table_lines(
            baselines,
            ["variant", "pixel_auroc", "aupro", "top5_precision", "cross_unique_hit_ratio", "cross_r2_linear_rgb_geo", "cross_r2_nonlinear_rgb_geo", "leakage_ratio"],
        ),
        "",
        f"- Baseline reproduction tolerance check: {'passed' if mismatch_ok else 'failed'}.",
        *table_lines(mismatch_rows, ["variant", "metric", "expected", "actual", "abs_diff", "within_tolerance"], max_rows=20),
        "",
        "## Table 2: Idea A Support-only Projector Results",
        "",
        *table_lines(
            idea_a,
            ["variant", "pixel_auroc", "aupro", "top5_precision", "cross_unique_hit_ratio", "cross_r2_linear_rgb_geo", "cross_r2_nonlinear_rgb_geo", "max_abs_corr_rgb_geo", "leakage_ratio"],
        ),
        "",
        "## Table 3: Idea B Anchored Residual Results",
        "",
        *table_lines(
            sorted(idea_b, key=composite_score, reverse=True),
            ["variant", "pixel_auroc", "aupro", "top5_precision", "cross_r2_linear_rgb_geo", "cross_r2_nonlinear_rgb_geo", "normal_false_response", "max_abs_corr_rgb_geo"],
            max_rows=20,
        ),
        "",
        "## Table 4: Idea C Guided Region Refinement Results",
        "",
        *table_lines(
            idea_c,
            ["variant", "pixel_auroc", "aupro", "top5_precision", "normal_high_response_area", "cross_r2_linear_rgb_geo", "cross_r2_nonlinear_rgb_geo", "max_abs_corr_rgb_geo"],
        ),
        "",
        "## Table 5: Combination Results",
        "",
        *table_lines(
            combos,
            ["variant", "pixel_auroc", "aupro", "top5_precision", "cross_unique_hit_ratio", "cross_r2_linear_rgb_geo", "cross_r2_nonlinear_rgb_geo", "leakage_ratio"],
        ),
        "",
        "## Table 6: Per-class Best Variant",
        "",
        *table_lines(per_class_rows, ["category", "best_variant", "pixel_auroc", "aupro", "top5_precision", "improvement_over_baseline_aupro", "failure_reason_if_weak"]),
        "",
        "## Table 7: Final Selection",
        "",
        *table_lines(
            final_rows,
            [
                "variant",
                "variant_group",
                "pixel_auroc",
                "aupro",
                "top5_precision",
                "cross_unique_hit_ratio",
                "cross_r2_linear_rgb_geo",
                "cross_r2_nonlinear_rgb_geo",
                "leakage_ratio",
                "all_targets_met",
                "unmet_items",
            ],
            max_rows=10,
        ),
        "",
        "## Perturbation Matrix",
        "",
        "- Frozen B0/B1 include the existing controlled/pure-cross probe rows.",
        "- New A/B/C candidates include a compact feature-level probe on normal samples: Cross is recomputed with perturbed RGB/Geo features while H_rgb and H_geo remain frozen.",
        *table_lines(perturb_rows, list(perturb_rows[0].keys()) if perturb_rows else ["source"], max_rows=20),
        "",
        "## Judgment",
        "",
        f"- Best overall candidate by the fixed composite score: `{best.get('variant', '')}`.",
        f"- All targets met: {bool(safe_int(best.get('all_targets_met')))}.",
        f"- Main unmet items: `{best.get('unmet_items', '')}`.",
        "- If Idea A improves R2 but hurts pixel/AUPRO, it is useful as relation evidence but not as the final H_cross alone.",
        "- If Idea B keeps localization while lowering R2, it is the safest Cross-only refinement direction.",
        "- If Idea C improves AUPRO but increases R2/correlation, it should be treated as region refinement, not correspondence learning.",
        "",
        "## Saved Artifacts",
        "",
        "- `workflow3_5_idea_A_projector.csv`",
        "- `workflow3_5_idea_B_anchor.csv`",
        "- `workflow3_5_idea_C_refinement.csv`",
        "- `workflow3_5_combinations.csv`",
        "- `workflow3_5_per_class.csv`",
        "- `workflow3_5_r2_analysis.csv`",
        "- `workflow3_5_perturbation_matrix.csv`",
        "- `workflow3_5_final_selection.csv`",
        f"- Case visualization PNG count: {len(visual_rows)}",
    ]
    return "\n".join(lines) + "\n"


def strip_arrays(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.items() if k not in {"map", "gt", "valid"}} for row in rows]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_run_config(args)
    records, map_store, _pair_rows, perturb_raw_rows = collect_records(args)
    summary_rows = summarize(records, map_store)
    overall = [r for r in summary_rows if r.get("scope") == "overall"]
    mismatch_rows = baseline_mismatch_rows(overall)
    mismatch_ok = all(safe_int(r.get("within_tolerance")) == 1 for r in mismatch_rows)
    write_csv(args.output_dir / "workflow3_5_baseline_mismatch_diagnostic.csv", mismatch_rows)
    if args.max_samples is None and not mismatch_ok:
        report_path = args.output_dir / "workflow3_5_three_cross_ideas_comparison_report.md"
        lines = [
            "# Workflow 3.5 Baseline Mismatch Diagnostic",
            "",
            "Full-data baseline reproduction did not match the frozen Workflow 3 reference, so A/B/C comparison was stopped.",
            "",
            *table_lines(mismatch_rows, ["variant", "metric", "expected", "actual", "abs_diff", "within_tolerance"]),
        ]
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[stop] baseline mismatch; wrote {report_path}")
        print(f"[stop] wrote {args.output_dir / 'workflow3_5_baseline_mismatch_diagnostic.csv'}")
        raise SystemExit(2)
    existing_perturb_rows = load_perturbation_matrix(args.perturbation_dir)
    candidate_perturb_rows = summarize_feature_perturbations(perturb_raw_rows)
    perturb_rows = [*existing_perturb_rows, *candidate_perturb_rows]
    per_class_rows = per_class_best(summary_rows)
    final_rows = final_selection(summary_rows, perturb_rows)
    visual_rows = save_case_visuals(records, args)

    write_csv(args.output_dir / "workflow3_5_sample_metrics.csv", strip_arrays(records))
    write_csv(args.output_dir / "workflow3_5_summary.csv", summary_rows)
    write_csv(args.output_dir / "workflow3_5_idea_A_projector.csv", split_overall(summary_rows, "idea_A_projector"))
    write_csv(args.output_dir / "workflow3_5_idea_B_anchor.csv", split_overall(summary_rows, "idea_B_anchor"))
    write_csv(args.output_dir / "workflow3_5_idea_C_refinement.csv", split_overall(summary_rows, "idea_C_refinement"))
    write_csv(args.output_dir / "workflow3_5_combinations.csv", split_overall(summary_rows, "combination"))
    write_csv(args.output_dir / "workflow3_5_per_class.csv", per_class_rows)
    write_csv(
        args.output_dir / "workflow3_5_r2_analysis.csv",
        [
            {
                "variant": r.get("variant"),
                "variant_group": r.get("variant_group"),
                "cross_r2_linear_rgb_geo": r.get("cross_r2_linear_rgb_geo"),
                "cross_r2_nonlinear_rgb_geo": r.get("cross_r2_nonlinear_rgb_geo"),
                "max_abs_corr_rgb_geo": r.get("max_abs_corr_rgb_geo"),
                "max_top5_overlap_rgb_geo": r.get("max_top5_overlap_rgb_geo"),
                "leakage_ratio": r.get("leakage_ratio"),
            }
            for r in overall
        ],
    )
    write_csv(args.output_dir / "workflow3_5_perturbation_matrix.csv", perturb_rows)
    write_csv(args.output_dir / "workflow3_5_final_selection.csv", final_rows)
    write_csv(args.output_dir / "workflow3_5_case_visualizations.csv", visual_rows)
    report = make_report(args, summary_rows, mismatch_rows, per_class_rows, final_rows, perturb_rows, visual_rows)
    report_path = args.output_dir / "workflow3_5_three_cross_ideas_comparison_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"[done] wrote {report_path}")
    print(f"[done] wrote {config_path}")


if __name__ == "__main__":
    main()
