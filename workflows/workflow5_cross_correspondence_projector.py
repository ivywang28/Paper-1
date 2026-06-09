from __future__ import annotations

"""
Workflow 5: Cross Learned Correspondence Projector for innovation point 1.

Purpose:
Learn RGB-3D correspondence tokens from normal support pairs, build normal
correspondence memory, and output H_cross residual maps. The Cross projector
does not consume H_rgb/H_geo heatmaps and does not use heatmap-level
orthogonalization, image-level fusion, gating, router, or final decisions.

Example:
python workflows/workflow5_cross_correspondence_projector.py \
  --single_input_dir outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe \
  --workflow4_dir outputs/workflow4_geo_surface_projector_probe \
  --output_dir outputs/workflow5_cross_correspondence_projector_probe \
  --k_shots 1 --save_heatmaps
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "experiments"
for path in (ROOT, EXPERIMENTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from modules.correspondence_projector import CorrespondenceProjector, CorrespondenceProjectorConfig
from modules.cross_pair_sampler import CrossPairBatch, sample_cross_pairs
from modules.cross_relation_memory import CrossRelationMemory
from modules.local_surface_projector import LocalSurfaceProjector, LocalSurfaceProjectorConfig
from stronger_decoupled_residuals import linear_r2, safe_corr, topk_jaccard
from run_residual_disentanglement import compute_aupro
from run_targeted_geo_reconstruction import (
    aggregate_image_score,
    gt_topk_precision,
    pixel_auroc,
    read_csv,
    resolve_output_path,
    safe_auroc,
    safe_float,
    safe_int,
)
from workflows.workflow4_geo_surface_projector import (
    draw_panel,
    feature_cache_glob,
    finite_mean,
    load_feature_payload,
    load_maps,
    repo_path,
    resolve_feature_cache,
    row_group,
    row_sample_key,
    table_lines,
    topk_mask,
    write_csv,
)


BASELINE_VARIANTS = ("X0_baseline_H_cross",)
LEARNED_VARIANTS = (
    "X1_learned_correspondence_memory",
    "X2_learned_memory_plus_likelihood",
    "X3_no_mismatched_negatives",
    "X4_random_negatives_only",
    "X5_no_bidirectional_prediction",
    "X6_no_marginal_suppression",
    "X7_no_position_encoding",
    "X8_old_geo_feature_correspondence",
)
ALL_VARIANTS = (*BASELINE_VARIANTS, *LEARNED_VARIANTS)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run support-only Cross learned correspondence projector workflow.")
    parser.add_argument("--single_input_dir", type=Path, default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"))
    parser.add_argument("--workflow4_dir", type=Path, default=Path("outputs/workflow4_geo_surface_projector_probe"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow5_cross_correspondence_projector_probe"))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--geo_token_dim", type=int, default=24)
    parser.add_argument("--relation_dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_pairs_per_type", type=int, default=20000)
    parser.add_argument("--max_perturbation_samples", type=int, default=20)
    parser.add_argument("--max_visuals_per_variant", type=int, default=2)
    parser.add_argument("--save_heatmaps", action="store_true")
    return parser.parse_args(argv)


def group_rows(rows: list[dict[str, str]], k_filter: set[int], max_samples: int | None) -> dict[tuple[str, int, int], list[dict[str, str]]]:
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        k = safe_int(row.get("k_shot"))
        if k_filter and k not in k_filter:
            continue
        grouped[row_group(row)].append(row)
    if max_samples is not None:
        for key in list(grouped):
            grouped[key] = limit_group_samples(grouped[key], max_samples)
    return grouped


def limit_group_samples(rows: list[dict[str, str]], max_samples: int) -> list[dict[str, str]]:
    if max_samples <= 0 or len(rows) <= max_samples:
        return rows
    selected = list(rows[:max_samples])
    normals = [row for row in rows if safe_int(row.get("image_label")) == 0]
    anomalies = [row for row in rows if safe_int(row.get("image_label")) == 1]
    if normals and not any(safe_int(row.get("image_label")) == 0 for row in selected):
        selected[-1] = normals[0]
    if anomalies and not any(safe_int(row.get("image_label")) == 1 for row in selected):
        selected[0] = anomalies[0]
    return selected


def load_workflow4_geo_index(workflow4_dir: Path) -> dict[tuple[str, int, int, str, str], str]:
    csv_path = workflow4_dir / "workflow4_geo_sample_metrics.csv"
    rows = read_csv(csv_path) if csv_path.exists() else []
    out = {}
    for row in rows:
        if row.get("variant") == "G0_surface_projector_position":
            out[row_sample_key(row)] = row.get("workflow4_npz_path", "")
    return out


def load_fixed_geo_map(row: dict[str, str], workflow4_index: dict[tuple[str, int, int, str, str], str], fallback: np.ndarray) -> np.ndarray:
    path_txt = workflow4_index.get(row_sample_key(row), "")
    path = Path(path_txt)
    if path_txt and not path.is_absolute():
        path = ROOT / path
    if path.exists():
        with np.load(path) as data:
            if "G0_surface_projector_position" in data.files:
                return data["G0_surface_projector_position"].astype(np.float32)
    return fallback.astype(np.float32)


def filter_pairs(batch: CrossPairBatch, mode: str) -> CrossPairBatch:
    typ = batch.negative_type
    if mode == "positives_only":
        mask = typ == "positive"
    elif mode == "random_negatives_only":
        mask = (typ == "positive") | (typ == "shift_mismatch")
    elif mode == "no_hard_negatives":
        mask = typ != "cross_sample_hard_mismatch"
    else:
        mask = np.ones(batch.label.shape, dtype=bool)
    counts = {name: int(np.sum(typ[mask] == name)) for name in sorted(set(typ[mask].tolist()))}
    return CrossPairBatch(batch.rgb[mask], batch.geo[mask], batch.pos[mask], batch.label[mask], typ[mask], counts)


def build_cross_variants(
    support_rgb: np.ndarray,
    support_geo: np.ndarray,
    support_z_geo: np.ndarray,
    support_valid: np.ndarray,
    grid: int,
    args: argparse.Namespace,
) -> dict[str, tuple[CorrespondenceProjector, CrossRelationMemory, bool]]:
    variants = {}
    base_pairs = sample_cross_pairs(
        support_rgb,
        support_z_geo,
        support_valid,
        grid,
        seed=args.seed,
        max_pairs_per_type=args.max_pairs_per_type,
    )
    specs = {
        "X1_learned_correspondence_memory": (support_z_geo, base_pairs, CorrespondenceProjectorConfig(args.relation_dim, args.seed), False),
        "X2_learned_memory_plus_likelihood": (support_z_geo, base_pairs, CorrespondenceProjectorConfig(args.relation_dim, args.seed), True),
        "X3_no_mismatched_negatives": (support_z_geo, filter_pairs(base_pairs, "positives_only"), CorrespondenceProjectorConfig(args.relation_dim, args.seed), False),
        "X4_random_negatives_only": (support_z_geo, filter_pairs(base_pairs, "random_negatives_only"), CorrespondenceProjectorConfig(args.relation_dim, args.seed), False),
        "X5_no_bidirectional_prediction": (
            support_z_geo,
            base_pairs,
            CorrespondenceProjectorConfig(args.relation_dim, args.seed, use_bidirectional_prediction=False),
            False,
        ),
        "X6_no_marginal_suppression": (
            support_z_geo,
            base_pairs,
            CorrespondenceProjectorConfig(args.relation_dim, args.seed, use_marginal_suppression=False),
            False,
        ),
        "X7_no_position_encoding": (
            support_z_geo,
            base_pairs,
            CorrespondenceProjectorConfig(args.relation_dim, args.seed, use_position_encoding=False),
            False,
        ),
    }
    old_pairs = sample_cross_pairs(
        support_rgb,
        support_geo,
        support_valid,
        grid,
        seed=args.seed + 17,
        max_pairs_per_type=args.max_pairs_per_type,
    )
    specs["X8_old_geo_feature_correspondence"] = (support_geo, old_pairs, CorrespondenceProjectorConfig(args.relation_dim, args.seed), False)

    for name, (geo_source, pairs, cfg, use_likelihood) in specs.items():
        projector = CorrespondenceProjector.fit(pairs, support_rgb, geo_source, grid, cfg)
        support_cross = np.stack([projector.transform(support_rgb[i], geo_source[i]) for i in range(support_rgb.shape[0])])
        memory = CrossRelationMemory.fit(support_cross, support_valid, grid, mode="position", k_neighbors=1, neighbor_radius=1)
        variants[name] = (projector, memory, use_likelihood)
    return variants


def cross_score(projector: CorrespondenceProjector, memory: CrossRelationMemory, rgb_feat: np.ndarray, geo_feat: np.ndarray, valid: np.ndarray, use_likelihood: bool, grid: int) -> tuple[np.ndarray, np.ndarray]:
    z_cross = projector.transform(rgb_feat, geo_feat)
    score = memory.score(z_cross, valid.reshape(-1)).reshape(grid, grid)
    if use_likelihood:
        prob = projector.mismatch_probability(rgb_feat, geo_feat).reshape(grid, grid)
        score = 0.7 * score + 0.3 * positive_unit(prob, valid)
    return score.astype(np.float32), z_cross


def positive_unit(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    mask = valid.astype(bool) & np.isfinite(values)
    out = np.zeros(values.shape, dtype=np.float32)
    vals = values[mask]
    if vals.size:
        med = float(np.median(vals))
        mad = max(float(np.median(np.abs(vals - med))) * 1.4826, float(vals.std()), 1e-6)
        out[mask] = np.maximum((vals - med) / mad, 0.0)
    return out


def metric_for_cross(cross: np.ndarray, h_rgb: np.ndarray, h_geo: np.ndarray, maps: dict[str, np.ndarray], label: int) -> dict[str, float]:
    valid = maps["valid_mask"].astype(bool)
    gt = maps["gt_mask"].astype(np.uint8)
    rgb_top = gt_topk_precision(h_rgb, gt, valid, 0.05) if label == 1 else float("nan")
    geo_top = gt_topk_precision(h_geo, gt, valid, 0.05) if label == 1 else float("nan")
    cross_top = gt_topk_precision(cross, gt, valid, 0.05) if label == 1 else float("nan")
    return {
        "image_score_valid_top5": aggregate_image_score(cross, valid, "valid_top5"),
        "sample_pixel_auroc": pixel_auroc(cross, gt, valid),
        "top5_precision": cross_top,
        "normal_false_response": aggregate_image_score(cross, valid, "valid_top5") if label == 0 else float("nan"),
        "rgb_cross_pearson": safe_corr(h_rgb, cross, valid),
        "geo_cross_pearson": safe_corr(h_geo, cross, valid),
        "rgb_cross_spearman": safe_corr(h_rgb, cross, valid, spearman=True),
        "geo_cross_spearman": safe_corr(h_geo, cross, valid, spearman=True),
        "rgb_cross_top5_overlap": topk_jaccard(h_rgb, cross, valid, 0.05),
        "geo_cross_top5_overlap": topk_jaccard(h_geo, cross, valid, 0.05),
        "cross_r2_linear_rgb_geo": linear_r2(cross, [h_rgb, h_geo], valid),
        "cross_r2_nonlinear_rgb_geo": linear_r2(cross, [h_rgb, h_geo, h_rgb * h_geo, np.abs(h_rgb - h_geo)], valid),
        "max_abs_corr_rgb_geo": max(abs(safe_float(safe_corr(h_rgb, cross, valid))), abs(safe_float(safe_corr(h_geo, cross, valid)))),
        "max_top5_overlap_rgb_geo": max(safe_float(topk_jaccard(h_rgb, cross, valid, 0.05)), safe_float(topk_jaccard(h_geo, cross, valid, 0.05))),
        "leakage_ratio": leakage_ratio(cross, valid),
        "cross_unique_hit": int(label == 1 and cross_top > max(rgb_top, geo_top, 0.0)),
    }


def leakage_ratio(values: np.ndarray, valid: np.ndarray) -> float:
    denom = int(topk_mask(values, np.ones(values.shape, dtype=bool), 0.05).sum())
    if denom == 0:
        return float("nan")
    return float(topk_mask(values, ~valid.astype(bool), 0.05).sum() / denom)


def save_npz(sample_dir: Path, maps: dict[str, np.ndarray], variants: dict[str, np.ndarray], h_geo_fixed: np.ndarray, z_cross_main: np.ndarray | None) -> Path:
    sample_dir.mkdir(parents=True, exist_ok=True)
    path = sample_dir / "workflow5_cross_correspondence_maps.npz"
    payload = {
        **variants,
        "H_rgb": maps["H_rgb"].astype(np.float32),
        "H_geo": h_geo_fixed.astype(np.float32),
        "H_cross": maps["H_cross"].astype(np.float32),
        "gt_mask": maps["gt_mask"].astype(np.uint8),
        "valid_mask": maps["valid_mask"].astype(bool),
        "rgb_image": maps["rgb_image"].astype(np.uint8),
        "xyz_vis": maps["xyz_vis"].astype(np.float32),
    }
    if z_cross_main is not None:
        payload["z_cross_X1_learned_correspondence_memory"] = z_cross_main.astype(np.float32)
    np.savez_compressed(path, **payload)
    return path


def collect_records(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    input_dir = repo_path(args.single_input_dir)
    workflow4_dir = repo_path(args.workflow4_dir)
    output_dir = repo_path(args.output_dir)
    cache_dir = resolve_feature_cache(args)
    rows = read_csv(input_dir / "residual_samples.csv")
    grouped = group_rows(rows, set(args.k_shots), args.max_samples)
    workflow4_index = load_workflow4_geo_index(workflow4_dir)
    records: list[dict[str, Any]] = []
    perturb_rows: list[dict[str, Any]] = []

    for (category, k_shot, repeat_idx), parts in sorted(grouped.items(), key=lambda item: str(item[0])):
        support_ids = [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid]
        support_payloads = [load_feature_payload(cache_dir, category, "train", "good", sid) for sid in support_ids]
        support_payloads = [p for p in support_payloads if p is not None and "rgb_feat" in p and "geo_feat" in p]
        if not support_payloads:
            continue
        support_rgb = np.stack([p["rgb_feat"] for p in support_payloads]).astype(np.float32)
        support_geo = np.stack([p["geo_feat"] for p in support_payloads]).astype(np.float32)
        support_valid = LocalSurfaceProjector.valid_from_geo_features(support_geo)
        geo_projector = LocalSurfaceProjector.fit(
            support_geo,
            support_valid,
            args.grid,
            LocalSurfaceProjectorConfig(token_dim=args.geo_token_dim, seed=args.seed),
        )
        support_z_geo = geo_projector.transform(support_geo)
        cross_models = build_cross_variants(support_rgb, support_geo, support_z_geo, support_valid, args.grid, args)
        normal_perturbs = 0

        for row in parts:
            maps = load_maps(row, input_dir)
            payload = load_feature_payload(cache_dir, category, "test", row.get("defect_type", ""), row.get("sample_id", ""))
            if maps is None or payload is None or "rgb_feat" not in payload or "geo_feat" not in payload:
                continue
            label = safe_int(row.get("image_label"))
            h_geo_fixed = load_fixed_geo_map(row, workflow4_index, maps["H_geo"])
            query_z_geo = geo_projector.transform(payload["geo_feat"])
            query_valid = maps["valid_mask"].reshape(-1).astype(bool)
            variants: dict[str, np.ndarray] = {"X0_baseline_H_cross": maps["H_cross"].astype(np.float32)}
            z_cross_main = None
            for variant, (projector, memory, use_likelihood) in cross_models.items():
                geo_for_variant = payload["geo_feat"] if variant == "X8_old_geo_feature_correspondence" else query_z_geo
                score, z_cross = cross_score(projector, memory, payload["rgb_feat"], geo_for_variant, maps["valid_mask"], use_likelihood, args.grid)
                variants[variant] = score
                if variant == "X1_learned_correspondence_memory":
                    z_cross_main = z_cross
            sample_dir = output_dir / "samples" / category / f"k{k_shot}" / f"repeat_{repeat_idx}" / f"{row.get('defect_type')}_{row.get('sample_id')}"
            npz_path = save_npz(sample_dir, maps, variants, h_geo_fixed, z_cross_main)
            for variant, score in variants.items():
                rec = {
                    "category": category,
                    "k_shot": k_shot,
                    "repeat_idx": repeat_idx,
                    "seed": row.get("seed", ""),
                    "defect_type": row.get("defect_type", ""),
                    "sample_id": row.get("sample_id", ""),
                    "image_label": label,
                    "variant": variant,
                    "variant_group": "baseline" if variant in BASELINE_VARIANTS else "learned_correspondence",
                    "workflow5_npz_path": str(npz_path),
                    "support_samples": ";".join(support_ids),
                }
                rec.update(metric_for_cross(score, maps["H_rgb"], h_geo_fixed, maps, label))
                if variant in cross_models:
                    rec.update({f"train_{k}": v for k, v in cross_models[variant][0].diagnostics.items()})
                records.append(rec)
            if label == 0 and normal_perturbs < args.max_perturbation_samples:
                normal_perturbs += 1
                perturb_rows.extend(feature_perturbation_rows(row, maps, payload, query_z_geo, query_valid, variants, cross_models, args))
    return records, perturb_rows


def feature_perturbation_rows(
    row: dict[str, str],
    maps: dict[str, np.ndarray],
    payload: dict[str, np.ndarray],
    query_z_geo: np.ndarray,
    query_valid: np.ndarray,
    base_variants: dict[str, np.ndarray],
    cross_models: dict[str, tuple[CorrespondenceProjector, CrossRelationMemory, bool]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    out = []
    perturbations = {
        "shift_1_patch": shift_tokens(query_z_geo, args.grid, 1),
        "shift_2_patches": shift_tokens(query_z_geo, args.grid, 2),
        "block_shuffle": block_shuffle_tokens(query_z_geo, args.grid),
    }
    for variant, (projector, memory, use_likelihood) in cross_models.items():
        if variant == "X8_old_geo_feature_correspondence":
            continue
        base_score = aggregate_image_score(base_variants[variant], maps["valid_mask"], "valid_top5")
        for ptype, pert_geo in perturbations.items():
            pert_score, _ = cross_score(projector, memory, payload["rgb_feat"], pert_geo, maps["valid_mask"], use_likelihood, args.grid)
            pert_img = aggregate_image_score(pert_score, maps["valid_mask"], "valid_top5")
            delta = safe_float(pert_img) - safe_float(base_score)
            out.append(
                {
                    "source": "workflow5_feature_level_probe",
                    "category": row.get("category", ""),
                    "k_shot": safe_int(row.get("k_shot")),
                    "repeat_idx": safe_int(row.get("repeat_idx")),
                    "defect_type": row.get("defect_type", ""),
                    "sample_id": row.get("sample_id", ""),
                    "variant": variant,
                    "perturbation_family": "cross_only",
                    "perturbation_type": ptype,
                    "delta_s_rgb": 0.0,
                    "delta_s_geo": 0.0,
                    "delta_s_cross": delta,
                    "cross_dominant": int(delta > 0.0),
                    "cross_geo_response_ratio": abs(delta) / 1e-6,
                }
            )
    return out


def shift_tokens(tokens: np.ndarray, grid: int, shift: int) -> np.ndarray:
    return np.roll(tokens.reshape(grid, grid, -1), shift=shift, axis=1).reshape(grid * grid, -1).astype(np.float32)


def block_shuffle_tokens(tokens: np.ndarray, grid: int) -> np.ndarray:
    arr = tokens.reshape(grid, grid, -1).copy()
    half = grid // 2
    out = arr.copy()
    out[:half, :half] = arr[half:, half:]
    out[half:, half:] = arr[:half, :half]
    return out.reshape(grid * grid, -1).astype(np.float32)


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for scope in ("overall", "category", "k_shot", "category_k_shot"):
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for rec in records:
            if scope == "overall":
                key = ("OVERALL",)
            elif scope == "category":
                key = (rec["category"],)
            elif scope == "k_shot":
                key = (rec["k_shot"],)
            else:
                key = (rec["category"], rec["k_shot"])
            grouped[key].append(rec)
        for key, parts in grouped.items():
            by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for part in parts:
                by_variant[str(part["variant"])].append(part)
            for variant, vparts in sorted(by_variant.items()):
                scores = np.stack([load_variant_map(p, variant) for p in vparts])
                gt = np.stack([load_npz_array(Path(str(p["workflow5_npz_path"])), "gt_mask") for p in vparts])
                valid = np.stack([load_npz_array(Path(str(p["workflow5_npz_path"])), "valid_mask").astype(bool) for p in vparts])
                mask = valid.reshape(-1).astype(bool)
                row = {
                    "scope": scope,
                    "variant": variant,
                    "variant_group": "baseline" if variant in BASELINE_VARIANTS else "learned_correspondence",
                    "n_samples": len(vparts),
                    "image_auroc": safe_auroc([safe_int(p.get("image_label")) for p in vparts], [safe_float(p.get("image_score_valid_top5")) for p in vparts]),
                    "pixel_auroc": safe_auroc(gt.reshape(-1)[mask], scores.reshape(-1)[mask]),
                    "aupro": compute_aupro(gt, scores, valid),
                    "top5_precision": finite_mean(safe_float(p.get("top5_precision")) for p in vparts if safe_int(p.get("image_label")) == 1),
                    "normal_false_response": finite_mean(safe_float(p.get("normal_false_response")) for p in vparts if safe_int(p.get("image_label")) == 0),
                    "cross_unique_hit_ratio": finite_mean(safe_float(p.get("cross_unique_hit")) for p in vparts if safe_int(p.get("image_label")) == 1),
                    "cross_r2_linear_rgb_geo": finite_mean(safe_float(p.get("cross_r2_linear_rgb_geo")) for p in vparts),
                    "cross_r2_nonlinear_rgb_geo": finite_mean(safe_float(p.get("cross_r2_nonlinear_rgb_geo")) for p in vparts),
                    "rgb_cross_spearman": finite_mean(safe_float(p.get("rgb_cross_spearman")) for p in vparts),
                    "geo_cross_spearman": finite_mean(safe_float(p.get("geo_cross_spearman")) for p in vparts),
                    "rgb_cross_top5_overlap": finite_mean(safe_float(p.get("rgb_cross_top5_overlap")) for p in vparts),
                    "geo_cross_top5_overlap": finite_mean(safe_float(p.get("geo_cross_top5_overlap")) for p in vparts),
                    "leakage_ratio": finite_mean(safe_float(p.get("leakage_ratio")) for p in vparts),
                }
                row["max_abs_corr_rgb_geo"] = max(
                    abs(finite_mean(safe_float(p.get("rgb_cross_pearson")) for p in vparts)),
                    abs(finite_mean(safe_float(p.get("geo_cross_pearson")) for p in vparts)),
                )
                row["max_top5_overlap_rgb_geo"] = max(safe_float(row["rgb_cross_top5_overlap"]), safe_float(row["geo_cross_top5_overlap"]))
                if scope in {"category", "category_k_shot"}:
                    row["category"] = key[0]
                if scope in {"k_shot", "category_k_shot"}:
                    row["k_shot"] = key[-1]
                rows.append(row)
    return rows


def load_npz_array(path: Path, key: str) -> np.ndarray:
    with np.load(path) as data:
        return data[key]


def load_variant_map(record: dict[str, Any], variant: str) -> np.ndarray:
    with np.load(Path(str(record["workflow5_npz_path"]))) as data:
        return data[variant].astype(np.float32)


def summarize_perturbations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("variant")), str(row.get("perturbation_family")))].append(row)
    out = []
    for (variant, family), parts in sorted(grouped.items()):
        out.append(
            {
                "scope": "family",
                "variant": variant,
                "perturbation_family": family,
                "n": len(parts),
                "delta_s_cross_mean": finite_mean(safe_float(p.get("delta_s_cross")) for p in parts),
                "cross_dominance_rate": finite_mean(safe_float(p.get("cross_dominant")) for p in parts),
                "cross_geo_response_ratio_mean": finite_mean(safe_float(p.get("cross_geo_response_ratio")) for p in parts),
            }
        )
    return out


def save_heatmaps(args: argparse.Namespace, records: list[dict[str, Any]], summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not args.save_heatmaps:
        return []
    output_dir = repo_path(args.output_dir)
    overall = [r for r in summary_rows if r.get("scope") == "overall"]
    best = sorted(overall, key=lambda r: safe_float(r.get("pixel_auroc")), reverse=True)[:3]
    variants = [r["variant"] for r in best] + ["X0_baseline_H_cross", "X1_learned_correspondence_memory"]
    saved = []
    for variant in dict.fromkeys(variants):
        vparts = [r for r in records if r["variant"] == variant]
        anomaly = [r for r in vparts if safe_int(r.get("image_label")) == 1]
        normal = [r for r in vparts if safe_int(r.get("image_label")) == 0]
        choices = sorted(anomaly, key=lambda r: safe_float(r.get("top5_precision")), reverse=True)[: args.max_visuals_per_variant]
        choices += sorted(normal, key=lambda r: safe_float(r.get("normal_false_response")), reverse=True)[: args.max_visuals_per_variant]
        for rec in choices:
            with np.load(Path(str(rec["workflow5_npz_path"]))) as data:
                panels = [
                    ("RGB", data["rgb_image"].astype(np.uint8)),
                    ("Depth", data["xyz_vis"].astype(np.float32)),
                    ("GT", data["gt_mask"].astype(np.float32)),
                    ("H_rgb", data["H_rgb"].astype(np.float32)),
                    ("H_geo", data["H_geo"].astype(np.float32)),
                    (variant, data[variant].astype(np.float32)),
                    ("Top5", topk_mask(data[variant].astype(np.float32), data["valid_mask"].astype(bool), 0.05).astype(np.float32)),
                ]
            out = output_dir / "case_visualizations" / variant / f"{rec['category']}_{rec['defect_type']}_{rec['sample_id']}_label{rec['image_label']}.png"
            draw_panel(panels, out)
            saved.append({"variant": variant, "category": rec["category"], "path": str(out)})
    return saved


def final_selection(summary_rows: list[dict[str, Any]], perturb_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    dominance = {r["variant"]: safe_float(r.get("cross_dominance_rate")) for r in perturb_summary if r.get("scope") == "family"}
    overall = [r for r in summary_rows if r.get("scope") == "overall"]
    out = []
    for row in sorted(overall, key=lambda r: (safe_float(r.get("pixel_auroc")), safe_float(r.get("aupro"))), reverse=True):
        dom = dominance.get(row["variant"], float("nan"))
        flags = {
            "pixel_target": safe_float(row.get("pixel_auroc")) >= 0.85,
            "aupro_target": safe_float(row.get("aupro")) >= 0.62,
            "top5_target": safe_float(row.get("top5_precision")) >= 0.18,
            "unique_target": safe_float(row.get("cross_unique_hit_ratio")) >= 0.12,
            "linear_r2_target": safe_float(row.get("cross_r2_linear_rgb_geo")) <= 0.35,
            "nonlinear_r2_target": safe_float(row.get("cross_r2_nonlinear_rgb_geo")) <= 0.35,
            "corr_target": safe_float(row.get("max_abs_corr_rgb_geo")) <= 0.45,
            "leakage_target": safe_float(row.get("leakage_ratio")) <= 0.05,
            "dominance_target": dom >= 0.90 if np.isfinite(dom) else False,
        }
        out.append(
            {
                "variant": row["variant"],
                "pixel_auroc": safe_float(row.get("pixel_auroc")),
                "aupro": safe_float(row.get("aupro")),
                "top5_precision": safe_float(row.get("top5_precision")),
                "cross_unique_hit_ratio": safe_float(row.get("cross_unique_hit_ratio")),
                "cross_r2_linear_rgb_geo": safe_float(row.get("cross_r2_linear_rgb_geo")),
                "cross_r2_nonlinear_rgb_geo": safe_float(row.get("cross_r2_nonlinear_rgb_geo")),
                "max_abs_corr_rgb_geo": safe_float(row.get("max_abs_corr_rgb_geo")),
                "leakage_ratio": safe_float(row.get("leakage_ratio")),
                "cross_dominance_rate": dom,
                **{k: int(v) for k, v in flags.items()},
                "all_targets_met": int(all(flags.values())),
                "unmet_items": ",".join(k.replace("_target", "") for k, v in flags.items() if not v),
            }
        )
    return out


def write_report(args: argparse.Namespace, summary_rows: list[dict[str, Any]], perturb_summary: list[dict[str, Any]], final_rows: list[dict[str, Any]], visual_rows: list[dict[str, Any]]) -> None:
    output_dir = repo_path(args.output_dir)
    overall = [r for r in summary_rows if r.get("scope") == "overall"]
    category = [r for r in summary_rows if r.get("scope") == "category"]
    best = final_rows[0] if final_rows else {}
    lines = [
        "# Workflow 5 Cross Correspondence Projector Report",
        "",
        "## Scope",
        "",
        "This workflow learns feature-level RGB-3D correspondence residuals from normal support only. It does not input H_rgb/H_geo into the Cross projector.",
        "",
        "## Overall Metrics",
        "",
        *table_lines(
            overall,
            [
                "variant",
                "pixel_auroc",
                "aupro",
                "top5_precision",
                "cross_unique_hit_ratio",
                "cross_r2_linear_rgb_geo",
                "cross_r2_nonlinear_rgb_geo",
                "max_abs_corr_rgb_geo",
                "leakage_ratio",
            ],
        ),
        "",
        "## Category Metrics",
        "",
        *table_lines(category, ["category", "variant", "pixel_auroc", "aupro", "top5_precision", "cross_unique_hit_ratio"], limit=120),
        "",
        "## Perturbation Response",
        "",
        *table_lines(perturb_summary, ["variant", "perturbation_family", "delta_s_cross_mean", "cross_dominance_rate", "cross_geo_response_ratio_mean"]),
        "",
        "## Final Selection",
        "",
        *table_lines(final_rows, ["variant", "pixel_auroc", "aupro", "top5_precision", "cross_unique_hit_ratio", "cross_r2_linear_rgb_geo", "cross_r2_nonlinear_rgb_geo", "cross_dominance_rate", "all_targets_met", "unmet_items"], limit=12),
        "",
        "## Judgment",
        "",
        f"- Best Cross variant: `{best.get('variant', '')}` with pixel={safe_float(best.get('pixel_auroc')):.4f}, AUPRO={safe_float(best.get('aupro')):.4f}.",
        f"- All Cross targets met: {'yes' if safe_int(best.get('all_targets_met')) else 'no'}.",
        f"- Case visualizations saved: {len(visual_rows)} PNG files.",
        "",
        "## Saved Artifacts",
        "",
        "- workflow5_cross_sample_metrics.csv",
        "- workflow5_cross_summary.csv",
        "- workflow5_cross_perturbation_matrix.csv",
        "- workflow5_cross_final_selection.csv",
        "- workflow5_cross_case_visualizations.csv",
    ]
    (output_dir / "workflow5_cross_correspondence_projector_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records, perturb_rows = collect_records(args)
    summary_rows = summarize(records)
    perturb_summary = summarize_perturbations(perturb_rows)
    final_rows = final_selection(summary_rows, perturb_summary)
    visual_rows = save_heatmaps(args, records, summary_rows)
    write_csv(output_dir / "workflow5_cross_sample_metrics.csv", records)
    write_csv(output_dir / "workflow5_cross_summary.csv", summary_rows)
    write_csv(output_dir / "workflow5_cross_perturbation_matrix.csv", perturb_rows + perturb_summary)
    write_csv(output_dir / "workflow5_cross_final_selection.csv", final_rows)
    write_csv(output_dir / "workflow5_cross_case_visualizations.csv", visual_rows)
    (output_dir / "workflow5_run_config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    write_report(args, summary_rows, perturb_summary, final_rows, visual_rows)
    print(f"[done] wrote {output_dir / 'workflow5_cross_summary.csv'}")
    print(f"[done] wrote {output_dir / 'workflow5_cross_correspondence_projector_report.md'}")


if __name__ == "__main__":
    main()
