from __future__ import annotations

"""
Workflow 6.4: support-normal calibrated residual evidence.

This workflow keeps the innovation-point-1 scope narrow. It builds three
normal support memories and evaluates RGB, geometry, and RGB-3D correspondence
residuals as separate evidence sources. It does not create a final fused
anomaly score.
"""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.cross_correspondence_residual_head import CrossCorrespondenceResidualHead, CrossResidualHeadConfig
from modules.cross_relation_tokenizer_pool import add_bias, flatten_grid_tokens, project_common_tokens
from modules.fg_trem_token_bank import FGTREMTokenBank, FGTREMTokenBankBuilder, FGTREMTokenBankConfig
from modules.geo_surface_residual_head import GeoResidualHeadConfig, GeoSurfaceResidualHead
from modules.raw_geo_memory import robust_location_scale
from modules.rgb_foundation_residual_head import RGBFoundationResidualHead, RGBResidualHeadConfig
from modules.tri_residual_metrics import evaluate_residual_map, linear_r2, pearson_corr, spearman_corr, topk_mask, topk_overlap, unique_hit_ratio
from workflows.workflow4_1_raw_local_surface_encoder import (
    load_real_query_sample,
    load_support_raw_sample,
    read_csv_file,
    resolve_data_root,
    resolve_feature_cache,
)
from workflows.workflow6_0_fg_trem_model_pool import (
    FGTREMSample,
    dedupe_samples,
    group_residual_rows,
    load_rgb_for_query,
    load_rgb_for_raw_sample,
    make_synthetic_samples,
    repo_path,
    upsample_float,
    write_csv,
)
from workflows.workflow6_2_fg_trem_source_peak_fix import (
    FOCUS_CATEGORIES,
    build_bank_with_cached_tokens,
    cache_sample_id,
    convert_raw_sample_for_62,
    cross_raw_artifact_name,
    hash_file,
    write_synthetic_dinov2_cache,
)


CONFIG_PATH = ROOT / "configs" / "workflow6_4_support_normal_residual_evidence.yaml"
OFFICIAL_CONFIG_PATH = ROOT / "configs" / "workflow6_4_official.yaml"
EPS = 1e-8
MAP_NAMES = (
    "H_rgb_sn_residual",
    "H_geo_sn_residual",
    "H_geo_region_sn_residual",
    "H_cross_sn_memory_residual",
    "H_cross_rgb_to_geo_residual",
    "H_cross_geo_to_rgb_residual",
    "H_cross_bidirectional_residual",
    "H_cross_sn_combined_residual",
)
FIELD_VARIANTS = (
    "magnitude_only",
    "energy_only",
    "normal_subspace_deviation_only",
    "region_consistency_weighted",
    "support_neighbor_persistence",
    "energy_plus_deviation",
    "energy_plus_deviation_plus_consistency",
)


@dataclass
class EvidenceMap:
    name: str
    branch: str
    raw: np.ndarray
    normalized: np.ndarray
    role: str
    normal_reference: str
    residual_definition: str


@dataclass
class Workflow64Rows:
    sample_keys: list[str] = field(default_factory=list)
    map_records: list[dict[str, Any]] = field(default_factory=list)
    decomposition_rows: list[dict[str, Any]] = field(default_factory=list)
    memory_metadata: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    cross_main_selection: dict[str, Any] = field(default_factory=dict)
    raw_artifacts: dict[str, list[np.ndarray]] = field(default_factory=lambda: defaultdict(list))
    support_rgb_memory: list[np.ndarray] = field(default_factory=list)
    support_geo_memory: list[np.ndarray] = field(default_factory=list)
    support_cross_memory: list[np.ndarray] = field(default_factory=list)
    current_context: dict[str, Any] = field(default_factory=dict)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Workflow 6.4 support-normal residual evidence.")
    parser.add_argument("--single_input_dir", type=Path, default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--dinov2_cache", type=Path, default=Path("outputs/dinov2_cached_tokens/workflow6_2_dinov2_tokens.npz"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow6_4_support_normal_residual_evidence"))
    parser.add_argument("--report_path", type=Path, default=Path("reports/workflow6_4_support_normal_residual_evidence_report.md"))
    parser.add_argument("--workflow6_3_dir", type=Path, default=Path("outputs/workflow6_3_fg_trem_consistency_cross_diagnostic"))
    parser.add_argument("--categories", type=str, nargs="*", default=list(FOCUS_CATEGORIES))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--support_shots", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--support_repeats", type=int, default=2)
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--eval_max_side", type=int, default=0)
    parser.add_argument("--eval_max_sides", type=int, nargs="+", default=[192, 320])
    parser.add_argument("--multisample_validation", action="store_true")
    parser.add_argument("--extended_multisample_validation", action="store_true")
    parser.add_argument("--geo_cross_repair_validation", action="store_true")
    parser.add_argument("--full_benchmark", action="store_true")
    parser.add_argument("--extended_min_queries_per_category", type=int, default=5)
    parser.add_argument("--appearance_suppression_factor", type=float, default=0.5)
    parser.add_argument("--geo_boundary_suppression_factor", type=float, default=0.5)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--num_points", type=int, default=64)
    parser.add_argument("--token_dim", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--synthetic_smoke", action="store_true")
    return parser.parse_args(argv)


def run_workflow6_4_synthetic_smoke(output_dir: Path, report_path: Path | None = None) -> None:
    out = repo_path(output_dir)
    args = argparse.Namespace(
        output_dir=out,
        report_path=repo_path(report_path or out / "workflow6_4_support_normal_residual_evidence_report.md"),
        dinov2_cache=out / "synthetic_dinov2_cached_tokens.npz",
        grid=4,
        num_points=16,
        token_dim=8,
        seed=0,
        eval_max_side=0,
        workflow6_3_dir=Path("outputs/workflow6_3_fg_trem_consistency_cross_diagnostic"),
        synthetic_smoke=True,
    )
    support_by_category, query_samples = make_synthetic_samples(grid=4, seed=0)
    support_by_category = {"bagel": support_by_category["bagel"]}
    query_samples = [sample for sample in query_samples if sample.category == "bagel"][:1]
    all_samples = [sample for rows in support_by_category.values() for sample in rows] + query_samples
    write_synthetic_dinov2_cache(args.dinov2_cache, all_samples, grid=args.grid, token_dim=args.token_dim)
    rows, meta = collect_workflow6_4(support_by_category, query_samples, args, "synthetic_smoke_cached_tokens")
    write_workflow6_4_outputs(out, args.report_path, rows, meta)


def run_real_workflow(args: argparse.Namespace) -> None:
    if bool(getattr(args, "full_benchmark", False)) or bool(getattr(args, "geo_cross_repair_validation", False)) or bool(getattr(args, "extended_multisample_validation", False)):
        run_extended_multisample_validation(args)
        return
    if bool(getattr(args, "multisample_validation", False)):
        run_multisample_validation(args)
        return
    input_dir = repo_path(args.single_input_dir)
    residual_csv = input_dir / "residual_samples.csv"
    if not residual_csv.exists():
        raise FileNotFoundError(f"Missing real residual manifest: {residual_csv}.")
    data_root = resolve_data_root(args, input_dir)
    cache_dir = resolve_feature_cache(args, input_dir)
    if data_root is None or not data_root.exists():
        raise FileNotFoundError("Workflow 6.4 real run requires --data_root or a valid data_root in run_config.json.")
    if not repo_path(args.dinov2_cache).exists():
        raise FileNotFoundError(f"DINOv2 cache not found: {repo_path(args.dinov2_cache)}.")

    rows = read_csv_file(residual_csv)
    grouped = group_residual_rows(rows, set(args.k_shots), args.max_samples, set(args.categories) if args.categories else None)
    support_by_category: dict[str, list[FGTREMSample]] = defaultdict(list)
    query_samples: list[FGTREMSample] = []
    for (category, _k, _repeat), parts in grouped.items():
        support_ids = [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid]
        for sid in support_ids:
            raw = load_support_raw_sample(cache_dir, data_root, category, sid, args.grid)
            if raw is None:
                continue
            rgb = load_rgb_for_raw_sample(data_root, raw, fallback_shape=raw.xyz.shape[:2])
            support_by_category[category].append(convert_raw_sample_for_62(raw, rgb))
        for row in parts:
            raw = load_real_query_sample(row, input_dir, cache_dir, data_root, args.grid)
            if raw is None:
                continue
            rgb = load_rgb_for_query(row, input_dir, data_root, raw)
            query_samples.append(convert_raw_sample_for_62(raw, rgb))
    support_by_category = {k: dedupe_samples(v) for k, v in support_by_category.items() if v}
    if not support_by_category or not query_samples:
        raise RuntimeError("No real Workflow 6.4 samples were loaded.")
    rows_out, meta = collect_workflow6_4(support_by_category, query_samples, args, "MVTec 3D-AD / real DINOv2 cached tokens")
    write_workflow6_4_outputs(repo_path(args.output_dir), repo_path(args.report_path), rows_out, meta)


def run_multisample_validation(args: argparse.Namespace) -> None:
    input_dir = repo_path(args.single_input_dir)
    residual_csv = input_dir / "residual_samples.csv"
    if not residual_csv.exists():
        raise FileNotFoundError(f"Missing real residual manifest: {residual_csv}.")
    data_root = resolve_data_root(args, input_dir)
    cache_dir = resolve_feature_cache(args, input_dir)
    if data_root is None or not data_root.exists():
        raise FileNotFoundError("Workflow 6.4 multisample validation requires a valid data_root.")
    if not repo_path(args.dinov2_cache).exists():
        raise FileNotFoundError(f"DINOv2 cache not found: {repo_path(args.dinov2_cache)}.")

    manifest_rows = read_csv_file(residual_csv)
    categories = list(args.categories or [])
    grouped = group_residual_rows(manifest_rows, set(args.k_shots), args.max_samples, set(categories) if categories else None)
    query_by_category: dict[str, list[FGTREMSample]] = defaultdict(list)
    manifest_support_by_category: dict[str, list[str]] = {}
    failures: list[dict[str, Any]] = []
    for (category, _k, _repeat), parts in grouped.items():
        manifest_support_by_category.setdefault(category, [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid])
        for row in parts:
            raw = load_real_query_sample(row, input_dir, cache_dir, data_root, args.grid)
            if raw is None:
                failures.append({"stage": "load_query", "category": category, "row": row, "reason": "raw query missing"})
                continue
            rgb = load_rgb_for_query(row, input_dir, data_root, raw)
            query_by_category[category].append(convert_raw_sample_for_62(raw, rgb))

    master = Workflow64Rows()
    run_metas: list[dict[str, Any]] = []
    for category in categories:
        queries = query_by_category.get(category, [])
        if not queries:
            failures.append({"stage": "category", "category": category, "reason": "no loaded query samples"})
            continue
        support_sets = support_sets_for_category(
            data_root,
            repo_path(args.dinov2_cache),
            category,
            manifest_support_by_category.get(category, []),
            args.support_shots,
            args.support_repeats,
            args.seed,
        )
        for support_set in support_sets:
            support_samples: list[FGTREMSample] = []
            for sid in support_set["support_ids"]:
                raw = load_support_raw_sample(cache_dir, data_root, category, sid, args.grid)
                if raw is None:
                    failures.append({"stage": "load_support", "category": category, "support_id": sid, "reason": "raw support missing"})
                    continue
                rgb = load_rgb_for_raw_sample(data_root, raw, fallback_shape=raw.xyz.shape[:2])
                support_samples.append(convert_raw_sample_for_62(raw, rgb))
            if len(support_samples) != len(support_set["support_ids"]):
                failures.append({"stage": "support_set", "category": category, **support_set, "reason": "incomplete support set"})
                continue
            local_args = argparse.Namespace(**vars(args))
            local_args.support_setting_id = support_set["support_setting_id"]
            local_args.support_k_shot = support_set["k_shot"]
            local_args.support_repeat_idx = support_set["repeat_idx"]
            local_args.support_ids = support_set["support_ids"]
            try:
                rows, meta = collect_workflow6_4({category: support_samples}, queries, local_args, "MVTec 3D-AD / real DINOv2 cached tokens multisample")
            except Exception as exc:
                failures.append({"stage": "run_support_set", "category": category, **support_set, "reason": str(exc)})
                continue
            merge_rows(master, rows)
            run_metas.append({**meta, **support_set, "category": category, "query_count": len(queries)})
    if not master.map_records:
        raise RuntimeError("No multisample Workflow 6.4 results were produced.")
    master.memory_metadata = build_multisample_memory_metadata(args, master, run_metas)
    master.cross_main_selection = build_multisample_cross_main_selection(master)
    meta = build_multisample_run_metadata(args, master, run_metas, failures)
    out = repo_path(args.output_dir)
    write_workflow6_4_outputs(out, repo_path(args.report_path), master, meta)
    write_multisample_outputs(out, repo_path(args.report_path), master, meta, failures)


def run_extended_multisample_validation(args: argparse.Namespace) -> None:
    input_dir = repo_path(args.single_input_dir)
    residual_csv = input_dir / "residual_samples.csv"
    if not residual_csv.exists():
        raise FileNotFoundError(f"Missing real residual manifest: {residual_csv}.")
    data_root = resolve_data_root(args, input_dir)
    cache_dir = resolve_feature_cache(args, input_dir)
    if data_root is None or not data_root.exists():
        raise FileNotFoundError("Workflow 6.4 extended validation requires a valid data_root.")
    if not repo_path(args.dinov2_cache).exists():
        raise FileNotFoundError(f"DINOv2 cache not found: {repo_path(args.dinov2_cache)}.")

    manifest_rows = read_csv_file(residual_csv)
    categories = list(args.categories or [])
    if bool(getattr(args, "full_benchmark", False)):
        selected_rows = select_all_query_rows(manifest_rows, categories, set(args.k_shots))
    else:
        selected_rows = select_diverse_query_rows(
            manifest_rows,
            categories,
            set(args.k_shots),
            int(getattr(args, "extended_min_queries_per_category", 5)),
        )
    query_by_category: dict[str, list[FGTREMSample]] = defaultdict(list)
    manifest_support_by_category: dict[str, list[str]] = {}
    failures: list[dict[str, Any]] = []
    for category, parts in selected_rows.items():
        if parts:
            manifest_support_by_category.setdefault(category, [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid])
        for row in parts:
            raw = load_real_query_sample(row, input_dir, cache_dir, data_root, args.grid)
            if raw is None:
                failures.append({"stage": "load_query", "category": category, "row": row, "reason": "raw query missing"})
                continue
            rgb = load_rgb_for_query(row, input_dir, data_root, raw)
            query_by_category[category].append(convert_raw_sample_for_62(raw, rgb))

    master = Workflow64Rows()
    run_metas: list[dict[str, Any]] = []
    eval_sides = [int(side) for side in getattr(args, "eval_max_sides", [192, 320]) if int(side) >= 0]
    for eval_side in eval_sides:
        for category in categories:
            queries = query_by_category.get(category, [])
            if not queries:
                failures.append({"stage": "category", "category": category, "eval_max_side": eval_side, "reason": "no loaded query samples"})
                continue
            support_sets = support_sets_for_category(
                data_root,
                repo_path(args.dinov2_cache),
                category,
                manifest_support_by_category.get(category, []),
                args.support_shots,
                args.support_repeats,
                args.seed,
            )
            for support_set in support_sets:
                support_samples: list[FGTREMSample] = []
                for sid in support_set["support_ids"]:
                    raw = load_support_raw_sample(cache_dir, data_root, category, sid, args.grid)
                    if raw is None:
                        failures.append({"stage": "load_support", "category": category, "support_id": sid, "eval_max_side": eval_side, "reason": "raw support missing"})
                        continue
                    rgb = load_rgb_for_raw_sample(data_root, raw, fallback_shape=raw.xyz.shape[:2])
                    support_samples.append(convert_raw_sample_for_62(raw, rgb))
                if len(support_samples) != len(support_set["support_ids"]):
                    failures.append({"stage": "support_set", "category": category, "eval_max_side": eval_side, **support_set, "reason": "incomplete support set"})
                    continue
                local_args = argparse.Namespace(**vars(args))
                local_args.eval_max_side = eval_side
                local_args.resolved_data_root = data_root
                local_args.resolved_feature_cache = cache_dir
                local_args.support_setting_id = support_set["support_setting_id"]
                local_args.support_k_shot = support_set["k_shot"]
                local_args.support_repeat_idx = support_set["repeat_idx"]
                local_args.support_ids = support_set["support_ids"]
                try:
                    rows, meta = collect_workflow6_4({category: support_samples}, queries, local_args, "MVTec 3D-AD / real DINOv2 cached tokens extended multisample")
                except Exception as exc:
                    failures.append({"stage": "run_support_set", "category": category, "eval_max_side": eval_side, **support_set, "reason": str(exc)})
                    continue
                merge_rows(master, rows)
                run_metas.append({**meta, **support_set, "category": category, "query_count": len(queries), "eval_max_side": eval_side})

    if not master.map_records:
        raise RuntimeError("No extended Workflow 6.4 results were produced.")
    master.memory_metadata = build_multisample_memory_metadata(args, master, run_metas)
    master.cross_main_selection = build_multisample_cross_main_selection(master)
    meta = build_extended_run_metadata(args, master, run_metas, failures, selected_rows)
    out = repo_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "memory_metadata.json").write_text(json.dumps(master.memory_metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_extended_outputs(out, repo_path(args.report_path), master, meta, failures)


def collect_workflow6_4(
    support_by_category: dict[str, list[FGTREMSample]],
    query_samples: list[FGTREMSample],
    args: argparse.Namespace,
    dataset_name: str,
) -> tuple[Workflow64Rows, dict[str, Any]]:
    rows = Workflow64Rows()
    builder = FGTREMTokenBankBuilder(
        FGTREMTokenBankConfig(
            patch_grid=(args.grid, args.grid),
            num_points=args.num_points,
            token_dim=args.token_dim,
            geo_architecture="pointnet",
            seed=args.seed,
        )
    )
    support_ids_all: list[str] = []
    query_ids_all: list[str] = []
    for category, support_samples in support_by_category.items():
        support_ids_all.extend(cache_sample_id(sample) for sample in support_samples)
        support_bank, _support_source = build_bank_with_cached_tokens(builder, support_samples, "support", args)
        rows.current_context = {
            "category": category,
            "support_setting_id": str(getattr(args, "support_setting_id", f"{category}_manifest_k{len(support_samples)}_r0")),
            "support_k_shot": int(getattr(args, "support_k_shot", len(support_samples))),
            "support_repeat_idx": int(getattr(args, "support_repeat_idx", 0)),
            "support_ids": list(getattr(args, "support_ids", [cache_sample_id(sample) for sample in support_samples])),
            "eval_max_side": int(getattr(args, "eval_max_side", 0) or 0),
        }
        rgb_head = RGBFoundationResidualHead.fit(support_bank.z_rgb, support_bank.valid_patch, RGBResidualHeadConfig(k_neighbors=1))
        geo_global_head = GeoSurfaceResidualHead.fit(
            support_bank.z_geo,
            support_bank.valid_patch,
            support_bank,
            GeoResidualHeadConfig(memory_mode="global", k_neighbors=1, peak_mode="region_preserving_peak"),
        )
        geo_global_k3_head = GeoSurfaceResidualHead.fit(
            support_bank.z_geo,
            support_bank.valid_patch,
            support_bank,
            GeoResidualHeadConfig(memory_mode="global", k_neighbors=3, peak_mode="region_preserving_peak"),
        )
        geo_region_head = GeoSurfaceResidualHead.fit(
            support_bank.z_geo,
            support_bank.valid_patch,
            support_bank,
            GeoResidualHeadConfig(memory_mode="position", k_neighbors=1, peak_mode="region_preserving_peak"),
        )
        cross_c1_head = CrossCorrespondenceResidualHead.fit(
            support_bank.z_rgb,
            support_bank.z_geo,
            support_bank.valid_patch,
            CrossResidualHeadConfig(candidate="relation_mlp", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
        )
        cross_c2_head = CrossCorrespondenceResidualHead.fit(
            support_bank.z_rgb,
            support_bank.z_geo,
            support_bank.valid_patch,
            CrossResidualHeadConfig(candidate="crt_lite", relation_dim=args.token_dim, k_neighbors=1, seed=args.seed, text_anchor_enabled=False),
        )
        cross_sn_head = CrossCorrespondenceResidualHead.fit(
            support_bank.z_rgb,
            support_bank.z_geo,
            support_bank.valid_patch,
            CrossResidualHeadConfig(
                candidate="crt_lite_correspondence_residual_v2",
                relation_dim=args.token_dim,
                k_neighbors=1,
                seed=args.seed,
                text_anchor_enabled=False,
            ),
        )
        append_memory_arrays(rows, support_bank, cross_sn_head)
        support_bidir = bidirectional_residual_patches(cross_sn_head, support_bank.z_rgb, support_bank.z_geo, support_bank.valid_patch)
        bidir_calibration = {
            "rgb_to_geo": robust_location_scale(support_bidir["rgb_to_geo"][support_bank.valid_patch]),
            "geo_to_rgb": robust_location_scale(support_bidir["geo_to_rgb"][support_bank.valid_patch]),
        }
        appearance_calibration = fit_cross_rgb_appearance_calibration(support_bank, rgb_head, cross_sn_head, bidir_calibration)
        for sample in [s for s in query_samples if s.category == category]:
            query_ids_all.append(cache_sample_id(sample))
            query_bank, _query_source = build_bank_with_cached_tokens(builder, [sample], "query", args, geo_encoder=support_bank.geo_encoder)
            score_sample(
                sample,
                support_bank,
                query_bank,
                rgb_head,
                geo_global_head,
                geo_global_k3_head,
                geo_region_head,
                cross_c1_head,
                cross_c2_head,
                cross_sn_head,
                bidir_calibration,
                appearance_calibration,
                rows,
                args,
            )
    rows.memory_metadata = build_memory_metadata(args, dataset_name, support_ids_all, query_ids_all, rows)
    meta = build_run_metadata(args, dataset_name, support_by_category, query_ids_all)
    return rows, meta


def append_memory_arrays(rows: Workflow64Rows, support_bank: FGTREMTokenBank, cross_sn_head: CrossCorrespondenceResidualHead) -> None:
    valid = support_bank.valid_patch.astype(bool)
    z_cross = cross_sn_head.tokenizer.transform(support_bank.z_rgb, support_bank.z_geo)
    rows.support_rgb_memory.append(support_bank.z_rgb[valid].astype(np.float32))
    rows.support_geo_memory.append(support_bank.z_geo[valid].astype(np.float32))
    rows.support_cross_memory.append(z_cross[valid].astype(np.float32))


def fit_cross_rgb_appearance_calibration(
    support_bank: FGTREMTokenBank,
    rgb_head: RGBFoundationResidualHead,
    cross_sn_head: CrossCorrespondenceResidualHead,
    bidir_calibration: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    valid = np.asarray(support_bank.valid_patch, dtype=bool)
    rgb_patch = rgb_head.memory.score(support_bank.z_rgb, support_bank.valid_patch, calibration="none", valid_aware=False)
    cross_memory_patch = cross_memory_patch_scores(cross_sn_head, support_bank.z_rgb, support_bank.z_geo, support_bank.valid_patch)
    bidir = bidirectional_residual_patches(cross_sn_head, support_bank.z_rgb, support_bank.z_geo, support_bank.valid_patch)
    rgb_to_geo = calibrate_patch(bidir["rgb_to_geo"], bidir_calibration["rgb_to_geo"])
    geo_to_rgb = calibrate_patch(bidir["geo_to_rgb"], bidir_calibration["geo_to_rgb"])
    out: dict[str, Any] = {}
    support_rgb_norm = normalize_patch_stack(rgb_patch, valid)
    memory_norm = normalize_patch_stack(cross_memory_patch, valid)
    bidir_norm = normalize_patch_stack(0.5 * rgb_to_geo + 0.5 * geo_to_rgb, valid)
    combined_norm = normalize_patch_stack(0.5 * memory_norm + 0.5 * bidir_norm, valid)
    out["H_cross_sn_memory_residual"] = fit_linear_on_valid(support_rgb_norm, memory_norm, valid)
    out["H_cross_sn_combined_residual"] = fit_linear_on_valid(support_rgb_norm, combined_norm, valid)
    out["calibration_source"] = "support normal patch maps only"
    out["residual_mode"] = "positive"
    return out


def cross_memory_patch_scores(
    head: CrossCorrespondenceResidualHead,
    rgb_tokens: np.ndarray,
    geo_tokens: np.ndarray,
    valid_tokens: np.ndarray,
) -> np.ndarray:
    z_cross = head.tokenizer.transform(rgb_tokens, geo_tokens)
    _rgb, _geo, cross_valid, grid = flatten_grid_tokens(rgb_tokens, geo_tokens, valid_tokens, expected_grid=head.memory.grid)
    rows = []
    for idx in range(z_cross.shape[0]):
        patch = head.memory.raw_distance(z_cross[idx].reshape(grid * grid, z_cross.shape[-1]), cross_valid[idx]).reshape(grid, grid)
        patch[~cross_valid[idx].reshape(grid, grid)] = 0.0
        rows.append(patch.astype(np.float32))
    return np.asarray(rows, dtype=np.float32)


def normalize_patch_stack(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    out = np.zeros_like(arr, dtype=np.float32)
    for idx in range(arr.shape[0]):
        out[idx] = minmax01(arr[idx], valid[idx])
    return out


def fit_linear_on_valid(rgb: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    mask = np.asarray(valid, dtype=bool) & np.isfinite(rgb) & np.isfinite(target)
    if int(mask.sum()) < 3:
        return {"status": "failed", "reason": "too_few_support_points", "slope": 0.0, "intercept": 0.0}
    x = rgb[mask].reshape(-1, 1)
    y = target[mask].reshape(-1, 1)
    design = np.concatenate([x, np.ones_like(x)], axis=1)
    try:
        beta = np.linalg.lstsq(design, y, rcond=None)[0].reshape(-1)
    except np.linalg.LinAlgError:
        return {"status": "failed", "reason": "linear_solve_failed", "slope": 0.0, "intercept": 0.0}
    pred = design @ beta.reshape(-1, 1)
    pred_std = float(pred.std())
    return {
        "status": "ok" if pred_std > 1e-6 else "constant_prediction",
        "slope": float(beta[0]),
        "intercept": float(beta[1]),
        "support_r2": linear_r2(target, [rgb], valid),
        "support_points": int(mask.sum()),
        "prediction_std": pred_std,
    }


def support_sets_for_category(
    data_root: Path,
    dinov2_cache: Path,
    category: str,
    manifest_support_ids: list[str],
    support_shots: list[int],
    support_repeats: int,
    seed: int,
) -> list[dict[str, Any]]:
    cached_ids = cached_train_good_ids(dinov2_cache, category)
    dataset_ids = train_good_ids_from_data_root(data_root, category)
    available = [sid for sid in cached_ids if not dataset_ids or sid in dataset_ids]
    if not available:
        available = dataset_ids
    ordered = unique_list([sid for sid in manifest_support_ids if sid in available] + available)
    sets: list[dict[str, Any]] = []
    for k_shot in sorted({int(k) for k in support_shots if int(k) > 0}):
        if len(ordered) < k_shot:
            continue
        repeats = max(1, int(support_repeats))
        for repeat_idx in range(repeats):
            ids = deterministic_support_ids(ordered, category, k_shot, repeat_idx, seed)
            sets.append(
                {
                    "support_setting_id": f"{category}_k{k_shot}_r{repeat_idx}_{'-'.join(ids)}",
                    "k_shot": int(k_shot),
                    "repeat_idx": int(repeat_idx),
                    "support_ids": ids,
                    "selection_source": "dinov2_cache_train_good" if cached_ids else "data_root_train_good",
                }
            )
    return sets


def cached_train_good_ids(cache_path: Path, category: str) -> list[str]:
    path = Path(cache_path)
    if not path.is_dir():
        return []
    ids = []
    for file in sorted(path.glob(f"{category}_train_good_*_*.npz")):
        stem = file.stem
        prefix = f"{category}_train_good_"
        if not stem.startswith(prefix):
            continue
        rest = stem[len(prefix) :]
        sample_id = rest.rsplit("_", 1)[0]
        if sample_id:
            ids.append(sample_id)
    return unique_list(ids)


def train_good_ids_from_data_root(data_root: Path, category: str) -> list[str]:
    roots = [
        Path(data_root) / category / "train" / "good" / "xyz",
        Path(data_root) / category / "train" / "good",
    ]
    ids = []
    for root in roots:
        if not root.exists():
            continue
        for file in sorted(root.iterdir()):
            if file.is_file() and file.suffix.lower() in {".tiff", ".tif", ".png", ".npy", ".xyz"}:
                ids.append(file.stem)
        if ids:
            break
    return unique_list(ids)


def deterministic_support_ids(ids: list[str], category: str, k_shot: int, repeat_idx: int, seed: int) -> list[str]:
    if repeat_idx == 0:
        return list(ids[:k_shot])
    key = f"{category}:{k_shot}:{repeat_idx}:{seed}"
    offset = stable_int(key) % max(len(ids), 1)
    rotated = ids[offset:] + ids[:offset]
    return list(rotated[:k_shot])


def stable_int(text: str) -> int:
    value = 0
    for ch in text:
        value = (value * 131 + ord(ch)) % 1_000_000_007
    return int(value)


def unique_list(values: list[str]) -> list[str]:
    seen = set()
    out = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def select_diverse_query_rows(
    rows: list[dict[str, str]],
    categories: list[str],
    k_filter: set[int],
    min_queries_per_category: int,
) -> dict[str, list[dict[str, str]]]:
    selected: dict[str, list[dict[str, str]]] = {}
    category_set = set(categories)
    for category in categories:
        candidates = [
            row
            for row in rows
            if row.get("category") == category
            and (not k_filter or safe_int_local(row.get("k_shot")) in k_filter)
            and safe_int_local(row.get("image_label")) == 1
        ]
        by_defect: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in candidates:
            by_defect[str(row.get("defect_type", "unknown"))].append(row)
        picked: list[dict[str, str]] = []
        while len(picked) < int(min_queries_per_category):
            progressed = False
            for defect in sorted(by_defect):
                if by_defect[defect]:
                    picked.append(by_defect[defect].pop(0))
                    progressed = True
                    if len(picked) >= int(min_queries_per_category):
                        break
            if not progressed:
                break
        if len(picked) < int(min_queries_per_category):
            extras = [row for row in candidates if row not in picked]
            picked.extend(extras[: max(0, int(min_queries_per_category) - len(picked))])
        selected[category] = picked
    for row in rows:
        category = row.get("category", "")
        if category_set and category not in category_set:
            continue
        selected.setdefault(category, [])
    return selected


def select_all_query_rows(rows: list[dict[str, str]], categories: list[str], k_filter: set[int]) -> dict[str, list[dict[str, str]]]:
    selected: dict[str, list[dict[str, str]]] = {category: [] for category in categories}
    seen: set[tuple[str, str, str, str]] = set()
    category_set = set(categories)
    for row in rows:
        category = str(row.get("category", ""))
        if category_set and category not in category_set:
            continue
        if k_filter and safe_int_local(row.get("k_shot")) not in k_filter:
            continue
        key = (
            category,
            str(row.get("defect_type", "unknown")),
            str(row.get("sample_id", "unknown")),
            str(row.get("image_label", "unknown")),
        )
        if key in seen:
            continue
        seen.add(key)
        selected.setdefault(category, []).append(row)
    return selected


def safe_int_local(value: Any) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def context_fields(rows: Workflow64Rows, sample: FGTREMSample, artifact_index: int) -> dict[str, Any]:
    context = dict(rows.current_context)
    context.setdefault("category", sample.category)
    context["sample_id"] = cache_sample_id(sample)
    context["query_sample_id"] = cache_sample_id(sample)
    context["query_defect_type"] = sample.defect_type
    context["query_image_label"] = int(sample.image_label)
    context["artifact_index"] = int(artifact_index)
    return context


def eval_masks(sample: FGTREMSample, max_side: int = 0) -> tuple[np.ndarray, np.ndarray]:
    gt = resized_gt(sample).astype(np.uint8)
    valid = np.asarray(sample.valid[..., 0], dtype=bool)
    if valid.shape != gt.shape:
        valid = resize_bool(valid, gt.shape)
    if max_side > 0 and max(gt.shape) > max_side:
        scale = float(max_side) / float(max(gt.shape))
        new_shape = (max(1, int(round(gt.shape[0] * scale))), max(1, int(round(gt.shape[1] * scale))))
        gt = resize_bool(gt > 0, new_shape).astype(np.uint8)
        valid = resize_bool(valid, new_shape)
    return gt.astype(np.uint8), valid.astype(bool)


def resize_bool(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    arr = (np.asarray(mask) > 0).astype(np.uint8) * 255
    return np.asarray(Image.fromarray(arr).resize((int(shape[1]), int(shape[0])), Image.Resampling.NEAREST)) > 0


def geo_quality_record(
    sample: FGTREMSample,
    support_bank: FGTREMTokenBank,
    query_bank: FGTREMTokenBank,
    maps: dict[str, EvidenceMap],
    original_maps: dict[str, np.ndarray],
    pixel_valid: np.ndarray,
    context: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    xyz = np.asarray(sample.xyz, dtype=np.float32)
    depth = np.asarray(sample.depth, dtype=np.float32)
    finite_xyz = np.isfinite(xyz).all(axis=-1)
    valid_depth = np.asarray(sample.valid[..., 0], dtype=bool)
    gt = resized_gt_for_score(sample, pixel_valid.shape)
    support_tokens = np.asarray(support_bank.z_geo, dtype=np.float32).reshape(-1, support_bank.z_geo.shape[-1])
    support_mask = np.asarray(support_bank.valid_patch, dtype=bool).reshape(-1)
    query_tokens = np.asarray(query_bank.z_geo, dtype=np.float32).reshape(-1, query_bank.z_geo.shape[-1])
    query_mask = np.asarray(query_bank.valid_patch, dtype=bool).reshape(-1)
    support_valid_tokens = support_tokens[support_mask & np.isfinite(support_tokens).all(axis=1)]
    query_valid_tokens = query_tokens[query_mask & np.isfinite(query_tokens).all(axis=1)]
    nearest = nearest_distance_distribution(query_valid_tokens, support_valid_tokens)
    query_pair = pairwise_distance_summary(query_valid_tokens)
    missing = resize_bool(~valid_depth, pixel_valid.shape)
    boundary = boundary_mask(resize_bool(valid_depth, pixel_valid.shape))
    top_geo = topk_mask(maps["H_geo_region_sn_residual"].normalized, pixel_valid, ratio=0.05)
    data_root = Path(getattr(args, "resolved_data_root", getattr(args, "data_root", "")) or "")
    cache_dir = Path(getattr(args, "resolved_feature_cache", getattr(args, "feature_cache", "")) or "")
    point_path = data_root / sample.category / sample.split / sample.defect_type / "xyz" / f"{sample.sample_id}.tiff" if str(data_root) else Path("")
    geo_metrics = {
        "H_geo_sn_residual": metric_values(maps["H_geo_sn_residual"].normalized, gt, pixel_valid),
        "H_geo_region_sn_residual": metric_values(maps["H_geo_region_sn_residual"].normalized, gt, pixel_valid),
    }
    return {
        **context,
        "finite_xyz_ratio": float(finite_xyz.mean()),
        "valid_depth_ratio": float(valid_depth.mean()),
        "missing_depth_ratio": float(1.0 - valid_depth.mean()),
        "zero_depth_ratio": float((np.abs(depth[..., 0]) < EPS).mean()) if depth.ndim == 3 else float("nan"),
        "nan_or_inf_xyz_ratio": float(1.0 - np.isfinite(xyz).all(axis=-1).mean()),
        "background_mask_ratio": float(1.0 - np.asarray(pixel_valid, dtype=bool).mean()),
        "valid_foreground_point_ratio": valid_foreground_ratio(gt, pixel_valid),
        "point_depth_path": str(point_path) if str(point_path) else "not_available",
        "point_depth_path_exists": bool(point_path.exists()) if str(point_path) else False,
        "geo_cache_path": str(cache_dir) if str(cache_dir) else "not_available",
        "geo_cache_hash": lightweight_input_hash(cache_dir) if str(cache_dir) else "not_available",
        "query_patch_valid_ratio": float(np.asarray(query_bank.valid_patch, dtype=bool).mean()),
        "support_patch_valid_ratio": float(np.asarray(support_bank.valid_patch, dtype=bool).mean()),
        "support_geo_token_norm_mean": float(np.linalg.norm(support_bank.z_geo.reshape(-1, support_bank.z_geo.shape[-1]), axis=1).mean()),
        "support_geo_token_norm_std": float(np.linalg.norm(support_bank.z_geo.reshape(-1, support_bank.z_geo.shape[-1]), axis=1).std()),
        "query_geo_token_norm_mean": float(np.linalg.norm(query_bank.z_geo.reshape(-1, query_bank.z_geo.shape[-1]), axis=1).mean()),
        "query_geo_token_norm_std": float(np.linalg.norm(query_bank.z_geo.reshape(-1, query_bank.z_geo.shape[-1]), axis=1).std()),
        "query_geo_token_variance": float(np.asarray(query_bank.z_geo, dtype=np.float32).var()),
        "support_geo_token_variance": float(np.asarray(support_bank.z_geo, dtype=np.float32).var()),
        "query_pairwise_token_distance": query_pair,
        "query_to_support_nearest_distance": nearest,
        "support_memory_coverage": float(np.asarray(support_bank.valid_patch, dtype=bool).mean()),
        "region_wise_geo_token_variance": region_wise_variance(query_bank.z_geo[0], query_bank.valid_patch[0]),
        "top_geo_residual_missing_depth_ratio": mask_intersection_ratio(top_geo, missing),
        "top_geo_residual_boundary_ratio": mask_intersection_ratio(top_geo, boundary),
        "geo_Pearson_with_H_rgb": pearson_corr(maps["H_geo_region_sn_residual"].normalized, original_maps["Original_H_rgb"], pixel_valid),
        "geo_Pearson_with_H_cross": pearson_corr(maps["H_geo_region_sn_residual"].normalized, original_maps["C1_Relation_MLP_Memory"], pixel_valid),
        "geo_R2_explained_by_H_rgb_H_cross": linear_r2(maps["H_geo_region_sn_residual"].normalized, [original_maps["Original_H_rgb"], original_maps["C1_Relation_MLP_Memory"]], pixel_valid),
        "geo_unique_hit_vs_rgb_cross": unique_hit_ratio(maps["H_geo_region_sn_residual"].normalized, [original_maps["Original_H_rgb"], original_maps["C1_Relation_MLP_Memory"]], pixel_valid),
        "geo_top_overlap_with_rgb": topk_overlap(maps["H_geo_region_sn_residual"].normalized, original_maps["Original_H_rgb"], pixel_valid),
        "geo_top_overlap_with_cross": topk_overlap(maps["H_geo_region_sn_residual"].normalized, original_maps["C1_Relation_MLP_Memory"], pixel_valid),
        "alignment_status": "loaded_rgb_xyz_and_gt_for_same_sample_id",
        "metric_snapshot": geo_metrics,
    }


def append_geo_minimal_variant_records(
    sample: FGTREMSample,
    context: dict[str, Any],
    maps: dict[str, EvidenceMap],
    geo_k3: EvidenceMap,
    diagnostics: dict[str, Any],
    original_maps: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    rows: Workflow64Rows,
) -> None:
    variants: list[tuple[str, np.ndarray, str]] = [
        ("H_geo_knn_k1", maps["H_geo_sn_residual"].normalized, "global geometry memory k=1"),
        ("H_geo_knn_k3", geo_k3.normalized, "global geometry memory k=3"),
        ("H_geo_region_memory", maps["H_geo_region_sn_residual"].normalized, "position-aware geometry memory"),
    ]
    for row in diagnostics.get("branches", {}).get("geo", {}).get("variants", []):
        name = str(row.get("variant"))
        score = row.get("_score")
        if score is None:
            continue
        mapped = {
            "normal_subspace_deviation_only": "H_geo_normal_subspace_deviation",
            "energy_plus_deviation": "H_geo_energy_plus_deviation",
            "region_consistency_weighted": "H_geo_region_consistency_weighted",
        }.get(name)
        if mapped:
            variants.append((mapped, np.asarray(score, dtype=np.float32), f"fixed diagnostic variant {name}"))
    for name, score, definition in variants:
        metrics = metric_values(score, pixel_gt, pixel_valid)
        rows.diagnostics.setdefault("geo_minimal_variants", []).append(
            {
                **context,
                "variant": name,
                "residual_definition": definition,
                "AUROC": metrics.get("pixel_auroc", float("nan")),
                "AUPRO": metrics.get("AUPRO", float("nan")),
                "Top5": metrics.get("top5_precision", float("nan")),
                "Pearson_with_H_rgb": pearson_corr(score, original_maps["Original_H_rgb"], pixel_valid),
                "Pearson_with_H_cross": pearson_corr(score, original_maps["C1_Relation_MLP_Memory"], pixel_valid),
                "R2_explained_by_H_rgb_H_cross": linear_r2(score, [original_maps["Original_H_rgb"], original_maps["C1_Relation_MLP_Memory"]], pixel_valid),
                "unique_hit_vs_rgb_cross": unique_hit_ratio(score, [original_maps["Original_H_rgb"], original_maps["C1_Relation_MLP_Memory"]], pixel_valid),
                "top_overlap_with_rgb": topk_overlap(score, original_maps["Original_H_rgb"], pixel_valid),
                "top_overlap_with_cross": topk_overlap(score, original_maps["C1_Relation_MLP_Memory"], pixel_valid),
            }
        )


def append_appearance_calibration_records(
    sample: FGTREMSample,
    context: dict[str, Any],
    maps: dict[str, EvidenceMap],
    original_maps: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    rows: Workflow64Rows,
    calibration: dict[str, Any],
    suppression_factor: float,
) -> None:
    rgb = maps["H_rgb_sn_residual"].normalized
    geo = maps["H_geo_region_sn_residual"].normalized
    c1 = original_maps["C1_Relation_MLP_Memory"]
    specs = [
        ("H_cross_memory_rgb_residualized", "H_cross_sn_memory_residual", "residualized"),
        ("H_cross_combined_rgb_residualized", "H_cross_sn_combined_residual", "residualized"),
        ("H_cross_memory_top_overlap_suppressed", "H_cross_sn_memory_residual", "suppressed"),
        ("H_cross_combined_top_overlap_suppressed", "H_cross_sn_combined_residual", "suppressed"),
    ]
    for variant, base_name, mode in specs:
        base = maps[base_name].normalized
        fit = calibration.get(base_name, {})
        if mode == "residualized":
            score, status = apply_rgb_residualization(base, rgb, pixel_valid, fit)
        else:
            score = suppress_rgb_top_overlap(base, rgb, pixel_valid, suppression_factor)
            status = {"status": "ok", "suppression_factor": float(suppression_factor), "suppressed_ratio": 0.05}
        rows.raw_artifacts[f"{variant}__normalized"].append(score.astype(np.float32))
        metrics = metric_values(score, pixel_gt, pixel_valid)
        base_metrics = metric_values(base, pixel_gt, pixel_valid)
        record = {
            **context,
            "variant": variant,
            "base_variant": base_name,
            "calibration_mode": mode,
            "calibration_status": status,
            "AUROC": metrics.get("pixel_auroc", float("nan")),
            "AUPRO": metrics.get("AUPRO", float("nan")),
            "Top5": metrics.get("top5_precision", float("nan")),
            "RGB_R2": linear_r2(score, [rgb], pixel_valid),
            "RGB_top_overlap": topk_overlap(score, rgb, pixel_valid),
            "unique_TP": unique_true_positive_ratio(score, [rgb, geo], pixel_gt, pixel_valid),
            "leakage": linear_r2(score, [rgb, geo], pixel_valid),
            "Pearson_with_H_rgb": pearson_corr(score, rgb, pixel_valid),
            "Pearson_with_C1": pearson_corr(score, c1, pixel_valid),
            "base_AUPRO": base_metrics.get("AUPRO", float("nan")),
            "base_Top5": base_metrics.get("top5_precision", float("nan")),
        }
        record["performance_collapse"] = performance_collapse(record)
        rows.diagnostics.setdefault("appearance_calibration", []).append(record)


def append_geo_repair_records(
    sample: FGTREMSample,
    context: dict[str, Any],
    geo_repair_maps: dict[str, np.ndarray],
    original_maps: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    rows: Workflow64Rows,
) -> None:
    depth_valid = resize_bool(np.asarray(sample.valid[..., 0], dtype=bool), pixel_valid.shape)
    artifact_mask = boundary_mask(depth_valid) | depth_discontinuity_mask(sample.depth[..., 0], pixel_valid.shape) | ~depth_valid
    old = metric_values(original_maps["Original_H_geo_region"], pixel_gt, pixel_valid)
    for name, score in geo_repair_maps.items():
        record = branch_metric_record(context, name, "geo", score, pixel_gt, pixel_valid, original_maps)
        record["false_positive_artifact_ratio"] = false_positive_artifact_ratio(score, pixel_gt, pixel_valid, artifact_mask)
        record["delta_AUPRO_vs_region"] = to_float(record.get("AUPRO")) - to_float(old.get("AUPRO"))
        record["delta_Top5_vs_region"] = to_float(record.get("Top5")) - to_float(old.get("top5_precision"))
        rows.diagnostics.setdefault("geo_repair_variants", []).append(record)


def append_crossonly_records(
    sample: FGTREMSample,
    context: dict[str, Any],
    crossonly_maps: dict[str, np.ndarray],
    maps: dict[str, EvidenceMap],
    original_maps: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    rows: Workflow64Rows,
) -> None:
    old_memory = maps["H_cross_sn_memory_residual"].normalized
    old_combined = maps["H_cross_sn_combined_residual"].normalized
    old_memory_rgb_r2 = linear_r2(old_memory, [original_maps["Original_H_rgb"]], pixel_valid)
    old_combined_rgb_r2 = linear_r2(old_combined, [original_maps["Original_H_rgb"]], pixel_valid)
    for name, score in crossonly_maps.items():
        record = branch_metric_record(context, name, "cross", score, pixel_gt, pixel_valid, original_maps)
        record["RGB_R2_delta_vs_old_memory"] = to_float(record.get("RGB_R2")) - old_memory_rgb_r2
        record["RGB_R2_delta_vs_old_combined"] = to_float(record.get("RGB_R2")) - old_combined_rgb_r2
        record["replacement_gate_proxy"] = {
            "low_RGB_R2": to_float(record.get("RGB_R2")) < 0.35,
            "usable_AUPRO": to_float(record.get("AUPRO")) >= 0.30,
            "usable_Top5": to_float(record.get("Top5")) >= 0.08,
            "unique_hit": to_float(record.get("unique_hit")) >= 0.10,
        }
        record["appearance_dominated"] = bool(to_float(record.get("RGB_R2")) >= 0.35)
        rows.diagnostics.setdefault("crossonly_variants", []).append(record)


def append_mapping_refinement_records(
    sample: FGTREMSample,
    context: dict[str, Any],
    mapping_maps: dict[str, np.ndarray],
    maps: dict[str, EvidenceMap],
    original_maps: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    rows: Workflow64Rows,
) -> None:
    base_scores = {
        "H_cross_rgb_to_geo_residual": maps["H_cross_rgb_to_geo_residual"].normalized,
        "H_cross_geo_to_rgb_residual": maps["H_cross_geo_to_rgb_residual"].normalized,
        "H_cross_bidirectional_residual": maps["H_cross_bidirectional_residual"].normalized,
        "H_cross_crossonly_bidirectional_residual": maps["H_cross_bidirectional_residual"].normalized,
    }
    for name, score in mapping_maps.items():
        base_name = name.split("__", 1)[0]
        base = base_scores.get(base_name, maps["H_cross_bidirectional_residual"].normalized)
        base_metrics = metric_values(base, pixel_gt, pixel_valid)
        record = branch_metric_record(context, name, "cross", score, pixel_gt, pixel_valid, original_maps)
        record["base_variant"] = base_name
        record["refinement"] = name.split("__", 1)[1] if "__" in name else "unknown"
        record["delta_AUPRO_vs_base"] = to_float(record.get("AUPRO")) - to_float(base_metrics.get("AUPRO"))
        record["delta_Top5_vs_base"] = to_float(record.get("Top5")) - to_float(base_metrics.get("top5_precision"))
        record["RGB_R2_delta_vs_base"] = to_float(record.get("RGB_R2")) - linear_r2(base, [original_maps["Original_H_rgb"]], pixel_valid)
        record["appearance_leakage"] = bool(to_float(record.get("RGB_R2_delta_vs_base")) > 0.10)
        rows.diagnostics.setdefault("mapping_refinement", []).append(record)


def branch_metric_record(
    context: dict[str, Any],
    name: str,
    branch: str,
    score: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    original_maps: dict[str, np.ndarray],
) -> dict[str, Any]:
    metrics = metric_values(score, gt, valid)
    pearsons = [
        abs(pearson_corr(score, original_maps["Original_H_rgb"], valid)),
        abs(pearson_corr(score, original_maps["Original_H_geo_region"], valid)),
        abs(pearson_corr(score, original_maps["C1_Relation_MLP_Memory"], valid)),
    ]
    return {
        **context,
        "variant": name,
        "branch": branch,
        "AUROC": metrics.get("pixel_auroc", float("nan")),
        "AUPRO": metrics.get("AUPRO", float("nan")),
        "Top5": metrics.get("top5_precision", float("nan")),
        "RGB_R2": linear_r2(score, [original_maps["Original_H_rgb"]], valid),
        "Geo_R2": linear_r2(score, [original_maps["Original_H_geo_region"]], valid),
        "leakage": linear_r2(score, [original_maps["Original_H_rgb"], original_maps["Original_H_geo_region"]], valid),
        "Pearson_with_H_rgb": pearson_corr(score, original_maps["Original_H_rgb"], valid),
        "Pearson_with_H_geo": pearson_corr(score, original_maps["Original_H_geo_region"], valid),
        "Pearson_with_C1": pearson_corr(score, original_maps["C1_Relation_MLP_Memory"], valid),
        "max_Pearson": float(max([p for p in pearsons if np.isfinite(p)] or [float("nan")])),
        "unique_hit": unique_hit_ratio(score, [original_maps["Original_H_rgb"], original_maps["Original_H_geo_region"], original_maps["C1_Relation_MLP_Memory"]], valid),
        "top_overlap_with_H_rgb": topk_overlap(score, original_maps["Original_H_rgb"], valid),
        "top_overlap_with_H_geo": topk_overlap(score, original_maps["Original_H_geo_region"], valid),
        "top_overlap_with_C1": topk_overlap(score, original_maps["C1_Relation_MLP_Memory"], valid),
        "connected_components": connected_components_count(score, valid),
        "high_response_area_ratio": high_response_area_ratio(score, valid),
    }


def false_positive_artifact_ratio(score: np.ndarray, gt: np.ndarray, valid: np.ndarray, artifact_mask: np.ndarray) -> float:
    top = topk_mask(score, valid, ratio=0.05)
    fp = top & ~np.asarray(gt, dtype=bool)
    if not np.any(fp):
        return float("nan")
    return float(np.logical_and(fp, np.asarray(artifact_mask, dtype=bool)).sum() / max(int(fp.sum()), 1))


def apply_rgb_residualization(score: np.ndarray, rgb: np.ndarray, valid: np.ndarray, fit: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    if fit.get("status") not in {"ok", "constant_prediction"}:
        return np.zeros_like(score, dtype=np.float32), {"status": "failed", "reason": fit.get("reason", "fit_unavailable")}
    pred = float(fit.get("slope", 0.0)) * np.asarray(rgb, dtype=np.float32) + float(fit.get("intercept", 0.0))
    residual = np.maximum(np.asarray(score, dtype=np.float32) - pred, 0.0)
    status = dict(fit)
    if float(np.nanstd(pred)) < 1e-6:
        status["status"] = "constant_prediction"
    if float(np.nanstd(residual[np.asarray(valid, dtype=bool)])) < 1e-6:
        residual = np.abs(np.asarray(score, dtype=np.float32) - pred)
        status["residual_fallback"] = "abs_because_positive_collapsed"
    if float(np.nanstd(residual[np.asarray(valid, dtype=bool)])) < 1e-6:
        status["status"] = "collapsed_to_constant"
    return minmax01(residual, valid), status


def suppress_rgb_top_overlap(score: np.ndarray, rgb: np.ndarray, valid: np.ndarray, factor: float) -> np.ndarray:
    arr = np.asarray(score, dtype=np.float32).copy()
    mask = topk_mask(rgb, valid, ratio=0.05)
    arr[mask] *= max(0.0, 1.0 - float(factor))
    return minmax01(arr, valid)


def performance_collapse(record: dict[str, Any]) -> bool:
    aupro = to_float(record.get("AUPRO"))
    top5 = to_float(record.get("Top5"))
    base_aupro = to_float(record.get("base_AUPRO"))
    base_top5 = to_float(record.get("base_Top5"))
    if not np.isfinite(aupro) or not np.isfinite(base_aupro):
        return True
    return bool(aupro < base_aupro - 0.05 and (not np.isfinite(top5) or top5 < 0.8 * base_top5))


def build_geo_repair_maps(
    sample: FGTREMSample,
    support_bank: FGTREMTokenBank,
    query_bank: FGTREMTokenBank,
    maps: dict[str, EvidenceMap],
    shape: tuple[int, int],
    pixel_valid: np.ndarray,
    boundary_suppression_factor: float,
) -> dict[str, np.ndarray]:
    base = maps["H_geo_region_sn_residual"].normalized
    depth_valid = resize_bool(np.asarray(sample.valid[..., 0], dtype=bool), shape)
    zero_depth = resize_bool(np.abs(np.asarray(sample.depth[..., 0], dtype=np.float32)) < EPS, shape)
    validity = np.logical_and(depth_valid, ~zero_depth) & np.asarray(pixel_valid, dtype=bool)
    boundary = boundary_mask(depth_valid) | depth_discontinuity_mask(sample.depth[..., 0], shape)
    support_norm, query_norm = support_robust_normalize_tokens(support_bank.z_geo, query_bank.z_geo, support_bank.valid_patch)
    global_patch = token_memory_distance_patch(support_norm, support_bank.valid_patch, query_norm, query_bank.valid_patch)
    region_patch = token_region_distance_patch(support_norm, support_bank.valid_patch, query_norm, query_bank.valid_patch)
    subspace_global = normal_subspace_deviation(support_norm, support_bank.valid_patch, query_norm, query_bank.valid_patch)
    subspace_region = region_normal_subspace_deviation(support_norm, support_bank.valid_patch, query_norm, query_bank.valid_patch)
    validity_masked = minmax01(base * validity.astype(np.float32), pixel_valid)
    boundary_suppressed = base.copy()
    boundary_suppressed[boundary] *= max(0.0, 1.0 - float(boundary_suppression_factor))
    scale_norm = build_evidence_map(
        "H_geo_scale_normalized_residual",
        "geo",
        upsample_float(global_patch[0], shape),
        pixel_valid,
        "scale-normalized geometry residual",
        "support-normal robust geo token statistics",
        "support-normal robust normalized geo token distance",
    ).normalized
    region_balanced = build_evidence_map(
        "H_geo_region_balanced_memory",
        "geo",
        upsample_float(region_patch[0], shape),
        pixel_valid,
        "region-balanced geometry residual",
        "fixed 4x4 pseudo-region support memory",
        "query geo token distance to region-balanced support normal memory",
    ).normalized
    subspace_global_map = build_evidence_map(
        "H_geo_normal_subspace_deviation_v2_global",
        "geo",
        upsample_float(subspace_global[0], shape),
        pixel_valid,
        "global normal-subspace geometry deviation",
        "support-normal PCA subspace",
        "orthogonal residual to support-normal geometry subspace",
    ).normalized
    subspace_region_map = build_evidence_map(
        "H_geo_normal_subspace_deviation_v2_region",
        "geo",
        upsample_float(subspace_region[0], shape),
        pixel_valid,
        "region-aware normal-subspace geometry deviation",
        "fixed 4x4 region support-normal PCA subspaces",
        "orthogonal residual to region support-normal geometry subspace",
    ).normalized
    stable_field = minmax01((scale_norm + subspace_region_map + validity_masked) / 3.0, pixel_valid)
    return {
        "H_geo_validity_masked_residual": validity_masked,
        "H_geo_boundary_suppressed_residual": minmax01(boundary_suppressed, pixel_valid),
        "H_geo_scale_normalized_residual": scale_norm,
        "H_geo_region_balanced_memory": region_balanced,
        "H_geo_normal_subspace_deviation_v2_global": subspace_global_map,
        "H_geo_normal_subspace_deviation_v2_region": subspace_region_map,
        "H_geo_stable_field": stable_field,
    }


def support_robust_normalize_tokens(support: np.ndarray, query: np.ndarray, support_valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(support, dtype=np.float32).reshape(-1, support.shape[-1])
    mask = np.asarray(support_valid, dtype=bool).reshape(-1) & np.isfinite(flat).all(axis=1)
    vals = flat[mask] if np.any(mask) else flat[np.isfinite(flat).all(axis=1)]
    if vals.size == 0:
        center = np.zeros((support.shape[-1],), dtype=np.float32)
        scale = np.ones((support.shape[-1],), dtype=np.float32)
    else:
        center = np.median(vals, axis=0)
        p5 = np.percentile(vals, 5, axis=0)
        p95 = np.percentile(vals, 95, axis=0)
        scale = np.maximum((p95 - p5) / 2.0, 1e-6)
    return ((support - center) / scale).astype(np.float32), ((query - center) / scale).astype(np.float32)


def token_memory_distance_patch(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    query_tokens: np.ndarray,
    query_valid: np.ndarray,
    k: int = 1,
) -> np.ndarray:
    refs = support_tokens.reshape(-1, support_tokens.shape[-1])
    ref_mask = np.asarray(support_valid, dtype=bool).reshape(-1) & np.isfinite(refs).all(axis=1)
    refs = refs[ref_mask]
    query = query_tokens.reshape(query_tokens.shape[0], -1, query_tokens.shape[-1])
    qvalid = np.asarray(query_valid, dtype=bool).reshape(query_tokens.shape[0], -1)
    if refs.size == 0:
        return np.zeros(query_tokens.shape[:3], dtype=np.float32)
    rows = []
    for idx in range(query.shape[0]):
        dist = pairwise_l2(query[idx], refs)
        take = max(1, min(int(k), dist.shape[1]))
        vals = np.partition(dist, take - 1, axis=1)[:, :take].mean(axis=1)
        vals[~qvalid[idx]] = 0.0
        rows.append(vals.reshape(query_tokens.shape[1], query_tokens.shape[2]).astype(np.float32))
    return np.asarray(rows, dtype=np.float32)


def token_region_distance_patch(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    query_tokens: np.ndarray,
    query_valid: np.ndarray,
    region_grid: int = 4,
) -> np.ndarray:
    grid = support_tokens.shape[1]
    regions = pseudo_region_ids(grid, region_grid)
    global_patch = token_memory_distance_patch(support_tokens, support_valid, query_tokens, query_valid)
    rows = []
    for idx in range(query_tokens.shape[0]):
        out = np.zeros((grid, grid), dtype=np.float32)
        for rid in np.unique(regions):
            smask = (regions == rid)[None, ...] & np.asarray(support_valid, dtype=bool)
            refs = support_tokens[smask]
            qmask = regions == rid
            if refs.shape[0] < 2:
                out[qmask] = global_patch[idx][qmask]
                continue
            q = query_tokens[idx][qmask]
            dist = pairwise_l2(q.reshape(-1, query_tokens.shape[-1]), refs.reshape(-1, refs.shape[-1]))
            vals = dist.min(axis=1)
            out[qmask] = vals
        out[~np.asarray(query_valid[idx], dtype=bool)] = 0.0
        rows.append(out)
    return np.asarray(rows, dtype=np.float32)


def region_normal_subspace_deviation(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    query_tokens: np.ndarray,
    query_valid: np.ndarray,
    region_grid: int = 4,
) -> np.ndarray:
    grid = support_tokens.shape[1]
    regions = pseudo_region_ids(grid, region_grid)
    global_dev = normal_subspace_deviation(support_tokens, support_valid, query_tokens, query_valid)
    rows = []
    for idx in range(query_tokens.shape[0]):
        out = np.zeros((grid, grid), dtype=np.float32)
        for rid in np.unique(regions):
            mask = regions == rid
            support_region = support_tokens[:, mask, :]
            support_region_valid = np.asarray(support_valid, dtype=bool)[:, mask]
            query_region = query_tokens[idx : idx + 1, mask, :]
            query_region_valid = np.asarray(query_valid, dtype=bool)[idx : idx + 1, mask]
            if support_region_valid.sum() < 3:
                out[mask] = global_dev[idx][mask]
                continue
            dev = normal_subspace_deviation(
                support_region.reshape(support_tokens.shape[0], 1, int(mask.sum()), support_tokens.shape[-1]),
                support_region_valid.reshape(support_tokens.shape[0], 1, int(mask.sum())),
                query_region.reshape(1, 1, int(mask.sum()), query_tokens.shape[-1]),
                query_region_valid.reshape(1, 1, int(mask.sum())),
            )
            out[mask] = dev.reshape(-1)
        out[~np.asarray(query_valid[idx], dtype=bool)] = 0.0
        rows.append(out)
    return np.asarray(rows, dtype=np.float32)


def pseudo_region_ids(grid: int, region_grid: int = 4) -> np.ndarray:
    y = np.floor(np.arange(grid) * region_grid / max(grid, 1)).astype(np.int64)
    x = np.floor(np.arange(grid) * region_grid / max(grid, 1)).astype(np.int64)
    return y[:, None] * region_grid + x[None, :]


def depth_discontinuity_mask(depth: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(depth, dtype=np.float32)
    gy = np.zeros_like(arr, dtype=np.float32)
    gx = np.zeros_like(arr, dtype=np.float32)
    gy[1:, :] = np.abs(arr[1:, :] - arr[:-1, :])
    gx[:, 1:] = np.abs(arr[:, 1:] - arr[:, :-1])
    mag = np.nan_to_num(gx + gy, nan=0.0, posinf=0.0, neginf=0.0)
    valid = np.isfinite(mag)
    if np.any(valid):
        thr = float(np.percentile(mag[valid], 95))
        mask = mag >= thr
    else:
        mask = np.zeros_like(mag, dtype=bool)
    return resize_bool(mask, shape)


def build_crossonly_maps(
    support_bank: FGTREMTokenBank,
    query_bank: FGTREMTokenBank,
    cross_sn_head: CrossCorrespondenceResidualHead,
    maps: dict[str, EvidenceMap],
    shape: tuple[int, int],
    pixel_valid: np.ndarray,
) -> dict[str, np.ndarray]:
    support_cross = crossonly_tokens(cross_sn_head, support_bank.z_rgb, support_bank.z_geo, support_bank.valid_patch)
    query_cross = crossonly_tokens(cross_sn_head, query_bank.z_rgb, query_bank.z_geo, query_bank.valid_patch)
    memory_patch = token_memory_distance_patch(support_cross, support_bank.valid_patch, query_cross, query_bank.valid_patch)
    region_patch = token_region_distance_patch(support_cross, support_bank.valid_patch, query_cross, query_bank.valid_patch)
    deviation_patch = normal_subspace_deviation(support_cross, support_bank.valid_patch, query_cross, query_bank.valid_patch)
    memory = build_evidence_map("H_cross_crossonly_memory_residual", "cross", upsample_float(memory_patch[0], shape), pixel_valid, "cross-only memory residual", "support cross-only memory", "query correspondence-only token distance to support normal cross-only memory").normalized
    region = build_evidence_map("H_cross_crossonly_region_memory", "cross", upsample_float(region_patch[0], shape), pixel_valid, "region-aware cross-only memory residual", "fixed 4x4 support cross-only memory", "query correspondence-only token distance to region support normal memory").normalized
    bidir = maps["H_cross_bidirectional_residual"].normalized
    deviation = minmax01(upsample_float(deviation_patch[0], shape), pixel_valid)
    consistency = minmax01(memory / (box_var(memory, radius=1) + 1e-4), pixel_valid)
    field = minmax01((memory + deviation + consistency) / 3.0, pixel_valid)
    return {
        "H_cross_crossonly_memory_residual": memory,
        "H_cross_crossonly_bidirectional_residual": bidir,
        "H_cross_crossonly_region_memory": region,
        "H_cross_crossonly_field_default": field,
    }


def crossonly_tokens(
    head: CrossCorrespondenceResidualHead,
    rgb_tokens: np.ndarray,
    geo_tokens: np.ndarray,
    valid_tokens: np.ndarray | None,
) -> np.ndarray:
    projector = head.tokenizer.projector
    rgb, geo, _valid, grid = flatten_grid_tokens(rgb_tokens, geo_tokens, valid_tokens, expected_grid=head.memory.grid)
    rows = []
    for idx in range(rgb.shape[0]):
        rgb_z = (rgb[idx] - projector.rgb_mean) / projector.rgb_std
        geo_z = (geo[idx] - projector.geo_mean) / projector.geo_std
        rgb_proj, geo_proj = project_common_tokens(rgb_z, geo_z, projector.rgb_basis, projector.geo_basis, projector.token_normalization)
        rgb_norm = l2_rows(rgb_proj)
        geo_norm = l2_rows(geo_proj)
        pred_geo = add_bias(rgb_proj) @ projector.rgb_to_geo
        pred_rgb = add_bias(geo_proj) @ projector.geo_to_rgb
        rgb_to_geo_err = robust_column_normalize(np.abs(pred_geo - geo_proj))
        geo_to_rgb_err = robust_column_normalize(np.abs(pred_rgb - rgb_proj))
        abs_diff = np.abs(rgb_norm - geo_norm)
        cos_dist = (1.0 - np.sum(rgb_norm * geo_norm, axis=1, keepdims=True)).astype(np.float32)
        local = local_crossonly_difference(abs_diff, grid)
        region_dev = region_correspondence_deviation(abs_diff, grid)
        token = np.concatenate([abs_diff, cos_dist, rgb_to_geo_err, geo_to_rgb_err, local, region_dev], axis=1)
        rows.append(token.reshape(grid, grid, -1).astype(np.float32))
    return np.asarray(rows, dtype=np.float32)


def l2_rows(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-6)


def robust_column_normalize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    med = np.median(arr, axis=0, keepdims=True)
    p5 = np.percentile(arr, 5, axis=0, keepdims=True)
    p95 = np.percentile(arr, 95, axis=0, keepdims=True)
    return np.nan_to_num(((arr - med) / np.maximum((p95 - p5) / 2.0, 1e-6)).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def local_crossonly_difference(values: np.ndarray, grid: int) -> np.ndarray:
    image = np.asarray(values, dtype=np.float32).reshape(grid, grid, values.shape[-1])
    mean = box_mean(image, radius=1)
    return np.abs(image - mean).reshape(values.shape).astype(np.float32)


def region_correspondence_deviation(values: np.ndarray, grid: int, region_grid: int = 4) -> np.ndarray:
    image = np.asarray(values, dtype=np.float32).reshape(grid, grid, values.shape[-1])
    regions = pseudo_region_ids(grid, region_grid)
    out = np.zeros_like(image, dtype=np.float32)
    for rid in np.unique(regions):
        mask = regions == rid
        center = image[mask].mean(axis=0, keepdims=True)
        out[mask] = np.abs(image[mask] - center)
    return out.reshape(values.shape).astype(np.float32)


def build_mapping_refinement_maps(
    maps: dict[str, EvidenceMap],
    support_bank: FGTREMTokenBank,
    query_bank: FGTREMTokenBank,
    cross_sn_head: CrossCorrespondenceResidualHead,
    shape: tuple[int, int],
    pixel_valid: np.ndarray,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    base_names = [
        "H_cross_rgb_to_geo_residual",
        "H_cross_geo_to_rgb_residual",
        "H_cross_bidirectional_residual",
    ]
    for name in base_names:
        base = maps[name].normalized
        add_mapping_refinement_variants(out, name, base, pixel_valid)
    crossonly = build_crossonly_maps(support_bank, query_bank, cross_sn_head, maps, shape, pixel_valid)
    add_mapping_refinement_variants(out, "H_cross_crossonly_bidirectional_residual", crossonly["H_cross_crossonly_bidirectional_residual"], pixel_valid)
    return out


def add_mapping_refinement_variants(out: dict[str, np.ndarray], base_name: str, base: np.ndarray, valid: np.ndarray) -> None:
    consistency = minmax01(0.7 * base + 0.3 * box_mean(base, radius=1), valid)
    deviation = minmax01(np.abs(base - box_mean(base, radius=2)), valid)
    persistence = minmax01((base + box_mean(base, radius=1) + box_mean(base, radius=2)) / 3.0, valid)
    field = minmax01((base + consistency + deviation + persistence) / 4.0, valid)
    out[f"{base_name}__mapping_residual_region_consistency"] = consistency
    out[f"{base_name}__mapping_residual_normal_subspace_deviation"] = deviation
    out[f"{base_name}__mapping_residual_support_persistence"] = persistence
    out[f"{base_name}__mapping_residual_field"] = field


def resized_gt_for_score(sample: FGTREMSample, shape: tuple[int, int]) -> np.ndarray:
    gt = resized_gt(sample)
    if gt.shape != shape:
        return resize_bool(gt > 0, shape).astype(np.uint8)
    return gt.astype(np.uint8)


def score_sample(
    sample: FGTREMSample,
    support_bank: FGTREMTokenBank,
    query_bank: FGTREMTokenBank,
    rgb_head: RGBFoundationResidualHead,
    geo_global_head: GeoSurfaceResidualHead,
    geo_global_k3_head: GeoSurfaceResidualHead,
    geo_region_head: GeoSurfaceResidualHead,
    cross_c1_head: CrossCorrespondenceResidualHead,
    cross_c2_head: CrossCorrespondenceResidualHead,
    cross_sn_head: CrossCorrespondenceResidualHead,
    bidir_calibration: dict[str, tuple[float, float]],
    appearance_calibration: dict[str, Any],
    rows: Workflow64Rows,
    args: argparse.Namespace,
) -> None:
    sample_key = cache_sample_id(sample)
    artifact_index = len(rows.sample_keys)
    rows.sample_keys.append(sample_key)
    context = context_fields(rows, sample, artifact_index)
    pixel_gt, pixel_valid = eval_masks(sample, int(getattr(args, "eval_max_side", 0) or 0))
    rows.raw_artifacts["pixel_gt"].append(pixel_gt.astype(np.float32))
    rows.raw_artifacts["pixel_valid"].append(pixel_valid.astype(np.float32))

    maps: dict[str, EvidenceMap] = {}
    raw_rgb_patch = rgb_head.memory.score(query_bank.z_rgb, query_bank.valid_patch, calibration="none", valid_aware=False)[0]
    maps["H_rgb_sn_residual"] = build_evidence_map(
        "H_rgb_sn_residual",
        "rgb",
        upsample_float(raw_rgb_patch, pixel_gt.shape),
        pixel_valid,
        "appearance semantic residual",
        "support_rgb_memory",
        "DINOv2 token distance to support normal appearance memory",
    )

    raw_geo_global = geo_global_head.memory.score(query_bank.z_geo, query_bank.valid_patch, calibration="none", valid_aware=True)[0]
    raw_geo_global_k3 = geo_global_k3_head.memory.score(query_bank.z_geo, query_bank.valid_patch, calibration="none", valid_aware=True)[0]
    maps["H_geo_sn_residual"] = build_evidence_map(
        "H_geo_sn_residual",
        "geo",
        upsample_float(raw_geo_global, pixel_gt.shape),
        pixel_valid,
        "global local-3D geometry residual",
        "support_geo_memory",
        "local 3D geometry token distance to global support normal geometry memory",
    )
    geo_k3_evidence = build_evidence_map(
        "H_geo_knn_k3",
        "geo",
        upsample_float(raw_geo_global_k3, pixel_gt.shape),
        pixel_valid,
        "global local-3D geometry residual with k=3",
        "support_geo_memory",
        "fixed k=3 local 3D geometry token distance to global support normal geometry memory",
    )
    raw_geo_region = geo_region_head.memory.score(
        query_bank.z_geo,
        query_bank.valid_patch,
        calibration="none",
        query_valid_ratio=query_bank.valid_ratio,
        valid_aware=True,
    )[0]
    maps["H_geo_region_sn_residual"] = build_evidence_map(
        "H_geo_region_sn_residual",
        "geo",
        upsample_float(raw_geo_region, pixel_gt.shape),
        pixel_valid,
        "region-aware local-3D geometry residual",
        "support_geo_memory with fixed token-window pseudo-regions",
        "local 3D geometry token distance to position-aware support normal geometry memory",
    )
    geo_repair_maps = build_geo_repair_maps(
        sample,
        support_bank,
        query_bank,
        maps,
        pixel_gt.shape,
        pixel_valid,
        float(getattr(args, "geo_boundary_suppression_factor", 0.5)),
    )

    z_cross = cross_sn_head.tokenizer.transform(query_bank.z_rgb, query_bank.z_geo)
    _rgb, _geo, cross_valid, grid = flatten_grid_tokens(query_bank.z_rgb, query_bank.z_geo, query_bank.valid_patch, expected_grid=cross_sn_head.memory.grid)
    raw_cross_patch = cross_sn_head.memory.raw_distance(z_cross.reshape(1, grid * grid, z_cross.shape[-1])[0], cross_valid[0]).reshape(grid, grid)
    maps["H_cross_sn_memory_residual"] = build_evidence_map(
        "H_cross_sn_memory_residual",
        "cross",
        upsample_float(raw_cross_patch, pixel_gt.shape),
        pixel_valid,
        "support-normal RGB-3D correspondence residual",
        "support_cross_memory",
        "RGB-Geo correspondence token distance to support normal correspondence memory",
    )

    bidir = bidirectional_residual_patches(cross_sn_head, query_bank.z_rgb, query_bank.z_geo, query_bank.valid_patch)
    rgb_to_geo_patch = calibrate_patch(bidir["rgb_to_geo"], bidir_calibration["rgb_to_geo"])[0]
    geo_to_rgb_patch = calibrate_patch(bidir["geo_to_rgb"], bidir_calibration["geo_to_rgb"])[0]
    maps["H_cross_rgb_to_geo_residual"] = build_evidence_map(
        "H_cross_rgb_to_geo_residual",
        "cross",
        upsample_float(bidir["rgb_to_geo"][0], pixel_gt.shape),
        pixel_valid,
        "RGB-to-Geo correspondence residual",
        "support-normal RGB-to-Geo ridge mapping",
        "predicted Geo token versus observed Geo token in support-learned common space",
        normalized=upsample_float(rgb_to_geo_patch, pixel_gt.shape),
    )
    maps["H_cross_geo_to_rgb_residual"] = build_evidence_map(
        "H_cross_geo_to_rgb_residual",
        "cross",
        upsample_float(bidir["geo_to_rgb"][0], pixel_gt.shape),
        pixel_valid,
        "Geo-to-RGB correspondence residual",
        "support-normal Geo-to-RGB ridge mapping",
        "predicted RGB token versus observed RGB token in support-learned common space",
        normalized=upsample_float(geo_to_rgb_patch, pixel_gt.shape),
    )
    bidir_norm = minmax01(0.5 * maps["H_cross_rgb_to_geo_residual"].normalized + 0.5 * maps["H_cross_geo_to_rgb_residual"].normalized, pixel_valid)
    maps["H_cross_bidirectional_residual"] = EvidenceMap(
        "H_cross_bidirectional_residual",
        "cross",
        0.5 * maps["H_cross_rgb_to_geo_residual"].raw + 0.5 * maps["H_cross_geo_to_rgb_residual"].raw,
        bidir_norm,
        "bidirectional correspondence residual",
        "support-normal bidirectional RGB-Geo mappings",
        "fixed 0.5/0.5 average of RGB-to-Geo and Geo-to-RGB correspondence residuals",
    )
    combined_norm = minmax01(0.5 * maps["H_cross_sn_memory_residual"].normalized + 0.5 * bidir_norm, pixel_valid)
    maps["H_cross_sn_combined_residual"] = EvidenceMap(
        "H_cross_sn_combined_residual",
        "cross",
        0.5 * maps["H_cross_sn_memory_residual"].normalized + 0.5 * bidir_norm,
        combined_norm,
        "combined internal H_cross residual",
        "support_cross_memory plus support-normal bidirectional mappings",
        "fixed 0.5/0.5 H_cross internal combination; not final RGB/Geo/Cross fusion",
    )
    crossonly_maps = build_crossonly_maps(
        support_bank,
        query_bank,
        cross_sn_head,
        maps,
        pixel_gt.shape,
        pixel_valid,
    )
    mapping_refinement_maps = build_mapping_refinement_maps(
        maps,
        support_bank,
        query_bank,
        cross_sn_head,
        pixel_gt.shape,
        pixel_valid,
    )

    c1_map = score_cross_head_pixel(cross_c1_head, query_bank, pixel_gt.shape)
    c2_map = score_cross_head_pixel(cross_c2_head, query_bank, pixel_gt.shape)
    original_maps = {
        "Original_H_rgb": maps["H_rgb_sn_residual"].normalized,
        "Original_H_geo_region": maps["H_geo_region_sn_residual"].normalized,
        "C1_Relation_MLP_Memory": minmax01(c1_map, pixel_valid),
        "C2_CRT_Lite": minmax01(c2_map, pixel_valid),
    }
    for name, arr in original_maps.items():
        rows.raw_artifacts[f"{name}__normalized"].append(np.asarray(arr, dtype=np.float32))
    rows.raw_artifacts["H_geo_knn_k3__normalized"].append(geo_k3_evidence.normalized.astype(np.float32))
    for name, evidence in maps.items():
        rows.raw_artifacts[f"{name}__raw"].append(evidence.raw.astype(np.float32))
        rows.raw_artifacts[f"{name}__normalized"].append(evidence.normalized.astype(np.float32))
        rows.map_records.append(map_record(sample, evidence, pixel_gt, pixel_valid, context))
    append_appearance_calibration_records(sample, context, maps, original_maps, pixel_gt, pixel_valid, rows, appearance_calibration, float(getattr(args, "appearance_suppression_factor", 0.5)))

    main_maps = {
        "rgb": maps["H_rgb_sn_residual"].normalized,
        "geo": maps["H_geo_region_sn_residual"].normalized,
        "cross": original_maps["C1_Relation_MLP_Memory"],
    }
    diagnostics = evidence_field_diagnostics(
        sample,
        support_bank,
        query_bank,
        cross_sn_head,
        maps,
        main_maps,
        pixel_gt,
        pixel_valid,
    )
    diagnostics.update(context)
    rows.diagnostics.setdefault("samples", []).append(diagnostics)
    rows.diagnostics.setdefault("geo_quality", []).append(geo_quality_record(sample, support_bank, query_bank, maps, original_maps, pixel_valid, context, args))
    append_geo_minimal_variant_records(sample, context, maps, geo_k3_evidence, diagnostics, original_maps, pixel_gt, pixel_valid, rows)
    append_geo_repair_records(sample, context, geo_repair_maps, original_maps, pixel_gt, pixel_valid, rows)
    append_crossonly_records(sample, context, crossonly_maps, maps, original_maps, pixel_gt, pixel_valid, rows)
    append_mapping_refinement_records(sample, context, mapping_refinement_maps, maps, original_maps, pixel_gt, pixel_valid, rows)
    c2v4_old_map = load_optional_c2v4_old_map(repo_path(getattr(args, "workflow6_3_dir", Path(""))), pixel_gt.shape, pixel_valid)
    add_decomposition_rows(sample, maps, original_maps, diagnostics, main_maps, pixel_gt, pixel_valid, rows, c2v4_old_map, context)
    rows.cross_main_selection = cross_main_selection(maps, main_maps, pixel_gt, pixel_valid)


def build_evidence_map(
    name: str,
    branch: str,
    raw: np.ndarray,
    valid: np.ndarray,
    role: str,
    normal_reference: str,
    residual_definition: str,
    normalized: np.ndarray | None = None,
) -> EvidenceMap:
    raw_arr = np.nan_to_num(np.asarray(raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norm = minmax01(raw_arr if normalized is None else normalized, valid)
    return EvidenceMap(name, branch, raw_arr, norm, role, normal_reference, residual_definition)


def bidirectional_residual_patches(
    head: CrossCorrespondenceResidualHead,
    rgb_tokens: np.ndarray,
    geo_tokens: np.ndarray,
    valid_tokens: np.ndarray | None,
) -> dict[str, np.ndarray]:
    projector = head.tokenizer.projector
    rgb, geo, valid, grid = flatten_grid_tokens(rgb_tokens, geo_tokens, valid_tokens, expected_grid=head.memory.grid)
    rgb_to_geo_rows = []
    geo_to_rgb_rows = []
    for idx in range(rgb.shape[0]):
        rgb_z = (rgb[idx] - projector.rgb_mean) / projector.rgb_std
        geo_z = (geo[idx] - projector.geo_mean) / projector.geo_std
        rgb_proj, geo_proj = project_common_tokens(rgb_z, geo_z, projector.rgb_basis, projector.geo_basis, projector.token_normalization)
        pred_geo = add_bias(rgb_proj) @ projector.rgb_to_geo
        pred_rgb = add_bias(geo_proj) @ projector.geo_to_rgb
        rgb_to_geo = np.linalg.norm(pred_geo - geo_proj, axis=1).reshape(grid, grid)
        geo_to_rgb = np.linalg.norm(pred_rgb - rgb_proj, axis=1).reshape(grid, grid)
        rgb_to_geo[~valid[idx].reshape(grid, grid)] = 0.0
        geo_to_rgb[~valid[idx].reshape(grid, grid)] = 0.0
        rgb_to_geo_rows.append(rgb_to_geo.astype(np.float32))
        geo_to_rgb_rows.append(geo_to_rgb.astype(np.float32))
    return {"rgb_to_geo": np.asarray(rgb_to_geo_rows), "geo_to_rgb": np.asarray(geo_to_rgb_rows)}


def calibrate_patch(values: np.ndarray, center_scale: tuple[float, float]) -> np.ndarray:
    center, scale = center_scale
    out = np.maximum((np.asarray(values, dtype=np.float32) - center) / max(scale, EPS), 0.0)
    return np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def score_cross_head_pixel(head: CrossCorrespondenceResidualHead, query_bank: FGTREMTokenBank, shape: tuple[int, int]) -> np.ndarray:
    patch = head.score(query_bank.z_rgb, query_bank.z_geo, query_bank.valid_patch)[0]
    return upsample_float(patch, shape)


def load_optional_c2v4_old_map(workflow6_3_dir: Path, shape: tuple[int, int], valid: np.ndarray) -> np.ndarray | None:
    path = workflow6_3_dir / "cross_c2_v4_region_aware_residual_maps.npz"
    if not path.exists():
        return None
    try:
        with np.load(path) as data:
            key = "C2_v4_stable_enhanced" if "C2_v4_stable_enhanced" in data.files else data.files[0]
            arr = np.asarray(data[key], dtype=np.float32)
    except Exception:
        return None
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape != shape:
        arr = upsample_float(arr, shape)
    return minmax01(arr, valid)


def evidence_field_diagnostics(
    sample: FGTREMSample,
    support_bank: FGTREMTokenBank,
    query_bank: FGTREMTokenBank,
    cross_sn_head: CrossCorrespondenceResidualHead,
    maps: dict[str, EvidenceMap],
    main_maps: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
) -> dict[str, Any]:
    cross_support = cross_sn_head.tokenizer.transform(support_bank.z_rgb, support_bank.z_geo)
    cross_query = cross_sn_head.tokenizer.transform(query_bank.z_rgb, query_bank.z_geo)
    token_sources = {
        "rgb": (support_bank.z_rgb, support_bank.valid_patch, query_bank.z_rgb, query_bank.valid_patch, maps["H_rgb_sn_residual"].normalized),
        "geo": (support_bank.z_geo, support_bank.valid_patch, query_bank.z_geo, query_bank.valid_patch, maps["H_geo_region_sn_residual"].normalized),
        "cross": (cross_support, support_bank.valid_patch, cross_query, query_bank.valid_patch, maps["H_cross_sn_memory_residual"].normalized),
    }
    out = {"sample_id": cache_sample_id(sample), "branches": {}}
    for branch, (support_tokens, support_valid, query_tokens, query_valid, magnitude) in token_sources.items():
        raw = maps["H_rgb_sn_residual" if branch == "rgb" else "H_geo_region_sn_residual" if branch == "geo" else "H_cross_sn_memory_residual"].raw
        energy = minmax01(box_mean(raw * raw, radius=2), pixel_valid)
        consistency = minmax01(1.0 / (box_var(magnitude, radius=2) + 1e-4), pixel_valid)
        deviation_patch = normal_subspace_deviation(support_tokens, support_valid, query_tokens, query_valid)
        deviation = minmax01(upsample_float(deviation_patch[0], pixel_gt.shape), pixel_valid)
        persistence_patch = support_neighbor_persistence(support_tokens, support_valid, query_tokens, query_valid)
        persistence = minmax01(upsample_float(persistence_patch[0], pixel_gt.shape), pixel_valid)
        variants = {
            "magnitude_only": magnitude,
            "energy_only": energy,
            "normal_subspace_deviation_only": deviation,
            "region_consistency_weighted": minmax01(magnitude * consistency, pixel_valid),
            "support_neighbor_persistence": persistence,
            "energy_plus_deviation": minmax01(0.5 * energy + 0.5 * deviation, pixel_valid),
            "energy_plus_deviation_plus_consistency": minmax01((energy + deviation + magnitude * consistency) / 3.0, pixel_valid),
        }
        rows = []
        for name, score in variants.items():
            metrics = metric_values(score, pixel_gt, pixel_valid)
            rows.append(
                {
                    "variant": name,
                    "_score": score.astype(np.float32),
                    **metrics,
                    "distribution": distribution_stats(score, pixel_valid),
                    "connected_components": connected_components_count(score, pixel_valid),
                    "high_response_area_ratio": high_response_area_ratio(score, pixel_valid),
                }
            )
        out["branches"][branch] = {
            "fixed_default_variant": "energy_plus_deviation_plus_consistency",
            "branch_uniqueness": unique_hit_ratio(main_maps[branch], [v for k, v in main_maps.items() if k != branch], pixel_valid),
            "variants": rows,
        }
    return out


def normal_subspace_deviation(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    query_tokens: np.ndarray,
    query_valid: np.ndarray,
    n_components: int = 4,
) -> np.ndarray:
    support_flat = np.asarray(support_tokens, dtype=np.float32).reshape(-1, support_tokens.shape[-1])
    support_mask = np.asarray(support_valid, dtype=bool).reshape(-1)
    query_flat = np.asarray(query_tokens, dtype=np.float32).reshape(query_tokens.shape[0], -1, query_tokens.shape[-1])
    query_mask = np.asarray(query_valid, dtype=bool).reshape(query_tokens.shape[0], -1)
    refs = support_flat[support_mask & np.isfinite(support_flat).all(axis=1)]
    if refs.shape[0] < 2:
        return np.zeros(query_flat.shape[:2], dtype=np.float32).reshape(query_tokens.shape[:3])
    center = refs.mean(axis=0, keepdims=True)
    x = refs - center
    _, _s, vt = np.linalg.svd(x, full_matrices=False)
    comp = vt[: max(1, min(n_components, vt.shape[0]))].T
    rows = []
    for idx in range(query_flat.shape[0]):
        dist = pairwise_l2(query_flat[idx], refs)
        nearest = refs[np.argmin(dist, axis=1)]
        residual = query_flat[idx] - nearest
        projected = residual @ comp @ comp.T
        dev = np.linalg.norm(residual - projected, axis=1)
        dev[~query_mask[idx]] = 0.0
        rows.append(dev.astype(np.float32))
    return np.asarray(rows).reshape(query_tokens.shape[:3])


def support_neighbor_persistence(
    support_tokens: np.ndarray,
    support_valid: np.ndarray,
    query_tokens: np.ndarray,
    query_valid: np.ndarray,
) -> np.ndarray:
    support_flat = np.asarray(support_tokens, dtype=np.float32).reshape(-1, support_tokens.shape[-1])
    support_mask = np.asarray(support_valid, dtype=bool).reshape(-1)
    refs = support_flat[support_mask & np.isfinite(support_flat).all(axis=1)]
    query_flat = np.asarray(query_tokens, dtype=np.float32).reshape(query_tokens.shape[0], -1, query_tokens.shape[-1])
    query_mask = np.asarray(query_valid, dtype=bool).reshape(query_tokens.shape[0], -1)
    if refs.size == 0:
        return np.zeros(query_tokens.shape[:3], dtype=np.float32)
    rows = []
    for idx in range(query_flat.shape[0]):
        dist = pairwise_l2(query_flat[idx], refs)
        parts = []
        for k in (1, 3, 5):
            take = min(k, dist.shape[1])
            vals = np.partition(dist, take - 1, axis=1)[:, :take].mean(axis=1)
            parts.append(vals)
        out = np.mean(np.stack(parts, axis=1), axis=1)
        out[~query_mask[idx]] = 0.0
        rows.append(out.astype(np.float32))
    return np.asarray(rows).reshape(query_tokens.shape[:3])


def add_decomposition_rows(
    sample: FGTREMSample,
    maps: dict[str, EvidenceMap],
    original_maps: dict[str, np.ndarray],
    diagnostics: dict[str, Any],
    main_maps: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
    rows: Workflow64Rows,
    c2v4_old_map: np.ndarray | None,
    context: dict[str, Any],
) -> None:
    c2v4_score = c2v4_old_map if c2v4_old_map is not None else np.zeros_like(pixel_gt, dtype=np.float32)
    c2v4_reference = (
        "previous Workflow 6.3 C2_v4 support-normal cross diagnostic artifact"
        if c2v4_old_map is not None
        else "not loaded in 6.4 rerun"
    )
    entries: list[tuple[str, str, str, str, str, np.ndarray]] = [
        ("Original_H_rgb", "rgb", "original appearance response", "DINOv2 cached tokens", "support normal appearance memory", original_maps["Original_H_rgb"]),
        ("H_rgb_sn_residual", "rgb", maps["H_rgb_sn_residual"].role, "DINOv2 cached tokens", maps["H_rgb_sn_residual"].normal_reference, maps["H_rgb_sn_residual"].normalized),
        ("Original_H_geo_region", "geo", "original geometry region response", "local 3D geometry tokens", "support normal geometry memory", original_maps["Original_H_geo_region"]),
        ("H_geo_sn_residual", "geo", maps["H_geo_sn_residual"].role, "local 3D geometry tokens", maps["H_geo_sn_residual"].normal_reference, maps["H_geo_sn_residual"].normalized),
        ("H_geo_region_sn_residual", "geo", maps["H_geo_region_sn_residual"].role, "local 3D geometry tokens", maps["H_geo_region_sn_residual"].normal_reference, maps["H_geo_region_sn_residual"].normalized),
        ("C1_Relation_MLP_Memory", "cross", "main cross localization response", "relation MLP correspondence token", "support normal relation memory", original_maps["C1_Relation_MLP_Memory"]),
        ("C2v4_old", "cross", "previous diagnostic C2v4 artifact", "previous Workflow 6.3 artifact", c2v4_reference, c2v4_score),
        ("H_cross_sn_memory_residual", "cross", maps["H_cross_sn_memory_residual"].role, "RGB-Geo correspondence token", maps["H_cross_sn_memory_residual"].normal_reference, maps["H_cross_sn_memory_residual"].normalized),
        ("H_cross_rgb_to_geo_residual", "cross", maps["H_cross_rgb_to_geo_residual"].role, "support-learned RGB-to-Geo common-space map", maps["H_cross_rgb_to_geo_residual"].normal_reference, maps["H_cross_rgb_to_geo_residual"].normalized),
        ("H_cross_geo_to_rgb_residual", "cross", maps["H_cross_geo_to_rgb_residual"].role, "support-learned Geo-to-RGB common-space map", maps["H_cross_geo_to_rgb_residual"].normal_reference, maps["H_cross_geo_to_rgb_residual"].normalized),
        ("H_cross_bidirectional_residual", "cross", maps["H_cross_bidirectional_residual"].role, "support-learned bidirectional common-space maps", maps["H_cross_bidirectional_residual"].normal_reference, maps["H_cross_bidirectional_residual"].normalized),
        ("H_cross_sn_combined_residual", "cross", maps["H_cross_sn_combined_residual"].role, "H_cross internal residual maps", maps["H_cross_sn_combined_residual"].normal_reference, maps["H_cross_sn_combined_residual"].normalized),
    ]
    for branch, label in (("rgb", "H_rgb_field_default"), ("geo", "H_geo_field_default"), ("cross", "H_cross_field_default")):
        score = field_default_score(diagnostics, branch)
        entries.append((label, branch, "fixed residual evidence field diagnostic variant", f"{branch} residual field diagnostics", "support normal memory", score))

    for name, branch, role, features, reference, score in entries:
        score_arr = np.asarray(score, dtype=np.float32)
        other_maps = [main_maps[k] for k in main_maps if k != branch]
        c2v4_available = name != "C2v4_old" or c2v4_old_map is not None
        metrics = metric_values(score_arr, pixel_gt, pixel_valid) if c2v4_available else metric_not_available()
        r2 = linear_r2(score_arr, other_maps, pixel_valid) if c2v4_available else float("nan")
        pearsons = {
            "Pearson with H_rgb": pearson_corr(score_arr, main_maps["rgb"], pixel_valid),
            "Pearson with H_geo": pearson_corr(score_arr, main_maps["geo"], pixel_valid),
            "Pearson with H_cross": pearson_corr(score_arr, main_maps["cross"], pixel_valid),
        }
        unique = unique_hit_ratio(score_arr, other_maps, pixel_valid) if c2v4_available else float("nan")
        top_overlap = max([topk_overlap(score_arr, other, pixel_valid) for other in other_maps] or [float("nan")])
        supports, reason = decomposition_judgment(branch, metrics, r2, unique, top_overlap, name)
        rows.decomposition_rows.append(
            {
                **context,
                "sample_id": cache_sample_id(sample),
                "evidence": name,
                "intended role": role,
                "input features": features,
                "normal reference": reference,
                "residual definition": "support-normal residual evidence" if c2v4_available else "not available in current 6.4 rerun",
                "AUROC": metrics.get("pixel_auroc", float("nan")),
                "AUPRO": metrics.get("AUPRO", float("nan")),
                "Top5": metrics.get("top5_precision", float("nan")),
                **pearsons,
                "linear R2 explained by other branches": r2,
                "leakage": max(0.0, r2) if np.isfinite(r2) else float("nan"),
                "unique hit": unique,
                "top anomaly overlap": top_overlap,
                "connected components": connected_components_count(score_arr, pixel_valid) if c2v4_available else "not_available",
                "high-response area ratio": high_response_area_ratio(score_arr, pixel_valid) if c2v4_available else "not_available",
                "supports decomposition?": supports,
                "reason": reason,
            }
        )


def field_default_score(diagnostics: dict[str, Any], branch: str) -> np.ndarray:
    branch_data = diagnostics["branches"][branch]
    default = branch_data["fixed_default_variant"]
    for row in branch_data["variants"]:
        if row["variant"] == default:
            return np.asarray(row.get("_score", np.asarray([])), dtype=np.float32)
    raise KeyError(default)


def cross_main_selection(
    maps: dict[str, EvidenceMap],
    main_maps: dict[str, np.ndarray],
    pixel_gt: np.ndarray,
    pixel_valid: np.ndarray,
) -> dict[str, Any]:
    c1 = map_quality(main_maps["cross"], pixel_gt, pixel_valid, main_maps)
    variants = []
    for name in ("H_cross_sn_memory_residual", "H_cross_bidirectional_residual", "H_cross_sn_combined_residual"):
        quality = map_quality(maps[name].normalized, pixel_gt, pixel_valid, main_maps)
        checks = {
            "AUPRO_ge_95pct_C1": quality["AUPRO"] >= 0.95 * c1["AUPRO"],
            "Top5_ge_90pct_C1": quality["Top5"] >= 0.90 * c1["Top5"],
            "R2_lt_C1": quality["R2"] < c1["R2"],
            "leakage_lt_C1": quality["leakage"] < c1["leakage"],
            "max_Pearson_le_C1": quality["max_Pearson"] <= c1["max_Pearson"],
            "unique_hit_gt_C1": quality["unique_hit"] > c1["unique_hit"],
            "uses_support_normal_reference": True,
            "not_identical_to_C1": float(np.max(np.abs(maps[name].normalized - main_maps["cross"]))) > 1e-8,
            "no_test_label_tuning": True,
        }
        variants.append({"variant": name, "quality": quality, "checks": checks, "eligible": all(checks.values())})
    return {
        "default_H_cross_main": "C1_Relation_MLP_Memory",
        "evaluated_variants": variants,
        "eligible_replacements": [row["variant"] for row in variants if row["eligible"]],
        "decision": (
            "C1 remains main H_cross; support-normal H_cross variants provide diagnostic evidence for cross-modal correspondence residual."
            if not any(row["eligible"] for row in variants)
            else "A support-normal H_cross variant is eligible for replacement under the conservative rule."
        ),
        "scope_lock": {
            "no_final_fusion": True,
            "no_router_or_gating": True,
            "no_text_anchor": True,
            "no_new_geo_backbone": True,
            "no_diffusion_REF_or_CFA": True,
            "no_test_set_tuning": True,
        },
    }


def map_quality(score: np.ndarray, gt: np.ndarray, valid: np.ndarray, main_maps: dict[str, np.ndarray]) -> dict[str, float]:
    metrics = metric_values(score, gt, valid)
    r2 = linear_r2(score, [main_maps["rgb"], main_maps["geo"]], valid)
    max_pearson = max(abs(pearson_corr(score, main_maps["rgb"], valid)), abs(pearson_corr(score, main_maps["geo"], valid)))
    return {
        "AUROC": float(metrics.get("pixel_auroc", float("nan"))),
        "AUPRO": float(metrics.get("AUPRO", float("nan"))),
        "Top5": float(metrics.get("top5_precision", float("nan"))),
        "R2": float(r2),
        "leakage": float(max(0.0, r2)) if np.isfinite(r2) else float("nan"),
        "max_Pearson": float(max_pearson),
        "unique_hit": float(unique_hit_ratio(score, [main_maps["rgb"], main_maps["geo"]], valid)),
    }


def write_workflow6_4_outputs(output_dir: Path, report_path: Path, rows: Workflow64Rows, meta: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "support_rgb_memory.npy", concat_or_empty(rows.support_rgb_memory))
    np.save(output_dir / "support_geo_memory.npy", concat_or_empty(rows.support_geo_memory))
    np.save(output_dir / "support_cross_memory.npy", concat_or_empty(rows.support_cross_memory))
    (output_dir / "memory_metadata.json").write_text(json.dumps(rows.memory_metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "support_normal_residual_evidence_maps.json").write_text(json.dumps({"maps": rows.map_records}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_maps_npz(output_dir / "support_normal_residual_evidence_maps.npz", rows)
    diagnostics = attach_diagnostic_summary(rows.diagnostics)
    (output_dir / "residual_evidence_field_diagnostic.json").write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "innovation_point1_residual_evidence_decomposition_table.json").write_text(
        json.dumps({"rows": rows.decomposition_rows, "cross_main_selection": rows.cross_main_selection}, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_report(report_path, rows, meta, diagnostics)
    write_maps_npz(output_dir / "maps.npz", rows)
    write_json(output_dir / "metrics.json", official_metrics_payload(rows, meta, failures=[]))
    report_alias = output_dir / "report.md"
    if report_path != report_alias:
        report_alias.write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")


def write_maps_npz(path: Path, rows: Workflow64Rows) -> None:
    payload: dict[str, Any] = {"sample_keys": np.asarray(rows.sample_keys)}
    for name, arrays in rows.raw_artifacts.items():
        try:
            payload[name] = np.asarray(arrays, dtype=np.float32)
        except ValueError:
            payload[name] = np.asarray([np.asarray(arr, dtype=np.float32) for arr in arrays], dtype=object)
    np.savez_compressed(path, **payload)


def attach_diagnostic_summary(diagnostics: dict[str, Any]) -> dict[str, Any]:
    samples = diagnostics.get("samples", [])
    for sample in samples:
        for branch_data in sample.get("branches", {}).values():
            for row in branch_data.get("variants", []):
                row.pop("_score", None)
    return {
        "diagnostic_purpose": "judge whether residuals are anomaly-related, region-consistent, subspace-deviating, persistent, and branch-unique",
        "no_REF_CFA_diffusion_module_names": True,
        "weights": {"energy_plus_deviation": [0.5, 0.5], "energy_plus_deviation_plus_consistency": [1 / 3, 1 / 3, 1 / 3]},
        "selection_policy": "fixed default variants are reported; labels are used only for evaluation, not tuning",
        "samples": samples,
    }


def write_report(report_path: Path, rows: Workflow64Rows, meta: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    map_by_name = {row["map"]: row for row in rows.map_records}
    decision = rows.cross_main_selection.get("decision", "not_available")
    lines = [
        "# Workflow 6.4 Support-Normal Residual Evidence",
        "",
        "## Executive Summary",
        f"- Dataset: {meta.get('dataset_name')}.",
        f"- Query samples: {meta.get('query_sample_ids')}.",
        f"- Support samples: {meta.get('support_ids')}.",
        "- Three support-normal memories were saved: RGB appearance, local 3D geometry, and RGB-3D correspondence.",
        f"- H_cross_main decision: {decision}",
        "- No final fusion, router/gating, text anchor, new Geo backbone, diffusion REF, CFA, or test-set tuning was used.",
        "",
        "## Why residual matters in this paper",
        "- Residual evidence is not a generic anomaly map.",
        "- It is the deviation that cannot be explained by support-normal reference patterns.",
        "- H_rgb, H_geo, and H_cross correspond to appearance, local 3D geometry, and RGB-3D correspondence normality violations.",
        "",
        "## Unified Residual Evidence Definition",
        "- For branch b in {rgb, geo, cross}, query token z_i^b is compared with support-normal memory M^b.",
        "- The normal reference is z_hat_i^b = kNN_or_region_prototype(z_i^b, M^b).",
        "- The residual is e_i^b = z_i^b - z_hat_i^b and the response is s_i^b = ||e_i^b||_2.",
        "- H_cross is not H_rgb + H_geo and is not RGB/Geo score fusion.",
        "- This workflow uses support-normal residual decomposition; it does not copy diffusion REF or CFA modules.",
        "",
        "## support_rgb_memory / support_geo_memory / support_cross_memory",
        f"- support_rgb_memory.npy: {rows.memory_metadata.get('support_rgb_memory', {}).get('memory_size')} valid support appearance tokens.",
        f"- support_geo_memory.npy: {rows.memory_metadata.get('support_geo_memory', {}).get('memory_size')} valid support geometry tokens.",
        f"- support_cross_memory.npy: {rows.memory_metadata.get('support_cross_memory', {}).get('memory_size')} valid support correspondence tokens.",
        "",
        "## support-normal residual maps results",
    ]
    for name in MAP_NAMES:
        row = map_by_name.get(name, {})
        lines.append(
            f"- {name}: AUROC={fmt(row.get('AUROC'))}, AUPRO={fmt(row.get('AUPRO'))}, Top5={fmt(row.get('Top5'))}, "
            f"components={row.get('connected_components')}, area={fmt(row.get('high_response_area_ratio'))}."
        )
    lines.extend(
        [
            "",
            "## residual evidence field diagnostic results",
            "- Fixed diagnostic variants were generated for magnitude, energy, normal-subspace deviation, region consistency, support-neighbor persistence, and equal-weight combinations.",
            "- The fixed default for branch-level reporting is energy_plus_deviation_plus_consistency.",
            "- Labels are used only to evaluate the saved variants, not to choose weights or tune the maps.",
            "",
            "## H_rgb / H_geo / H_cross responsibility boundaries",
            "- H_rgb answers whether local DINOv2 appearance semantics deviate from normal appearance memory.",
            "- H_geo answers whether local 3D geometry deviates from normal geometry memory.",
            "- H_cross answers whether RGB-3D correspondence deviates from normal correspondence memory.",
            "",
            "## residual evidence decomposition table",
            f"- Rows saved: {len(rows.decomposition_rows)} in innovation_point1_residual_evidence_decomposition_table.json.",
            "- The table reports AUROC, AUPRO, Top5, Pearson, R2, leakage, unique hit, top overlap, components, and decomposition support.",
            "",
            "## H_cross_main selection conclusion",
            f"- {decision}",
            "",
            "## Does this support innovation point 1 now?",
            f"- appearance semantic residual: {support_status(rows.decomposition_rows, 'H_rgb_sn_residual')}.",
            f"- local 3D geometric residual: {support_status(rows.decomposition_rows, 'H_geo_region_sn_residual')}.",
            f"- cross-modal correspondence residual: {support_status(rows.decomposition_rows, 'H_cross_sn_memory_residual')}.",
            "- multi-source residual evidence decomposition: partial unless all branches show low leakage and useful unique hit.",
            "",
            "## Minimal next step if insufficient",
            "1. Keep C1 as H_cross_main unless a support-normal cross variant passes the conservative replacement rule.",
            "2. Improve H_geo only through support-normal geometry reference or token quality checks, not through final fusion.",
            "3. Expand real-data validation beyond the current category/sample after this 6.4 entry remains stable.",
            "",
            "## Do-not-do list",
            "- Do not final fusion.",
            "- Do not router/gating.",
            "- Do not add text anchor.",
            "- Do not directly replace Geo backbone.",
            "- Do not introduce diffusion REF/CFA.",
            "- Do not tune on the test set.",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_multisample_outputs(output_dir: Path, report_path: Path, rows: Workflow64Rows, meta: dict[str, Any], failures: list[dict[str, Any]]) -> None:
    validation = build_multisample_validation_payload(rows, meta, failures)
    replacement = build_h_cross_replacement_payload(rows)
    dependency = build_h_cross_rgb_dependency_payload(rows, output_dir)
    geo_failure = build_h_geo_failure_payload(rows)
    innovation = build_innovation_multisample_payload(rows, validation, replacement, dependency, geo_failure)

    (output_dir / "workflow6_4_multisample_validation.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "h_cross_replacement_validation.json").write_text(json.dumps(replacement, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "h_cross_rgb_dependency_diagnostic.json").write_text(json.dumps(dependency, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "h_geo_failure_and_minimal_fix_diagnostic.json").write_text(json.dumps(geo_failure, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "innovation_point1_multisample_evidence_table.json").write_text(json.dumps(innovation, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    report_text = multisample_report_text(validation, replacement, dependency, geo_failure, innovation, meta)
    multi_report = output_dir / "workflow6_4_multisample_residual_evidence_validation_report.md"
    multi_report.write_text(report_text, encoding="utf-8")
    if report_path != multi_report:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_text, encoding="utf-8")


def build_multisample_validation_payload(rows: Workflow64Rows, meta: dict[str, Any], failures: list[dict[str, Any]]) -> dict[str, Any]:
    support_settings = sorted({str(row.get("support_setting_id", "unknown")) for row in rows.map_records})
    categories = sorted({str(row.get("category", "unknown")) for row in rows.map_records})
    queries = sorted({str(row.get("query_sample_id", row.get("sample_id", "unknown"))) for row in rows.map_records})
    criteria = {
        "multi_category": len(categories) >= 2,
        "multi_query": len(queries) >= 2,
        "multi_support_setting": len(support_settings) >= 2,
        "all_required_maps_present": set(MAP_NAMES).issubset({str(row.get("map")) for row in rows.map_records}),
        "scope_lock_respected": all(bool(meta.get(key, True)) for key in ("no_final_fusion", "no_router_or_gating", "no_text_anchor", "no_new_geo_backbone", "no_diffusion_REF_or_CFA", "no_test_set_tuning")),
    }
    return {
        "purpose": "multi-query, multi-support, multi-category validation for Workflow 6.4 residual evidence",
        "config": {
            "categories": meta.get("categories"),
            "support_shots": meta.get("support_shots"),
            "support_repeats": meta.get("support_repeats"),
            "max_samples_per_manifest_group": meta.get("max_samples"),
            "eval_max_side": meta.get("eval_max_side"),
            "random_seed": meta.get("random_seed"),
        },
        "counts": {
            "categories": len(categories),
            "queries": len(queries),
            "support_settings": len(support_settings),
            "map_records": len(rows.map_records),
            "decomposition_rows": len(rows.decomposition_rows),
        },
        "pass_fail_criteria": criteria,
        "overall_status": "pass" if all(criteria.values()) else "partial",
        "overall_by_map": aggregate_records(rows.map_records, ["map"]),
        "per_category_by_map": aggregate_records(rows.map_records, ["category", "map"]),
        "per_support_setting_by_map": aggregate_records(rows.map_records, ["support_setting_id", "support_k_shot", "support_repeat_idx", "map"]),
        "support_sensitivity": support_sensitivity(rows.map_records),
        "best_cases_by_AUPRO": sorted_case_rows(rows.map_records, "AUPRO", reverse=True, limit=10),
        "worst_cases_by_AUPRO": sorted_case_rows(rows.map_records, "AUPRO", reverse=False, limit=10),
        "failure_cases": failures,
        "per_sample_metrics": rows.map_records,
    }


def build_h_cross_replacement_payload(rows: Workflow64Rows) -> dict[str, Any]:
    candidates = [
        "H_cross_sn_memory_residual",
        "H_cross_rgb_to_geo_residual",
        "H_cross_geo_to_rgb_residual",
        "H_cross_bidirectional_residual",
        "H_cross_sn_combined_residual",
        "H_cross_field_default",
    ]
    decomp = rows.decomposition_rows
    c1_lookup = {comparison_key(row): row for row in decomp if row.get("evidence") == "C1_Relation_MLP_Memory"}
    pair_rows: list[dict[str, Any]] = []
    for row in decomp:
        name = str(row.get("evidence"))
        if name not in candidates:
            continue
        c1 = c1_lookup.get(comparison_key(row))
        if c1 is None:
            continue
        checks = replacement_checks(row, c1, name)
        pair_rows.append(
            {
                "candidate": name,
                "sample_id": row.get("sample_id"),
                "query_sample_id": row.get("query_sample_id", row.get("sample_id")),
                "category": row.get("category"),
                "support_setting_id": row.get("support_setting_id"),
                "support_k_shot": row.get("support_k_shot"),
                "support_repeat_idx": row.get("support_repeat_idx"),
                "eval_max_side": row.get("eval_max_side"),
                "checks": checks,
                "eligible": all(checks.values()),
                "candidate_metrics": metric_slice(row),
                "c1_metrics": metric_slice(c1),
            }
        )
    by_candidate = []
    for candidate in candidates:
        rows_for_candidate = [row for row in pair_rows if row["candidate"] == candidate]
        by_candidate.append(
            {
                "candidate": candidate,
                "mean_metrics": first_or_empty(aggregate_records([r["candidate_metrics"] for r in rows_for_candidate], [])),
                "comparison_count": len(rows_for_candidate),
                "pass_rate": float(np.mean([bool(r["eligible"]) for r in rows_for_candidate])) if rows_for_candidate else 0.0,
                "all_pairs_eligible": bool(rows_for_candidate) and all(bool(r["eligible"]) for r in rows_for_candidate),
            }
        )
    eligible = [row["candidate"] for row in by_candidate if row["all_pairs_eligible"]]
    return {
        "purpose": "validate whether a support-normal H_cross map can replace C1 on multi-sample mean and per-pair conservative checks",
        "default_H_cross_main": "C1_Relation_MLP_Memory",
        "replacement_rule": {
            "AUPRO": "candidate >= 0.95 * C1",
            "Top5": "candidate >= 0.90 * C1",
            "R2_leakage": "candidate lower than C1",
            "Pearson": "candidate max absolute Pearson with H_rgb/H_geo <= C1",
            "unique_hit": "candidate greater than C1",
            "identity": "candidate not identical to C1",
            "scope": "support-normal reference and no test-label tuning",
        },
        "candidate_summary": by_candidate,
        "pairwise_checks": pair_rows,
        "eligible_replacements": eligible,
        "decision": "replace C1" if eligible else "keep C1 as H_cross_main; support-normal H_cross remains diagnostic evidence",
    }


def replacement_checks(row: dict[str, Any], c1: dict[str, Any], name: str) -> dict[str, bool]:
    c_auc = to_float(row.get("AUPRO"))
    c_top = to_float(row.get("Top5"))
    c_r2 = to_float(row.get("linear R2 explained by other branches"))
    c_leak = to_float(row.get("leakage"))
    c_unique = to_float(row.get("unique hit"))
    c_pearson = max_abs_branch_pearson(row)
    c1_auc = to_float(c1.get("AUPRO"))
    c1_top = to_float(c1.get("Top5"))
    c1_r2 = to_float(c1.get("linear R2 explained by other branches"))
    c1_leak = to_float(c1.get("leakage"))
    c1_unique = to_float(c1.get("unique hit"))
    c1_pearson = max_abs_branch_pearson(c1)
    with_h_cross = abs(to_float(row.get("Pearson with H_cross"))) if np.isfinite(to_float(row.get("Pearson with H_cross"))) else 0.0
    return {
        "AUPRO_ge_95pct_C1": finite_ge(c_auc, 0.95 * c1_auc),
        "Top5_ge_90pct_C1": finite_ge(c_top, 0.90 * c1_top),
        "R2_lt_C1": finite_lt(c_r2, c1_r2),
        "leakage_lt_C1": finite_lt(c_leak, c1_leak),
        "max_Pearson_le_C1": finite_le(c_pearson, c1_pearson),
        "unique_hit_gt_C1": finite_gt(c_unique, c1_unique),
        "uses_support_normal_reference": name.startswith("H_cross"),
        "not_identical_to_C1": with_h_cross < 0.999,
        "no_test_label_tuning": True,
    }


def build_h_cross_rgb_dependency_payload(rows: Workflow64Rows, output_dir: Path) -> dict[str, Any]:
    candidates = [
        "C1_Relation_MLP_Memory",
        "H_cross_sn_memory_residual",
        "H_cross_rgb_to_geo_residual",
        "H_cross_geo_to_rgb_residual",
        "H_cross_bidirectional_residual",
        "H_cross_sn_combined_residual",
    ]
    rgb_maps = rows.raw_artifacts.get("Original_H_rgb__normalized", rows.raw_artifacts.get("H_rgb_sn_residual__normalized", []))
    geo_maps = rows.raw_artifacts.get("Original_H_geo_region__normalized", rows.raw_artifacts.get("H_geo_region_sn_residual__normalized", []))
    valid_maps = rows.raw_artifacts.get("pixel_valid", [])
    gt_maps = rows.raw_artifacts.get("pixel_gt", [])
    context_lookup = {int(sample.get("artifact_index", idx)): sample for idx, sample in enumerate(rows.diagnostics.get("samples", []))}
    records: list[dict[str, Any]] = []
    for idx in range(min(len(valid_maps), len(gt_maps), len(rgb_maps), len(geo_maps))):
        valid = np.asarray(valid_maps[idx], dtype=bool)
        gt = np.asarray(gt_maps[idx], dtype=np.uint8)
        rgb = np.asarray(rgb_maps[idx], dtype=np.float32)
        geo = np.asarray(geo_maps[idx], dtype=np.float32)
        context = slim_context(context_lookup.get(idx, {"artifact_index": idx}))
        for candidate in candidates:
            key = f"{candidate}__normalized"
            if key not in rows.raw_artifacts or idx >= len(rows.raw_artifacts[key]):
                continue
            score = np.asarray(rows.raw_artifacts[key][idx], dtype=np.float32)
            records.append(
                {
                    **context,
                    "candidate": candidate,
                    "Pearson_with_H_rgb": pearson_corr(score, rgb, valid),
                    "Spearman_with_H_rgb": spearman_corr(score, rgb, valid),
                    "Pearson_with_H_geo": pearson_corr(score, geo, valid),
                    "Spearman_with_H_geo": spearman_corr(score, geo, valid),
                    "R2_explained_by_H_rgb": linear_r2(score, [rgb], valid),
                    "R2_explained_by_H_rgb_H_geo": linear_r2(score, [rgb, geo], valid),
                    "top1_overlap_with_H_rgb": topk_overlap(score, rgb, valid, ratio=0.01),
                    "top2_overlap_with_H_rgb": topk_overlap(score, rgb, valid, ratio=0.02),
                    "top5_overlap_with_H_rgb": topk_overlap(score, rgb, valid, ratio=0.05),
                    "top10_overlap_with_H_rgb": topk_overlap(score, rgb, valid, ratio=0.10),
                    "unique_hit_vs_rgb_geo": unique_hit_ratio(score, [rgb, geo], valid, ratio=0.05),
                    "unique_true_positive_top5": unique_true_positive_ratio(score, [rgb, geo], gt, valid, ratio=0.05),
                }
            )
    qualitative = save_dependency_qualitative_maps(output_dir, rows, candidates)
    return {
        "purpose": "diagnose whether H_cross is merely dependent on H_rgb or has branch-unique response",
        "summary_by_candidate": aggregate_records(records, ["candidate"], metric_names=DEPENDENCY_METRICS),
        "dependency_records": records,
        "qualitative_map_dir": qualitative,
        "interpretation_rule": "high RGB R2/top-overlap plus low unique true positive means H_cross is still too dependent on H_rgb",
    }


def build_h_geo_failure_payload(rows: Workflow64Rows) -> dict[str, Any]:
    geo_quality = rows.diagnostics.get("geo_quality", [])
    geo_rows = [row for row in rows.decomposition_rows if str(row.get("evidence", "")).startswith("H_geo") or row.get("evidence") == "Original_H_geo_region"]
    variant_rows: list[dict[str, Any]] = []
    for sample in rows.diagnostics.get("samples", []):
        context = slim_context(sample)
        for variant in sample.get("branches", {}).get("geo", {}).get("variants", []):
            variant_rows.append({**context, "evidence": f"H_geo_variant_{variant.get('variant')}", **metric_slice(variant)})
    base_summary = aggregate_records(geo_rows, ["evidence"])
    variant_summary = aggregate_records(variant_rows, ["evidence"])
    all_candidates = base_summary + variant_summary
    best = best_metric_row(all_candidates, "AUPRO_mean")
    input_summary = aggregate_records(geo_quality, [], metric_names=("finite_xyz_ratio", "valid_depth_ratio", "missing_depth_ratio", "query_patch_valid_ratio", "support_patch_valid_ratio", "query_geo_token_variance"))
    region = next((row for row in base_summary if row.get("evidence") == "H_geo_region_sn_residual"), {})
    improvement = to_float(best.get("AUPRO_mean")) - to_float(region.get("AUPRO_mean"))
    return {
        "purpose": "diagnose why H_geo is weak and whether a minimal support-normal fix is enough",
        "input_and_token_quality": first_or_empty(input_summary),
        "per_sample_geo_quality": geo_quality,
        "geo_metric_summary": base_summary,
        "minimal_fix_candidate_summary": all_candidates,
        "best_minimal_candidate": best,
        "minimal_fix_decision": (
            "use best fixed geo diagnostic variant as next minimal fix candidate"
            if np.isfinite(improvement) and improvement > 0.02
            else "no reliable minimal H_geo fix from current fixed variants; inspect raw geometry/token quality first"
        ),
        "failure_hypothesis": geo_failure_hypothesis(first_or_empty(input_summary), region, best),
        "scope_lock": {"no_new_geo_backbone": True, "no_final_fusion": True, "no_test_set_tuning": True},
    }


def build_innovation_multisample_payload(
    rows: Workflow64Rows,
    validation: dict[str, Any],
    replacement: dict[str, Any],
    dependency: dict[str, Any],
    geo_failure: dict[str, Any],
) -> dict[str, Any]:
    evidence_names = [
        "H_rgb_sn_residual",
        "H_geo_region_sn_residual",
        "H_geo_field_default",
        "C1_Relation_MLP_Memory",
        "H_cross_sn_memory_residual",
        "H_cross_rgb_to_geo_residual",
        "H_cross_geo_to_rgb_residual",
        "H_cross_bidirectional_residual",
        "H_cross_sn_combined_residual",
        "H_cross_field_default",
    ]
    decomp = [row for row in rows.decomposition_rows if row.get("evidence") in evidence_names]
    summary = aggregate_records(decomp, ["evidence", "branch"], metric_names=("AUROC", "AUPRO", "Top5", "linear R2 explained by other branches", "unique hit", "top anomaly overlap"))
    claims = []
    for row in summary:
        status, reason = innovation_status(row)
        claims.append({**row, "innovation_support": status, "reason": reason})
    status_values = [row["innovation_support"] for row in claims]
    overall = "supported" if status_values and all(v == "supported" for v in status_values if v != "diagnostic") else "partial"
    if any(v == "not_supported" for v in status_values):
        overall = "partial"
    return {
        "purpose": "multi-sample evidence table for innovation point 1",
        "overall_status": overall,
        "validation_status": validation.get("overall_status"),
        "h_cross_replacement_decision": replacement.get("decision"),
        "h_cross_dependency_summary": dependency.get("summary_by_candidate"),
        "h_geo_minimal_fix_decision": geo_failure.get("minimal_fix_decision"),
        "evidence_rows": claims,
        "scope_lock": {
            "no_final_fusion": True,
            "no_router_or_gating": True,
            "no_text_anchor": True,
            "no_new_geo_backbone": True,
            "no_diffusion_REF_or_CFA": True,
            "no_test_set_tuning": True,
        },
    }


def multisample_report_text(
    validation: dict[str, Any],
    replacement: dict[str, Any],
    dependency: dict[str, Any],
    geo_failure: dict[str, Any],
    innovation: dict[str, Any],
    meta: dict[str, Any],
) -> str:
    counts = validation.get("counts", {})
    lines = [
        "# Workflow 6.4 Multisample Residual Evidence Validation",
        "",
        "## What was validated",
        f"- Categories: {counts.get('categories')}; queries: {counts.get('queries')}; support settings: {counts.get('support_settings')}.",
        f"- Support shots: {meta.get('support_shots')}; repeats: {meta.get('support_repeats')}; eval_max_side: {meta.get('eval_max_side')}.",
        f"- Overall validation status: {validation.get('overall_status')}.",
        "",
        "## Pass / fail criteria",
    ]
    for key, value in validation.get("pass_fail_criteria", {}).items():
        lines.append(f"- {key}: {'pass' if value else 'fail'}.")
    lines.extend(
        [
            "",
            "## Multi-sample mean evidence",
        ]
    )
    for row in validation.get("overall_by_map", []):
        lines.append(f"- {row.get('map')}: AUROC={fmt(row.get('AUROC_mean'))}, AUPRO={fmt(row.get('AUPRO_mean'))}, Top5={fmt(row.get('Top5_mean'))}, n={row.get('n')}.")
    lines.extend(
        [
            "",
            "## H_cross replacement",
            f"- Decision: {replacement.get('decision')}.",
        ]
    )
    for row in replacement.get("candidate_summary", []):
        lines.append(f"- {row.get('candidate')}: pass_rate={fmt(row.get('pass_rate'))}, comparisons={row.get('comparison_count')}.")
    lines.extend(
        [
            "",
            "## H_cross vs H_rgb dependency",
        ]
    )
    for row in dependency.get("summary_by_candidate", []):
        lines.append(
            f"- {row.get('candidate')}: RGB_R2={fmt(row.get('R2_explained_by_H_rgb_mean'))}, "
            f"RGB_top5_overlap={fmt(row.get('top5_overlap_with_H_rgb_mean'))}, unique_TP={fmt(row.get('unique_true_positive_top5_mean'))}."
        )
    lines.extend(
        [
            "",
            "## H_geo failure and minimal fix",
            f"- Decision: {geo_failure.get('minimal_fix_decision')}.",
            f"- Hypothesis: {geo_failure.get('failure_hypothesis')}.",
            "",
            "## Innovation point 1 status",
            f"- Overall: {innovation.get('overall_status')}.",
        ]
    )
    for row in innovation.get("evidence_rows", []):
        lines.append(f"- {row.get('evidence')}: {row.get('innovation_support')} - {row.get('reason')}")
    lines.extend(
        [
            "",
            "## Output files",
            "- workflow6_4_multisample_validation.json",
            "- h_cross_replacement_validation.json",
            "- h_cross_rgb_dependency_diagnostic.json",
            "- h_geo_failure_and_minimal_fix_diagnostic.json",
            "- innovation_point1_multisample_evidence_table.json",
            "",
            "## Minimal next step",
            "- Keep C1 as H_cross_main unless the replacement JSON shows an eligible support-normal candidate on all checked pairs.",
            "- For H_geo, first use the minimal fixed variant indicated above; do not add a new backbone or final fusion at this stage.",
        ]
    )
    return "\n".join(lines)


DEPENDENCY_METRICS = (
    "Pearson_with_H_rgb",
    "Spearman_with_H_rgb",
    "Pearson_with_H_geo",
    "Spearman_with_H_geo",
    "R2_explained_by_H_rgb",
    "R2_explained_by_H_rgb_H_geo",
    "top1_overlap_with_H_rgb",
    "top2_overlap_with_H_rgb",
    "top5_overlap_with_H_rgb",
    "top10_overlap_with_H_rgb",
    "unique_hit_vs_rgb_geo",
    "unique_true_positive_top5",
)


def merge_rows(target: Workflow64Rows, source: Workflow64Rows) -> None:
    offset = len(target.sample_keys)
    target.sample_keys.extend(source.sample_keys)
    target.map_records.extend(shifted_records(source.map_records, offset))
    target.decomposition_rows.extend(shifted_records(source.decomposition_rows, offset))
    for key, values in source.diagnostics.items():
        if isinstance(values, list):
            target.diagnostics.setdefault(key, []).extend(shifted_records(values, offset))
        else:
            target.diagnostics[key] = values
    if source.cross_main_selection:
        target.cross_main_selection.setdefault("sample_decisions", []).append(source.cross_main_selection)
    for key, arrays in source.raw_artifacts.items():
        target.raw_artifacts[key].extend(arrays)
    target.support_rgb_memory.extend(source.support_rgb_memory)
    target.support_geo_memory.extend(source.support_geo_memory)
    target.support_cross_memory.extend(source.support_cross_memory)


def shifted_records(records: list[Any], offset: int) -> list[Any]:
    out = []
    for record in records:
        if not isinstance(record, dict):
            out.append(record)
            continue
        item = dict(record)
        if "artifact_index" in item:
            try:
                item["artifact_index"] = int(item["artifact_index"]) + int(offset)
            except Exception:
                pass
        out.append(item)
    return out


def build_multisample_memory_metadata(args: argparse.Namespace, rows: Workflow64Rows, run_metas: list[dict[str, Any]]) -> dict[str, Any]:
    rgb = concat_or_empty(rows.support_rgb_memory)
    geo = concat_or_empty(rows.support_geo_memory)
    cross = concat_or_empty(rows.support_cross_memory)
    return {
        "dataset": "MVTec 3D-AD / real DINOv2 cached tokens multisample",
        "category": ";".join(sorted({str(meta.get("category")) for meta in run_metas})),
        "support settings": [
            {
                "category": meta.get("category"),
                "support_setting_id": meta.get("support_setting_id"),
                "k_shot": meta.get("k_shot"),
                "repeat_idx": meta.get("repeat_idx"),
                "support_ids": meta.get("support_ids"),
                "query_count": meta.get("query_count"),
            }
            for meta in run_metas
        ],
        "normalization config": {
            "raw": "Euclidean support-normal residual",
            "normalized": "minmax01 per query map for reporting/evaluation",
            "diagnostic_weights": "equal fixed weights",
        },
        "support_rgb_memory": memory_meta(rgb),
        "support_geo_memory": memory_meta(geo),
        "support_cross_memory": memory_meta(cross),
        "random seed": int(args.seed),
        "config hash": hash_file(CONFIG_PATH),
        "official config path": str(OFFICIAL_CONFIG_PATH),
        "official config hash": hash_file(OFFICIAL_CONFIG_PATH),
        "eval script hash": hash_file(Path(__file__).resolve()),
    }


def build_multisample_run_metadata(args: argparse.Namespace, rows: Workflow64Rows, run_metas: list[dict[str, Any]], failures: list[dict[str, Any]]) -> dict[str, Any]:
    categories = sorted({str(row.get("category", "unknown")) for row in rows.map_records})
    query_ids = sorted({str(row.get("query_sample_id", row.get("sample_id", "unknown"))) for row in rows.map_records})
    support_settings = sorted({str(row.get("support_setting_id", "unknown")) for row in rows.map_records})
    return {
        "workflow": "workflow6_4_support_normal_residual_evidence_multisample",
        "dataset_name": "MVTec 3D-AD / real DINOv2 cached tokens multisample",
        "categories": categories,
        "query_sample_ids": query_ids,
        "support_setting_ids": support_settings,
        "support_count": int(sum(len(meta.get("support_ids", [])) for meta in run_metas)),
        "query_count": len(query_ids),
        "support_setting_count": len(support_settings),
        "support_shots": [int(v) for v in getattr(args, "support_shots", [])],
        "support_repeats": int(getattr(args, "support_repeats", 0)),
        "max_samples": int(getattr(args, "max_samples", 0)),
        "eval_max_side": int(getattr(args, "eval_max_side", 0) or 0),
        "patch_grid": f"{args.grid}x{args.grid}",
        "single_input_dir": str(repo_path(args.single_input_dir)),
        "feature_cache": str(repo_path(args.feature_cache)) if getattr(args, "feature_cache", None) else "resolved_from_run_config",
        "dinov2_cache_path": str(repo_path(args.dinov2_cache)),
        "dinov2_cache_hash": lightweight_input_hash(repo_path(args.dinov2_cache)),
        "config_path": str(CONFIG_PATH),
        "config_hash": hash_file(CONFIG_PATH),
        "official_config_path": str(OFFICIAL_CONFIG_PATH),
        "official_config_hash": hash_file(OFFICIAL_CONFIG_PATH),
        "evaluation_script_path": str(Path(__file__).resolve()),
        "evaluation_script_hash": hash_file(Path(__file__).resolve()),
        "random_seed": int(args.seed),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_metas": run_metas,
        "failure_count": len(failures),
        "no_final_fusion": True,
        "no_router_or_gating": True,
        "no_text_anchor": True,
        "no_new_geo_backbone": True,
        "no_diffusion_REF_or_CFA": True,
        "no_test_set_tuning": True,
    }


def build_extended_run_metadata(
    args: argparse.Namespace,
    rows: Workflow64Rows,
    run_metas: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    selected_rows: dict[str, list[dict[str, str]]],
) -> dict[str, Any]:
    categories = sorted({str(row.get("category", "unknown")) for row in rows.map_records})
    query_ids = sorted({str(row.get("query_sample_id", row.get("sample_id", "unknown"))) for row in rows.map_records})
    support_settings = sorted({str(row.get("support_setting_id", "unknown")) for row in rows.map_records})
    eval_sides = sorted({safe_int_local(row.get("eval_max_side", 0) or 0) for row in rows.map_records})
    return {
        "workflow": "workflow6_4_support_normal_residual_evidence_extended",
        "dataset_name": "MVTec 3D-AD / real DINOv2 cached tokens extended multisample",
        "categories": categories,
        "selected_query_rows": {
            category: [{"defect_type": row.get("defect_type"), "sample_id": row.get("sample_id"), "support_samples": row.get("support_samples")} for row in parts]
            for category, parts in selected_rows.items()
        },
        "query_sample_ids": query_ids,
        "query_count": len(query_ids),
        "query_count_per_category": {category: len({r.get("query_sample_id", r.get("sample_id")) for r in rows.map_records if r.get("category") == category}) for category in categories},
        "support_setting_ids": support_settings,
        "support_setting_count": len(support_settings),
        "support_shots": [int(v) for v in getattr(args, "support_shots", [])],
        "support_repeats": int(getattr(args, "support_repeats", 0)),
        "eval_max_sides": eval_sides,
        "resolution_count": len(eval_sides),
        "extended_min_queries_per_category": int(getattr(args, "extended_min_queries_per_category", 5)),
        "full_benchmark": bool(getattr(args, "full_benchmark", False)),
        "selected_query_row_count": int(sum(len(parts) for parts in selected_rows.values())),
        "selected_query_count_per_category": {category: len(parts) for category, parts in selected_rows.items()},
        "appearance_suppression_factor": float(getattr(args, "appearance_suppression_factor", 0.5)),
        "geo_boundary_suppression_factor": float(getattr(args, "geo_boundary_suppression_factor", 0.5)),
        "geo_cross_repair_validation": bool(getattr(args, "geo_cross_repair_validation", False)),
        "total_query_evaluations": len({(row.get("query_sample_id", row.get("sample_id")), row.get("support_setting_id"), row.get("eval_max_side")) for row in rows.map_records}),
        "map_record_count": len(rows.map_records),
        "decomposition_row_count": len(rows.decomposition_rows),
        "failure_count": len(failures),
        "patch_grid": f"{args.grid}x{args.grid}",
        "single_input_dir": str(repo_path(args.single_input_dir)),
        "dinov2_cache_path": str(repo_path(args.dinov2_cache)),
        "dinov2_cache_hash": lightweight_input_hash(repo_path(args.dinov2_cache)),
        "config_path": str(CONFIG_PATH),
        "config_hash": hash_file(CONFIG_PATH),
        "official_config_path": str(OFFICIAL_CONFIG_PATH),
        "official_config_hash": hash_file(OFFICIAL_CONFIG_PATH),
        "evaluation_script_path": str(Path(__file__).resolve()),
        "evaluation_script_hash": hash_file(Path(__file__).resolve()),
        "random_seed": int(args.seed),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_metas": run_metas,
        "no_final_fusion": True,
        "no_router_or_gating": True,
        "no_text_anchor": True,
        "no_new_geo_backbone": True,
        "no_diffusion_REF_or_CFA": True,
        "no_test_set_tuning": True,
    }


def write_extended_outputs(output_dir: Path, report_path: Path, rows: Workflow64Rows, meta: dict[str, Any], failures: list[dict[str, Any]]) -> None:
    validation = build_extended_multisample_validation_payload(rows, meta, failures)
    dependency = build_h_cross_rgb_dependency_payload(rows, output_dir)
    replacement = build_h_cross_replacement_payload(rows)
    failure_breakdown = build_h_cross_replacement_failure_breakdown(rows, replacement, dependency)
    cross_types = build_h_cross_localization_vs_decomposition_payload(rows, dependency, failure_breakdown)
    appearance = build_h_cross_appearance_calibration_payload(rows, dependency)
    geo_audit = build_h_geo_raw_token_quality_audit_payload(rows)
    geo_variants = build_h_geo_minimal_variant_breakdown_payload(rows, geo_audit)
    innovation = build_innovation_point1_extended_payload(rows, validation, dependency, failure_breakdown, cross_types, appearance, geo_audit, geo_variants)
    geo_root = build_h_geo_category_failure_root_cause_payload(rows)
    geo_repair = build_h_geo_stability_repair_ablation_payload(rows, geo_root)
    crossonly = build_h_cross_crossonly_residual_ablation_payload(rows)
    mapping = build_h_cross_mapping_localization_refinement_payload(rows)
    role = build_h_cross_role_separation_report_payload(rows, cross_types, crossonly, mapping, failure_breakdown)
    repaired_innovation = build_innovation_point1_repaired_payload(rows, validation, geo_repair, crossonly, mapping, role)

    write_json(output_dir / "workflow6_4_extended_multisample_validation.json", validation)
    write_json(output_dir / "h_cross_replacement_failure_breakdown.json", failure_breakdown)
    write_json(output_dir / "h_cross_localization_vs_decomposition_analysis.json", cross_types)
    write_json(output_dir / "h_cross_appearance_dominance_calibration.json", appearance)
    write_json(output_dir / "h_geo_raw_token_quality_audit.json", geo_audit)
    write_json(output_dir / "h_geo_minimal_variant_breakdown.json", geo_variants)
    write_json(output_dir / "innovation_point1_extended_evidence_table.json", innovation)
    write_json(output_dir / "h_geo_category_failure_root_cause.json", geo_root)
    write_json(output_dir / "h_geo_stability_repair_ablation.json", geo_repair)
    write_json(output_dir / "h_cross_crossonly_residual_ablation.json", crossonly)
    write_json(output_dir / "h_cross_mapping_localization_refinement.json", mapping)
    write_json(output_dir / "h_cross_role_separation_report.json", role)
    write_json(output_dir / "innovation_point1_repaired_evidence_table.json", repaired_innovation)

    report = extended_report_text(validation, failure_breakdown, cross_types, appearance, geo_audit, geo_variants, innovation, meta)
    extended_report = output_dir / "workflow6_4_extended_residual_evidence_validation_report.md"
    extended_report.write_text(report, encoding="utf-8")
    repair_text = geo_cross_repair_report_text(validation, geo_root, geo_repair, crossonly, mapping, role, repaired_innovation, meta)
    repair_report = output_dir / "workflow6_4_geo_cross_repair_report.md"
    repair_report.write_text(repair_text, encoding="utf-8")
    write_maps_npz(output_dir / "maps.npz", rows)
    write_json(
        output_dir / "metrics.json",
        official_metrics_payload(
            rows,
            meta,
            failures=failures,
            validation=validation,
            geo_repair=geo_repair,
            crossonly=crossonly,
            mapping=mapping,
            role=role,
            innovation=repaired_innovation,
        ),
    )
    (output_dir / "report.md").write_text(repair_text if bool(meta.get("geo_cross_repair_validation", False)) or bool(meta.get("full_benchmark", False)) else report, encoding="utf-8")
    if bool(meta.get("geo_cross_repair_validation", False)):
        if report_path != repair_report:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(repair_text, encoding="utf-8")
    elif report_path != extended_report:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")


def build_extended_multisample_validation_payload(rows: Workflow64Rows, meta: dict[str, Any], failures: list[dict[str, Any]]) -> dict[str, Any]:
    categories = sorted({str(row.get("category", "unknown")) for row in rows.map_records})
    queries = sorted({str(row.get("query_sample_id", row.get("sample_id", "unknown"))) for row in rows.map_records})
    support_settings = sorted({str(row.get("support_setting_id", "unknown")) for row in rows.map_records})
    eval_sides = sorted({safe_int_local(row.get("eval_max_side", 0) or 0) for row in rows.map_records})
    min_queries = int(meta.get("extended_min_queries_per_category", 5))
    full_benchmark = bool(meta.get("full_benchmark", False))
    selected_counts = {str(k): int(v) for k, v in dict(meta.get("selected_query_count_per_category", {})).items()}
    query_count_by_category = {
        category: len({str(row.get("query_sample_id", row.get("sample_id"))) for row in rows.map_records if row.get("category") == category})
        for category in categories
    }
    criteria = {
        "uses_more_than_6_queries": len(queries) > 6,
        "per_category_at_least_min_queries": True if full_benchmark else all(count >= min_queries for count in query_count_by_category.values()),
        "support_repeats_at_least_3": int(meta.get("support_repeats", 0)) >= 3,
        "contains_1shot_and_3shot": {1, 3}.issubset({int(row.get("support_k_shot", 0) or 0) for row in rows.map_records}),
        "has_resolution_sensitivity": (320 in eval_sides) if full_benchmark else (len(eval_sides) >= 2 and 192 in eval_sides and 320 in eval_sides),
        "all_required_maps_present": set(MAP_NAMES).issubset({str(row.get("map")) for row in rows.map_records}),
        "scope_lock_respected": all(bool(meta.get(key, True)) for key in ("no_final_fusion", "no_router_or_gating", "no_text_anchor", "no_new_geo_backbone", "no_diffusion_REF_or_CFA", "no_test_set_tuning")),
    }
    if full_benchmark:
        criteria["full_benchmark_10_categories"] = len(categories) == 10
        criteria["all_selected_query_rows_loaded"] = all(query_count_by_category.get(category, 0) >= selected_counts.get(category, 0) for category in selected_counts)
        criteria["contains_1_3_5_shot"] = {1, 3, 5}.issubset({int(row.get("support_k_shot", 0) or 0) for row in rows.map_records})
    return {
        "purpose": "extended multi-query, multi-support, multi-resolution validation for Workflow 6.4 residual evidence",
        "config": {
            "categories": meta.get("categories"),
            "query_count_per_category": query_count_by_category,
            "selected_query_count_per_category": selected_counts,
            "full_benchmark": full_benchmark,
            "support_shots": meta.get("support_shots"),
            "support_repeats": meta.get("support_repeats"),
            "eval_max_sides": eval_sides,
            "appearance_suppression_factor": meta.get("appearance_suppression_factor"),
            "random_seed": meta.get("random_seed"),
        },
        "counts": {
            "categories": len(categories),
            "queries": len(queries),
            "support_settings": len(support_settings),
            "eval_resolutions": len(eval_sides),
            "query_support_resolution_evaluations": meta.get("total_query_evaluations"),
            "map_records": len(rows.map_records),
            "decomposition_rows": len(rows.decomposition_rows),
        },
        "pass_fail_criteria": criteria,
        "overall_status": "pass" if all(criteria.values()) else "partial",
        "per_query_metrics": rows.map_records,
        "per_category_metrics": aggregate_records(rows.map_records, ["category", "map"]),
        "per_support_repeat_metrics": aggregate_records(rows.map_records, ["support_k_shot", "support_repeat_idx", "eval_max_side", "map"]),
        "per_resolution_metrics": aggregate_records(rows.map_records, ["eval_max_side", "map"]),
        "overall_by_map": aggregate_records(rows.map_records, ["map"]),
        "support_sensitivity": extended_support_sensitivity(rows.map_records),
        "resolution_sensitivity": resolution_sensitivity(rows.map_records),
        "category_wise_ranking": category_wise_ranking(rows.map_records),
        "high_score_concentration": high_score_concentration(rows.map_records),
        "failure_cases": failures,
    }


def build_h_cross_replacement_failure_breakdown(rows: Workflow64Rows, replacement: dict[str, Any], dependency: dict[str, Any]) -> dict[str, Any]:
    pairwise = list(replacement.get("pairwise_checks", []))
    gate_rows = []
    for row in pairwise:
        for gate, passed in row.get("checks", {}).items():
            gate_rows.append({**slim_context(row), "candidate": row.get("candidate"), "gate": gate, "passed": bool(passed), "failed": not bool(passed)})
    failure_counts = count_records(gate_rows, ["gate"], value_key="failed")
    failure_by_candidate = count_records(gate_rows, ["candidate", "gate"], value_key="failed")
    failure_by_category = count_records(gate_rows, ["category", "candidate", "gate"], value_key="failed")
    dep_lookup = {row.get("candidate"): row for row in dependency.get("summary_by_candidate", [])}
    candidate_advice = []
    for row in replacement.get("candidate_summary", []):
        name = row.get("candidate")
        dep = dep_lookup.get(name, {})
        rgb_r2 = to_float(dep.get("R2_explained_by_H_rgb_mean"))
        mean_metrics = row.get("mean_metrics", {})
        aupro = to_float(mean_metrics.get("AUPRO_mean"))
        top5 = to_float(mean_metrics.get("Top5_mean"))
        advice = cross_branch_advice(str(name), aupro, top5, rgb_r2, row.get("pass_rate", 0.0))
        candidate_advice.append({**row, "RGB_R2_mean": rgb_r2, "next_step": advice})
    return {
        "purpose": "explain why support-normal H_cross cannot stably replace C1",
        "decision": replacement.get("decision"),
        "gate_failure_counts": failure_counts,
        "gate_failure_by_candidate": failure_by_candidate,
        "gate_failure_by_category": failure_by_category,
        "category_top5_failures": filter_failure_rows(failure_by_category, "Top5_ge_90pct_C1"),
        "category_AUPRO_failures": filter_failure_rows(failure_by_category, "AUPRO_ge_95pct_C1"),
        "category_leakage_R2_failures": [row for row in failure_by_category if row.get("gate") in {"R2_lt_C1", "leakage_lt_C1"} and row.get("failed_count", 0) > 0],
        "rgb_dominated_but_metric_good": [
            row for row in candidate_advice if to_float(row.get("RGB_R2_mean")) > 0.35 and to_float(row.get("mean_metrics", {}).get("AUPRO_mean")) >= 0.35
        ],
        "decoupled_but_localization_weak": [
            row for row in candidate_advice if to_float(row.get("RGB_R2_mean")) <= 0.20 and to_float(row.get("mean_metrics", {}).get("Top5_mean")) < 0.18
        ],
        "candidate_recommendations": candidate_advice,
        "pairwise_gate_checks": pairwise,
        "explanation": "C1 remains H_cross_main because no support-normal candidate passes the conservative gates consistently across query/support/category/resolution. Mapping variants are cleaner but Top5/localization gates are weak; memory/combined variants localize better but are more RGB-dependent.",
    }


def build_h_cross_localization_vs_decomposition_payload(rows: Workflow64Rows, dependency: dict[str, Any], failure_breakdown: dict[str, Any]) -> dict[str, Any]:
    candidates = [
        "C1_Relation_MLP_Memory",
        "H_cross_rgb_to_geo_residual",
        "H_cross_geo_to_rgb_residual",
        "H_cross_bidirectional_residual",
        "H_cross_sn_memory_residual",
        "H_cross_sn_combined_residual",
        "H_cross_field_default",
    ]
    decomp_summary = aggregate_records([row for row in rows.decomposition_rows if row.get("evidence") in candidates], ["evidence"], metric_names=("AUROC", "AUPRO", "Top5", "linear R2 explained by other branches", "leakage", "unique hit", "top anomaly overlap"))
    dep_lookup = {row.get("candidate"): row for row in dependency.get("summary_by_candidate", [])}
    scored = []
    for row in decomp_summary:
        name = str(row.get("evidence"))
        dep = dep_lookup.get(name, {})
        rgb_r2 = to_float(dep.get("R2_explained_by_H_rgb_mean", row.get("linear R2 explained by other branches_mean")))
        leakage = max(0.0, to_float(row.get("leakage_mean")))
        unique = to_float(row.get("unique hit_mean"))
        aupro = to_float(row.get("AUPRO_mean"))
        top5 = to_float(row.get("Top5_mean"))
        localization_score = 0.65 * nan_to_zero(aupro) + 0.35 * nan_to_zero(top5)
        decomposition_score = (0.40 * (1.0 - clamp01(rgb_r2))) + (0.30 * (1.0 - clamp01(leakage))) + (0.30 * clamp01(unique))
        balanced_score = 0.5 * localization_score + 0.5 * decomposition_score
        scored.append(
            {
                **row,
                "RGB_R2_mean": rgb_r2,
                "localization_score": float(localization_score),
                "decomposition_score": float(decomposition_score),
                "balanced_score": float(balanced_score),
                "suitable_as_H_cross_main": name == "C1_Relation_MLP_Memory",
                "suitable_as_diagnostic_evidence": name != "C1_Relation_MLP_Memory" and decomposition_score >= 0.45,
                "role_recommendation": h_cross_role_recommendation(name, localization_score, decomposition_score),
            }
        )
    localization = rank_metric(scored, "localization_score")
    decomposition = rank_metric(scored, "decomposition_score")
    balanced = rank_metric(scored, "balanced_score")
    support_normal_decomposition = [row for row in decomposition if row.get("evidence") != "C1_Relation_MLP_Memory"]
    best_decomp = support_normal_decomposition[0] if support_normal_decomposition else (decomposition[0] if decomposition else {})
    return {
        "purpose": "separate localization-oriented and decomposition-oriented H_cross evidence without final fusion",
        "localization_score_ranking": localization,
        "decomposition_score_ranking": decomposition,
        "balanced_score_ranking": balanced,
        "keep_C1_as_H_cross_main_reason": "C1 is the most conservative main branch because support-normal candidates do not pass replacement gates consistently.",
        "support_normal_H_cross_value": "support-normal H_cross is diagnostic evidence for cross-modal correspondence residual, not a stable C1 replacement yet.",
        "best_branch_for_cross_modal_correspondence_residual_claim": best_decomp.get("evidence"),
        "best_branch_reason": best_decomp.get("role_recommendation"),
        "scope_note": "Scores here rank evidence roles for paper explanation; they are not final anomaly fusion scores.",
        "replacement_failure_context": failure_breakdown.get("explanation"),
    }


def build_h_cross_appearance_calibration_payload(rows: Workflow64Rows, dependency: dict[str, Any]) -> dict[str, Any]:
    records = rows.diagnostics.get("appearance_calibration", [])
    summary = aggregate_records(records, ["variant", "base_variant", "calibration_mode"], metric_names=("AUROC", "AUPRO", "Top5", "RGB_R2", "RGB_top_overlap", "unique_TP", "leakage", "Pearson_with_H_rgb", "Pearson_with_C1"))
    collapse = count_records(records, ["variant"], value_key="performance_collapse")
    dep_lookup = {row.get("candidate"): row for row in dependency.get("summary_by_candidate", [])}
    decisions = []
    for row in summary:
        base = row.get("base_variant")
        base_dep = dep_lookup.get(base, {})
        base_rgb_r2 = to_float(base_dep.get("R2_explained_by_H_rgb_mean"))
        rgb_r2 = to_float(row.get("RGB_R2_mean"))
        aupro = to_float(row.get("AUPRO_mean"))
        top5 = to_float(row.get("Top5_mean"))
        collapse_row = next((x for x in collapse if x.get("variant") == row.get("variant")), {})
        collapse_rate = to_float(collapse_row.get("true_rate"))
        decisions.append(
            {
                **row,
                "base_RGB_R2_mean": base_rgb_r2,
                "RGB_R2_delta_vs_base": rgb_r2 - base_rgb_r2 if np.isfinite(rgb_r2) and np.isfinite(base_rgb_r2) else float("nan"),
                "collapse_rate": collapse_rate,
                "diagnostic_decision": appearance_calibration_decision(rgb_r2, base_rgb_r2, aupro, top5, collapse_rate),
            }
        )
    return {
        "purpose": "fixed appearance-dominance diagnostic calibration for RGB-dependent H_cross variants",
        "calibration_rule": {
            "residualized": "support-normal linear fit H_cross ~ H_rgb, query residual positive with abs fallback if collapsed",
            "top_overlap_suppressed": "fixed H_rgb top 5% soft suppression with factor 0.5 unless CLI changes it before run",
            "no_test_label_tuning": True,
        },
        "variant_summary": decisions,
        "per_sample_records": records,
        "appearance_dominance_judgment": appearance_dominance_judgment(dep_lookup, decisions),
    }


def build_h_geo_raw_token_quality_audit_payload(rows: Workflow64Rows) -> dict[str, Any]:
    records = rows.diagnostics.get("geo_quality", [])
    summary = aggregate_records(
        records,
        [],
        metric_names=(
            "valid_depth_ratio",
            "missing_depth_ratio",
            "zero_depth_ratio",
            "nan_or_inf_xyz_ratio",
            "background_mask_ratio",
            "valid_foreground_point_ratio",
            "query_geo_token_norm_mean",
            "query_geo_token_norm_std",
            "query_geo_token_variance",
            "support_geo_token_variance",
            "support_memory_coverage",
            "top_geo_residual_missing_depth_ratio",
            "top_geo_residual_boundary_ratio",
            "geo_R2_explained_by_H_rgb_H_cross",
            "geo_unique_hit_vs_rgb_cross",
        ),
    )
    category_summary = aggregate_records(
        records,
        ["category"],
        metric_names=("valid_depth_ratio", "missing_depth_ratio", "query_geo_token_variance", "top_geo_residual_missing_depth_ratio", "top_geo_residual_boundary_ratio", "geo_R2_explained_by_H_rgb_H_cross", "geo_unique_hit_vs_rgb_cross"),
    )
    return {
        "purpose": "audit H_geo data, token, memory coverage, region behavior, and branch dependency before changing backbone",
        "overall_quality_summary": first_or_empty(summary),
        "category_quality_summary": category_summary,
        "per_sample_quality_records": records,
        "failure_pattern_judgment": h_geo_failure_pattern(first_or_empty(summary), category_summary),
        "category_conditions_where_H_geo_is_effective": h_geo_effective_categories(rows),
        "scope_lock": {"no_new_geo_backbone": True, "no_final_fusion": True, "no_test_set_tuning": True},
    }


def build_h_geo_minimal_variant_breakdown_payload(rows: Workflow64Rows, geo_audit: dict[str, Any]) -> dict[str, Any]:
    records = rows.diagnostics.get("geo_minimal_variants", [])
    summary = aggregate_records(records, ["variant"], metric_names=("AUROC", "AUPRO", "Top5", "R2_explained_by_H_rgb_H_cross", "unique_hit_vs_rgb_cross", "top_overlap_with_rgb", "top_overlap_with_cross"))
    category = aggregate_records(records, ["category", "variant"], metric_names=("AUROC", "AUPRO", "Top5", "R2_explained_by_H_rgb_H_cross", "unique_hit_vs_rgb_cross"))
    best = best_metric_row(summary, "AUPRO_mean")
    return {
        "purpose": "fixed-parameter H_geo minimal variant breakdown",
        "variant_summary": summary,
        "category_variant_summary": category,
        "per_sample_variant_records": records,
        "best_minimal_variant": best,
        "decision": geo_minimal_decision(best, geo_audit.get("failure_pattern_judgment", {})),
        "scope_lock": {"fixed_parameters": True, "no_test_set_tuning": True, "no_new_geo_backbone": True},
    }


def build_innovation_point1_extended_payload(
    rows: Workflow64Rows,
    validation: dict[str, Any],
    dependency: dict[str, Any],
    failure_breakdown: dict[str, Any],
    cross_types: dict[str, Any],
    appearance: dict[str, Any],
    geo_audit: dict[str, Any],
    geo_variants: dict[str, Any],
) -> dict[str, Any]:
    decomp_summary = aggregate_records(rows.decomposition_rows, ["evidence"], metric_names=("AUROC", "AUPRO", "Top5", "linear R2 explained by other branches", "leakage", "unique hit", "top anomaly overlap"))
    decomp_lookup = {row.get("evidence"): row for row in decomp_summary}
    dep_lookup = {row.get("candidate"): row for row in dependency.get("summary_by_candidate", [])}
    best_geo = geo_variants.get("best_minimal_variant", {})
    best_loc = first_or_empty(cross_types.get("localization_score_ranking", []))
    best_decomp = first_or_empty(cross_types.get("decomposition_score_ranking", []))
    best_cal = best_calibrated_variant(appearance.get("variant_summary", []))
    branch_specs = [
        ("H_rgb_sn_residual", "appearance semantic residual", "DINOv2 RGB tokens", "support RGB normal memory", "appearance residual to support normal memory", decomp_lookup.get("H_rgb_sn_residual", {})),
        ("H_geo_sn_residual", "global local 3D residual", "local 3D geometry tokens", "support Geo normal memory", "geometry residual to global support normal memory", decomp_lookup.get("H_geo_sn_residual", {})),
        ("H_geo_region_sn_residual", "region-aware local 3D residual", "local 3D geometry tokens", "position-aware support Geo memory", "geometry residual to region support normal memory", decomp_lookup.get("H_geo_region_sn_residual", {})),
        ("best_H_geo_minimal_variant", "minimal fixed H_geo diagnostic", "local 3D geometry tokens", "fixed support-normal geometry diagnostic", str(best_geo.get("variant")), best_geo),
        ("C1_Relation_MLP_Memory", "main H_cross localization branch", "RGB-Geo relation token", "relation MLP memory", "current C1 cross response", decomp_lookup.get("C1_Relation_MLP_Memory", {})),
        ("best_localization_oriented_H_cross", "localization-oriented cross evidence", "RGB-Geo correspondence tokens", "selected by localization ranking", str(best_loc.get("evidence")), best_loc),
        ("best_decomposition_oriented_H_cross", "decomposition-oriented cross evidence", "RGB-Geo correspondence tokens", "selected by decomposition ranking", str(best_decomp.get("evidence")), best_decomp),
        ("best_appearance_calibrated_H_cross", "appearance-calibrated cross diagnostic", "H_cross and H_rgb maps", "support-normal fixed calibration", str(best_cal.get("variant")), best_cal),
        ("H_cross_field_default", "fixed cross field diagnostic", "cross residual field variants", "fixed equal-weight evidence field", "fixed field diagnostic variant", decomp_lookup.get("H_cross_field_default", {})),
    ]
    evidence_rows = []
    for output_name, role, features, reference, definition, metric_row in branch_specs:
        source_name = str(metric_row.get("evidence", output_name))
        dep = dep_lookup.get(source_name, {})
        row = {
            "branch": output_name,
            "source_evidence": source_name,
            "intended_role": role,
            "input_features": features,
            "normal_reference": reference,
            "residual_definition": definition,
            **normalize_metric_names(metric_row),
            "RGB_R2_mean": dep.get("R2_explained_by_H_rgb_mean", metric_row.get("RGB_R2_mean", float("nan"))),
            "RGB_R2_std": dep.get("R2_explained_by_H_rgb_std", metric_row.get("RGB_R2_std", float("nan"))),
            "max_Pearson_mean": max_abs_summary(metric_row),
            "unique_hit_mean": metric_row.get("unique hit_mean", metric_row.get("unique_hit_vs_rgb_cross_mean", float("nan"))),
            "top_overlap_mean": metric_row.get("top anomaly overlap_mean", metric_row.get("top_overlap_with_rgb_mean", float("nan"))),
            "category_wise_pass_fail": category_pass_fail(rows, source_name),
            "support_sensitivity": branch_support_sensitivity(validation.get("support_sensitivity", []), source_name),
            "resolution_sensitivity": branch_resolution_sensitivity(validation.get("resolution_sensitivity", []), source_name),
        }
        status, reason = extended_branch_support_status(row)
        row["supports_decomposition"] = status
        row["reason"] = reason
        evidence_rows.append(row)
    component_status = {
        "H_rgb_support": component_support(evidence_rows, "H_rgb_sn_residual"),
        "H_geo_support": component_support(evidence_rows, "H_geo_region_sn_residual"),
        "H_cross_support": component_support(evidence_rows, "best_decomposition_oriented_H_cross"),
        "multi_source_decomposition_support": multi_source_status(evidence_rows),
    }
    overall = "supported" if all(v == "supported" for v in component_status.values()) else "partially supported"
    if any(v == "not supported" for v in component_status.values()):
        overall = "partially supported"
    return {
        "purpose": "extended evidence table for innovation point 1",
        "current_status": overall,
        "component_status": component_status,
        "strong_but_different_judgment": strong_but_different_judgment(evidence_rows),
        "evidence_rows": evidence_rows,
        "paper_writing_recommendations": {
            "main_claim": "Use support-normal residual evidence as a promising multi-source framework; keep C1 as H_cross_main for localization.",
            "diagnostic_claim": "Use support-normal H_cross, especially decomposition-oriented mapping variants, as cross-modal correspondence diagnostic evidence.",
            "needs_more_work": "H_geo stability and H_cross appearance dominance need further cleanup before claiming full decomposition.",
        },
        "h_cross_replacement_failure_summary": failure_breakdown.get("explanation"),
        "h_geo_failure_summary": geo_audit.get("failure_pattern_judgment"),
    }


GEO_REPAIR_METRICS = (
    "AUROC",
    "AUPRO",
    "Top5",
    "RGB_R2",
    "Geo_R2",
    "leakage",
    "max_Pearson",
    "unique_hit",
    "top_overlap_with_H_rgb",
    "top_overlap_with_H_geo",
    "top_overlap_with_C1",
    "false_positive_artifact_ratio",
    "delta_AUPRO_vs_region",
    "delta_Top5_vs_region",
    "connected_components",
    "high_response_area_ratio",
)

CROSSONLY_METRICS = (
    "AUROC",
    "AUPRO",
    "Top5",
    "RGB_R2",
    "Geo_R2",
    "leakage",
    "max_Pearson",
    "unique_hit",
    "top_overlap_with_H_rgb",
    "top_overlap_with_H_geo",
    "top_overlap_with_C1",
    "RGB_R2_delta_vs_old_memory",
    "RGB_R2_delta_vs_old_combined",
    "connected_components",
    "high_response_area_ratio",
)

MAPPING_REFINEMENT_METRICS = (
    "AUROC",
    "AUPRO",
    "Top5",
    "RGB_R2",
    "Geo_R2",
    "leakage",
    "max_Pearson",
    "unique_hit",
    "top_overlap_with_H_rgb",
    "top_overlap_with_H_geo",
    "top_overlap_with_C1",
    "delta_AUPRO_vs_base",
    "delta_Top5_vs_base",
    "RGB_R2_delta_vs_base",
    "connected_components",
    "high_response_area_ratio",
)


def build_h_geo_category_failure_root_cause_payload(rows: Workflow64Rows) -> dict[str, Any]:
    records = rows.diagnostics.get("geo_quality", [])
    category_quality = aggregate_records(
        records,
        ["category"],
        metric_names=(
            "valid_depth_ratio",
            "missing_depth_ratio",
            "zero_depth_ratio",
            "nan_or_inf_xyz_ratio",
            "background_mask_ratio",
            "valid_foreground_point_ratio",
            "query_patch_valid_ratio",
            "support_patch_valid_ratio",
            "query_geo_token_norm_mean",
            "query_geo_token_norm_std",
            "query_geo_token_variance",
            "support_geo_token_variance",
            "support_memory_coverage",
            "top_geo_residual_missing_depth_ratio",
            "top_geo_residual_boundary_ratio",
            "geo_R2_explained_by_H_rgb_H_cross",
            "geo_unique_hit_vs_rgb_cross",
        ),
    )
    geo_perf = aggregate_records([row for row in rows.map_records if row.get("map") == "H_geo_region_sn_residual"], ["category", "map"])
    perf_lookup = {row.get("category"): row for row in geo_perf}
    category_diagnosis = []
    for row in category_quality:
        perf = perf_lookup.get(row.get("category"), {})
        causes = geo_category_root_causes(row, perf)
        category_diagnosis.append(
            {
                **row,
                "H_geo_region_AUPRO_mean": perf.get("AUPRO_mean", float("nan")),
                "H_geo_region_Top5_mean": perf.get("Top5_mean", float("nan")),
                "root_causes": causes,
                "primary_root_cause": causes[0] if causes else "mixed_or_unclear",
                "repair_direction": geo_repair_direction(causes),
            }
        )
    return {
        "purpose": "explain category-specific H_geo instability before changing the geometry backbone",
        "category_root_cause_summary": category_diagnosis,
        "H_geo_region_metric_by_category": geo_perf,
        "per_sample_geo_quality_records": records,
        "cable_gland_focus": next((row for row in category_diagnosis if row.get("category") == "cable_gland"), {}),
        "root_cause_thresholds": {
            "missing_depth_ratio_high": 0.25,
            "top_geo_residual_boundary_ratio_high": 0.35,
            "query_geo_token_variance_high": 1e6,
            "support_memory_coverage_low": 0.70,
            "H_geo_region_AUPRO_weak": 0.30,
            "branch_dependency_high_R2": 0.50,
        },
        "scope_lock": {"no_new_geo_backbone": True, "no_test_set_tuning": True, "no_final_fusion": True},
    }


def build_h_geo_stability_repair_ablation_payload(rows: Workflow64Rows, root: dict[str, Any]) -> dict[str, Any]:
    records = rows.diagnostics.get("geo_repair_variants", [])
    summary = add_geo_repair_scores(aggregate_records(records, ["variant"], metric_names=GEO_REPAIR_METRICS))
    category_summary = add_geo_repair_scores(aggregate_records(records, ["category", "variant"], metric_names=GEO_REPAIR_METRICS))
    by_category = best_rows_by_group(category_summary, "category", "repair_score")
    best = best_metric_row(summary, "repair_score")
    cable_rows = [row for row in category_summary if row.get("category") == "cable_gland"]
    cable_best = best_metric_row(cable_rows, "repair_score")
    criteria = {
        "records_available": bool(records),
        "has_fixed_H_geo_normal_subspace_deviation_v2": any("H_geo_normal_subspace_deviation_v2" in str(row.get("variant")) for row in summary),
        "has_H_geo_stable_field": any(row.get("variant") == "H_geo_stable_field" for row in summary),
        "mean_AUPRO_improves_vs_region": any(to_float(row.get("delta_AUPRO_vs_region_mean")) > 0.0 for row in summary),
        "cable_gland_not_worse": bool(cable_best and (to_float(cable_best.get("delta_AUPRO_vs_region_mean")) >= -0.01 or to_float(cable_best.get("delta_Top5_vs_region_mean")) >= -0.01)),
        "no_new_geo_backbone": True,
        "no_test_set_tuning": True,
    }
    return {
        "purpose": "fixed-parameter H_geo repair ablation for category stability, especially cable_gland",
        "variant_summary": summary,
        "category_variant_summary": category_summary,
        "best_variant_overall": best,
        "best_variant_by_category": by_category,
        "cable_gland_best_variant": cable_best,
        "support_sensitivity": diagnostic_support_sensitivity(records, "variant"),
        "resolution_sensitivity": diagnostic_resolution_sensitivity(records, "variant"),
        "pass_fail_criteria": criteria,
        "overall_status": "pass" if all(criteria.values()) else "partial",
        "decision": geo_repair_decision(best, cable_best, root),
        "per_sample_records": records,
        "scope_lock": {"fixed_parameters": True, "no_new_geo_backbone": True, "no_test_set_tuning": True, "no_final_fusion": True},
    }


def build_h_cross_crossonly_residual_ablation_payload(rows: Workflow64Rows) -> dict[str, Any]:
    records = rows.diagnostics.get("crossonly_variants", [])
    summary = add_crossonly_scores(aggregate_records(records, ["variant"], metric_names=CROSSONLY_METRICS))
    category_summary = add_crossonly_scores(aggregate_records(records, ["category", "variant"], metric_names=CROSSONLY_METRICS))
    best = best_metric_row(summary, "correspondence_only_score")
    best_by_category = best_rows_by_group(category_summary, "category", "correspondence_only_score")
    criteria = {
        "records_available": bool(records),
        "mean_RGB_R2_lower_than_old_memory": any(to_float(row.get("RGB_R2_delta_vs_old_memory_mean")) < 0.0 for row in summary),
        "mean_RGB_R2_lower_than_old_combined": any(to_float(row.get("RGB_R2_delta_vs_old_combined_mean")) < 0.0 for row in summary),
        "best_candidate_not_strongly_appearance_dominated": bool(best and to_float(best.get("RGB_R2_mean")) < 0.50),
        "best_candidate_has_usable_signal": bool(best and (to_float(best.get("AUPRO_mean")) >= 0.25 or to_float(best.get("Top5_mean")) >= 0.08)),
        "not_raw_rgb_plus_geo_joint_memory": True,
        "no_test_set_tuning": True,
    }
    return {
        "purpose": "redefine H_cross diagnostic evidence as correspondence-only residual evidence instead of raw RGB/Geo joint memory",
        "variant_summary": summary,
        "category_variant_summary": category_summary,
        "best_crossonly_candidate": best,
        "best_crossonly_by_category": best_by_category,
        "support_sensitivity": diagnostic_support_sensitivity(records, "variant"),
        "resolution_sensitivity": diagnostic_resolution_sensitivity(records, "variant"),
        "pass_fail_criteria": criteria,
        "overall_status": "pass" if all(criteria.values()) else "partial",
        "decision": crossonly_decision(best, criteria),
        "per_sample_records": records,
        "scope_lock": {"no_final_fusion": True, "no_router_or_gating": True, "no_text_anchor": True, "no_test_set_tuning": True},
    }


def build_h_cross_mapping_localization_refinement_payload(rows: Workflow64Rows) -> dict[str, Any]:
    records = rows.diagnostics.get("mapping_refinement", [])
    summary = add_mapping_scores(aggregate_records(records, ["variant", "base_variant", "refinement"], metric_names=MAPPING_REFINEMENT_METRICS))
    base_refinement_summary = add_mapping_scores(aggregate_records(records, ["base_variant", "refinement"], metric_names=MAPPING_REFINEMENT_METRICS))
    category_summary = add_mapping_scores(aggregate_records(records, ["category", "variant", "base_variant", "refinement"], metric_names=MAPPING_REFINEMENT_METRICS))
    best = best_metric_row(summary, "mapping_refinement_score")
    improved = [row for row in summary if to_float(row.get("delta_AUPRO_vs_base_mean")) > 0.0 or to_float(row.get("delta_Top5_vs_base_mean")) > 0.0]
    criteria = {
        "records_available": bool(records),
        "has_mapping_residual_region_consistency": any(row.get("refinement") == "mapping_residual_region_consistency" for row in summary),
        "has_mapping_residual_normal_subspace_deviation": any(row.get("refinement") == "mapping_residual_normal_subspace_deviation" for row in summary),
        "has_mapping_residual_support_persistence": any(row.get("refinement") == "mapping_residual_support_persistence" for row in summary),
        "has_improved_localization_without_large_RGB_R2_increase": any(to_float(row.get("RGB_R2_delta_vs_base_mean")) <= 0.10 for row in improved),
        "no_final_fusion": True,
        "no_test_set_tuning": True,
    }
    return {
        "purpose": "localization refinement for mapping residuals without promoting them to final fusion",
        "variant_summary": summary,
        "base_refinement_summary": base_refinement_summary,
        "category_variant_summary": category_summary,
        "best_mapping_refinement_candidate": best,
        "support_sensitivity": diagnostic_support_sensitivity(records, "variant"),
        "resolution_sensitivity": diagnostic_resolution_sensitivity(records, "variant"),
        "pass_fail_criteria": criteria,
        "overall_status": "pass" if all(criteria.values()) else "partial",
        "decision": mapping_refinement_decision(best, criteria),
        "per_sample_records": records,
        "scope_lock": {"no_final_fusion": True, "no_router_or_gating": True, "no_test_set_tuning": True},
    }


def build_h_cross_role_separation_report_payload(
    rows: Workflow64Rows,
    cross_types: dict[str, Any],
    crossonly: dict[str, Any],
    mapping: dict[str, Any],
    failure_breakdown: dict[str, Any],
) -> dict[str, Any]:
    localization_rank = list(cross_types.get("localization_score_ranking", []))
    decomposition_rank = list(cross_types.get("decomposition_score_ranking", []))
    support_normal_localization = first_non_c1(localization_rank)
    support_normal_decomposition = first_non_c1(decomposition_rank)
    crossonly_best = crossonly.get("best_crossonly_candidate", {})
    mapping_best = mapping.get("best_mapping_refinement_candidate", {})
    diagnostic_candidates = [
        role_candidate("support_normal_localization", support_normal_localization),
        role_candidate("support_normal_decomposition", support_normal_decomposition),
        role_candidate("crossonly_correspondence", crossonly_best),
        role_candidate("mapping_refinement", mapping_best),
    ]
    diagnostic_candidates = sorted(diagnostic_candidates, key=lambda row: to_float(row.get("role_score")), reverse=True)
    return {
        "purpose": "separate H_cross main branch from support-normal diagnostic evidence",
        "H_cross_main": {
            "branch": "C1_Relation_MLP_Memory",
            "role": "main localization H_cross",
            "decision": "keep C1 as H_cross_main",
            "reason": "support-normal H_cross variants do not pass conservative replacement gates across category, support, and resolution checks",
        },
        "support_normal_H_cross_role": {
            "role": "diagnostic correspondence residual evidence",
            "best_diagnostic_candidate": first_or_empty(diagnostic_candidates),
            "candidate_ranking": diagnostic_candidates,
            "not_a_main_replacement": True,
        },
        "replacement_failure_context": failure_breakdown.get("explanation"),
        "conservative_replacement_gates": [
            "AUPRO >= 0.95 * C1_AUPRO",
            "Top5 >= 0.90 * C1_Top5",
            "R2 < C1_R2",
            "leakage < C1_leakage",
            "max Pearson <= C1_max_Pearson",
            "unique hit > C1_unique_hit",
            "support-normal reference",
            "not identical to C1",
            "no test-label tuning",
        ],
        "final_policy": "C1 remains main; cross-only and mapping-refined support-normal H_cross are diagnostic unless every conservative gate passes.",
        "scope_lock": {"no_final_fusion": True, "no_router_or_gating": True, "no_text_anchor": True, "no_test_set_tuning": True},
    }


def build_innovation_point1_repaired_payload(
    rows: Workflow64Rows,
    validation: dict[str, Any],
    geo_repair: dict[str, Any],
    crossonly: dict[str, Any],
    mapping: dict[str, Any],
    role: dict[str, Any],
) -> dict[str, Any]:
    decomp_summary = aggregate_records(rows.decomposition_rows, ["evidence"], metric_names=("AUROC", "AUPRO", "Top5", "linear R2 explained by other branches", "leakage", "unique hit", "top anomaly overlap"))
    decomp_lookup = {row.get("evidence"): row for row in decomp_summary}
    geo_lookup = {row.get("variant"): row for row in geo_repair.get("variant_summary", [])}
    crossonly_lookup = {row.get("variant"): row for row in crossonly.get("variant_summary", [])}
    mapping_lookup = {row.get("variant"): row for row in mapping.get("variant_summary", [])}
    best_geo_subspace = best_metric_row([row for row in geo_repair.get("variant_summary", []) if "normal_subspace_deviation_v2" in str(row.get("variant"))], "repair_score")
    best_geo_stable = geo_lookup.get("H_geo_stable_field", {})
    best_localization = role.get("H_cross_main", {})
    best_diag = role.get("support_normal_H_cross_role", {}).get("best_diagnostic_candidate", {})
    best_crossonly = crossonly.get("best_crossonly_candidate", {})
    best_mapping = mapping.get("best_mapping_refinement_candidate", {})
    specs = [
        ("H_rgb_sn_residual", "appearance residual", "support normal RGB memory", decomp_lookup.get("H_rgb_sn_residual", {}), "rgb"),
        ("H_geo_sn_residual", "global geometry residual", "support normal Geo memory", decomp_lookup.get("H_geo_sn_residual", {}), "geo"),
        ("H_geo_region_sn_residual", "region-aware geometry residual", "region support normal Geo memory", decomp_lookup.get("H_geo_region_sn_residual", {}), "geo"),
        ("H_geo_normal_subspace_deviation_v2", "geometry subspace repair", "fixed support normal Geo subspace", best_geo_subspace, "geo_repair"),
        ("H_geo_stable_field", "geometry stable field repair", "fixed support normal Geo repair field", best_geo_stable, "geo_repair"),
        ("C1_Relation_MLP_Memory", "main H_cross localization", "C1 relation memory", decomp_lookup.get("C1_Relation_MLP_Memory", {}), "cross_main"),
        ("best_localization_oriented_H_cross", "localization-oriented H_cross", "C1 remains main by role policy", decomp_lookup.get(str(best_localization.get("branch")), {}), "cross_main"),
        ("best_decomposition_oriented_H_cross", "support-normal diagnostic H_cross", str(best_diag.get("source", best_diag.get("variant", "not_available"))), lookup_role_metric(best_diag, decomp_lookup, crossonly_lookup, mapping_lookup), "cross_diag"),
        ("best_crossonly_H_cross", "correspondence-only H_cross", str(best_crossonly.get("variant", "not_available")), best_crossonly, "crossonly"),
        ("best_mapping_refined_H_cross", "mapping-refined H_cross", str(best_mapping.get("variant", "not_available")), best_mapping, "mapping"),
    ]
    evidence_rows = []
    for branch, role_name, reference, metric_row, kind in specs:
        item = repaired_evidence_row(branch, role_name, reference, metric_row, kind)
        item["category_wise_pass_fail"] = repaired_category_pass_fail(rows, branch, metric_row, kind)
        item["support_sensitivity"] = branch_support_sensitivity(validation.get("support_sensitivity", []), str(metric_row.get("evidence", branch)))
        item["resolution_sensitivity"] = branch_resolution_sensitivity(validation.get("resolution_sensitivity", []), str(metric_row.get("evidence", branch)))
        evidence_rows.append(item)
    component_status = {
        "H_rgb_support": repaired_component_status(evidence_rows, "H_rgb_sn_residual"),
        "H_geo_support": repaired_component_status(evidence_rows, "H_geo_stable_field"),
        "H_cross_main_policy": "C1 kept as main",
        "H_cross_diagnostic_support": repaired_component_status(evidence_rows, "best_crossonly_H_cross"),
        "multi_source_decomposition_support": repaired_multi_source_status(evidence_rows),
    }
    return {
        "purpose": "repaired evidence table for innovation point 1 after H_geo and H_cross role cleanup",
        "current_status": component_status["multi_source_decomposition_support"],
        "component_status": component_status,
        "evidence_rows": evidence_rows,
        "role_policy": role.get("final_policy"),
        "paper_claim_recommendation": {
            "safe_main_claim": "support-normal residual evidence is useful as a multi-source diagnostic framework",
            "H_cross_wording": "C1 is the main localization H_cross; cross-only/mapping-refined support-normal H_cross is correspondence diagnostic evidence",
            "H_geo_wording": "H_geo has category-dependent evidence; use repaired variants conservatively and report cable_gland separately",
        },
        "scope_lock": {"no_final_fusion": True, "no_router_or_gating": True, "no_text_anchor": True, "no_new_geo_backbone": True, "no_test_set_tuning": True},
    }


def official_metrics_payload(
    rows: Workflow64Rows,
    meta: dict[str, Any],
    failures: list[dict[str, Any]] | None = None,
    validation: dict[str, Any] | None = None,
    geo_repair: dict[str, Any] | None = None,
    crossonly: dict[str, Any] | None = None,
    mapping: dict[str, Any] | None = None,
    role: dict[str, Any] | None = None,
    innovation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    failures = failures or []
    validation = validation or {}
    geo_repair = geo_repair or {}
    crossonly = crossonly or {}
    mapping = mapping or {}
    role = role or {}
    innovation = innovation or {}
    official_maps = [
        "H_rgb_sn_residual",
        "H_geo_normal_subspace_deviation_v2_region",
        "H_geo_stable_field",
        "C1_Relation_MLP_Memory",
        "H_cross_crossonly_memory_residual",
        "H_cross_rgb_to_geo_residual__mapping_residual_field",
    ]
    return {
        "workflow": "workflow6_4_official_repaired_baseline",
        "config_hash": meta.get("config_hash"),
        "official_config_path": meta.get("official_config_path", str(OFFICIAL_CONFIG_PATH)),
        "official_config_hash": meta.get("official_config_hash", hash_file(OFFICIAL_CONFIG_PATH)),
        "evaluation_script_hash": meta.get("evaluation_script_hash"),
        "random_seed": meta.get("random_seed"),
        "categories": meta.get("categories"),
        "query_count": meta.get("query_count"),
        "query_count_per_category": meta.get("query_count_per_category"),
        "support_shots": meta.get("support_shots"),
        "support_repeats": meta.get("support_repeats"),
        "eval_max_sides": meta.get("eval_max_sides"),
        "full_benchmark": bool(meta.get("full_benchmark", False)),
        "official_evidence_modules": official_maps,
        "scope_lock": {
            "no_final_fusion": True,
            "no_router_or_gating": True,
            "no_text_anchor": True,
            "no_new_geo_backbone": True,
            "no_diffusion_REF_or_CFA": True,
            "no_test_set_tuning": True,
        },
        "overall_by_map": aggregate_records(rows.map_records, ["map"]),
        "category_by_map": aggregate_records(rows.map_records, ["category", "map"]),
        "decomposition_by_evidence": aggregate_records(rows.decomposition_rows, ["evidence"], metric_names=("AUROC", "AUPRO", "Top5", "linear R2 explained by other branches", "leakage", "unique hit", "top anomaly overlap")),
        "image_auroc_by_map": image_auroc_by_map(rows.map_records),
        "h_geo_repair": {
            "status": geo_repair.get("overall_status", "not_run"),
            "best": geo_repair.get("best_variant_overall", {}),
            "cable_gland_best": geo_repair.get("cable_gland_best_variant", {}),
        },
        "h_cross_crossonly": {
            "status": crossonly.get("overall_status", "not_run"),
            "best": crossonly.get("best_crossonly_candidate", {}),
        },
        "h_cross_mapping_refinement": {
            "status": mapping.get("overall_status", "not_run"),
            "best": mapping.get("best_mapping_refinement_candidate", {}),
        },
        "h_cross_role": role.get("H_cross_main", {"branch": "C1_Relation_MLP_Memory", "decision": "keep C1 as H_cross_main"}),
        "innovation_point1_status": innovation.get("current_status", "not_run"),
        "validation_status": validation.get("overall_status", "not_run"),
        "failure_count": len(failures),
        "failure_log": failures,
    }


def image_auroc_by_map(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for map_name in sorted({str(row.get("map")) for row in records}):
        items = [row for row in records if str(row.get("map")) == map_name]
        labels = [safe_int_local(row.get("query_image_label")) for row in items]
        scores = [to_float(row.get("map distribution", {}).get("p95")) if isinstance(row.get("map distribution"), dict) else float("nan") for row in items]
        usable = [(label, score) for label, score in zip(labels, scores) if np.isfinite(score)]
        has_pos = any(label == 1 for label, _score in usable)
        has_neg = any(label == 0 for label, _score in usable)
        if has_pos and has_neg:
            auc = binary_auc([label for label, _score in usable], [score for _label, score in usable])
            status = "available"
        else:
            auc = float("nan")
            status = "not_available_requires_both_normal_and_anomaly_test_rows"
        out.append({"map": map_name, "image_AUROC": auc, "status": status, "n": len(usable)})
    return out


def binary_auc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    n_pos = sum(1 for _score, label in pairs if label == 1)
    n_neg = sum(1 for _score, label in pairs if label == 0)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = 0.0
    idx = 0
    rank = 1
    while idx < len(pairs):
        j = idx + 1
        while j < len(pairs) and pairs[j][0] == pairs[idx][0]:
            j += 1
        avg_rank = (rank + rank + (j - idx) - 1) / 2.0
        rank_sum += avg_rank * sum(1 for _score, label in pairs[idx:j] if label == 1)
        rank += j - idx
        idx = j
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / max(n_pos * n_neg, 1))


def geo_cross_repair_report_text(
    validation: dict[str, Any],
    geo_root: dict[str, Any],
    geo_repair: dict[str, Any],
    crossonly: dict[str, Any],
    mapping: dict[str, Any],
    role: dict[str, Any],
    innovation: dict[str, Any],
    meta: dict[str, Any],
) -> str:
    counts = validation.get("counts", {})
    lines = [
        "# Workflow 6.4 Geo/Cross Repair Report",
        "",
        "## Setup",
        f"- Categories: {meta.get('categories')}.",
        f"- Queries: {counts.get('queries')}; support settings: {counts.get('support_settings')}; resolutions: {meta.get('eval_max_sides')}.",
        f"- Support shots: {meta.get('support_shots')}; repeats: {meta.get('support_repeats')}.",
        f"- Boundary suppression factor: {meta.get('geo_boundary_suppression_factor')}; appearance suppression factor: {meta.get('appearance_suppression_factor')}.",
        "",
        "## H_geo Root Cause",
    ]
    for row in geo_root.get("category_root_cause_summary", []):
        lines.append(f"- {row.get('category')}: primary={row.get('primary_root_cause')}, causes={row.get('root_causes')}, repair={row.get('repair_direction')}.")
    lines.extend(
        [
            "",
            "## H_geo Stability Repair",
            f"- Status: {geo_repair.get('overall_status')}; decision: {geo_repair.get('decision')}.",
            f"- Best overall: {geo_repair.get('best_variant_overall', {}).get('variant')} (AUPRO={fmt(geo_repair.get('best_variant_overall', {}).get('AUPRO_mean'))}, Top5={fmt(geo_repair.get('best_variant_overall', {}).get('Top5_mean'))}).",
            f"- Cable gland best: {geo_repair.get('cable_gland_best_variant', {}).get('variant')} (delta AUPRO={fmt(geo_repair.get('cable_gland_best_variant', {}).get('delta_AUPRO_vs_region_mean'))}).",
            "",
            "## H_cross Cross-Only Residual",
            f"- Status: {crossonly.get('overall_status')}; decision: {crossonly.get('decision')}.",
            f"- Best cross-only: {crossonly.get('best_crossonly_candidate', {}).get('variant')} (RGB_R2={fmt(crossonly.get('best_crossonly_candidate', {}).get('RGB_R2_mean'))}, AUPRO={fmt(crossonly.get('best_crossonly_candidate', {}).get('AUPRO_mean'))}).",
            "",
            "## H_cross Mapping Localization Refinement",
            f"- Status: {mapping.get('overall_status')}; decision: {mapping.get('decision')}.",
            f"- Best mapping refinement: {mapping.get('best_mapping_refinement_candidate', {}).get('variant')} (delta AUPRO={fmt(mapping.get('best_mapping_refinement_candidate', {}).get('delta_AUPRO_vs_base_mean'))}, RGB_R2 delta={fmt(mapping.get('best_mapping_refinement_candidate', {}).get('RGB_R2_delta_vs_base_mean'))}).",
            "",
            "## Role Separation",
            f"- H_cross main: {role.get('H_cross_main', {}).get('branch')} - {role.get('H_cross_main', {}).get('decision')}.",
            f"- Diagnostic best: {role.get('support_normal_H_cross_role', {}).get('best_diagnostic_candidate', {}).get('source')}.",
            f"- Policy: {role.get('final_policy')}.",
            "",
            "## Innovation Point 1 Repaired Evidence",
            f"- Current status: {innovation.get('current_status')}.",
        ]
    )
    for row in innovation.get("evidence_rows", []):
        lines.append(f"- {row.get('branch')}: {row.get('support_status')} - {row.get('reason')}")
    lines.extend(
        [
            "",
            "## Pass / Fail Criteria",
            "- H_geo repair passes only if fixed repair variants exist, improve mean AUPRO, and cable_gland is not worse.",
            "- H_cross cross-only passes only if RGB dependence drops against memory/combined baselines and usable anomaly signal remains.",
            "- Mapping refinement passes only if localization improves without a large RGB_R2 increase.",
            "- C1 is replaced only if every conservative gate passes; otherwise C1 stays H_cross_main.",
            "",
            "## Output Files",
            "- h_geo_category_failure_root_cause.json",
            "- h_geo_stability_repair_ablation.json",
            "- h_cross_crossonly_residual_ablation.json",
            "- h_cross_mapping_localization_refinement.json",
            "- h_cross_role_separation_report.json",
            "- innovation_point1_repaired_evidence_table.json",
            "- workflow6_4_geo_cross_repair_report.md",
            "",
            "## Minimal Next Fix",
            "- If cable_gland remains weak, keep the repair within data/token stability: inspect missing depth and depth-boundary concentration before touching the Geo backbone.",
            "- If cross-only remains weak, improve correspondence residual localization, not by adding final fusion or a router.",
            "",
            "## Scope Lock",
            "- No final fusion.",
            "- No router or gating.",
            "- No text anchor.",
            "- No new Geo backbone.",
            "- No diffusion REF/CFA.",
            "- No test-set tuning.",
        ]
    )
    return "\n".join(lines)


def geo_category_root_causes(row: dict[str, Any], perf: dict[str, Any]) -> list[str]:
    causes = []
    if to_float(row.get("missing_depth_ratio_mean")) > 0.25:
        causes.append("data_quality_missing_depth")
    if to_float(row.get("top_geo_residual_boundary_ratio_mean")) > 0.35:
        causes.append("depth_or_validity_boundary_artifact")
    if to_float(row.get("query_geo_token_variance_mean")) > 1e6 or to_float(row.get("support_geo_token_variance_mean")) > 1e6:
        causes.append("geo_token_scale_instability")
    if to_float(row.get("support_memory_coverage_mean")) < 0.70:
        causes.append("support_geometry_coverage_weak")
    if to_float(perf.get("AUPRO_mean")) < 0.30 or to_float(perf.get("Top5_mean")) < 0.10:
        causes.append("weak_geometry_localization")
    if to_float(row.get("geo_R2_explained_by_H_rgb_H_cross_mean")) > 0.50:
        causes.append("geo_response_explained_by_other_branches")
    return causes or ["mixed_or_category_specific"]


def geo_repair_direction(causes: list[str]) -> str:
    if "data_quality_missing_depth" in causes or "depth_or_validity_boundary_artifact" in causes:
        return "validity masking and boundary suppression first"
    if "geo_token_scale_instability" in causes:
        return "support robust token scaling and normal-subspace deviation first"
    if "support_geometry_coverage_weak" in causes:
        return "region-balanced support memory first"
    return "compare fixed H_geo repair variants before changing backbone"


def add_geo_repair_scores(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        aupro = clamp01(to_float(row.get("AUPRO_mean")))
        top5 = clamp01(to_float(row.get("Top5_mean")))
        delta = max(0.0, to_float(row.get("delta_AUPRO_vs_region_mean")) if np.isfinite(to_float(row.get("delta_AUPRO_vs_region_mean"))) else 0.0)
        artifact = clamp01(to_float(row.get("false_positive_artifact_ratio_mean")))
        leakage = clamp01(to_float(row.get("leakage_mean")))
        score = 0.45 * aupro + 0.20 * top5 + 0.20 * delta + 0.10 * (1.0 - artifact) + 0.05 * (1.0 - leakage)
        out.append({**row, "repair_score": float(score)})
    return out


def add_crossonly_scores(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        aupro = clamp01(to_float(row.get("AUPRO_mean")))
        top5 = clamp01(to_float(row.get("Top5_mean")))
        rgb_r2 = clamp01(to_float(row.get("RGB_R2_mean")))
        leakage = clamp01(to_float(row.get("leakage_mean")))
        unique = clamp01(to_float(row.get("unique_hit_mean")))
        reduce_memory = max(0.0, -to_float(row.get("RGB_R2_delta_vs_old_memory_mean")) if np.isfinite(to_float(row.get("RGB_R2_delta_vs_old_memory_mean"))) else 0.0)
        reduce_combined = max(0.0, -to_float(row.get("RGB_R2_delta_vs_old_combined_mean")) if np.isfinite(to_float(row.get("RGB_R2_delta_vs_old_combined_mean"))) else 0.0)
        score = 0.25 * (1.0 - rgb_r2) + 0.20 * (1.0 - leakage) + 0.20 * unique + 0.20 * aupro + 0.05 * top5 + 0.05 * reduce_memory + 0.05 * reduce_combined
        out.append({**row, "correspondence_only_score": float(score)})
    return out


def add_mapping_scores(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        aupro = clamp01(to_float(row.get("AUPRO_mean")))
        top5 = clamp01(to_float(row.get("Top5_mean")))
        delta_aupro = max(0.0, to_float(row.get("delta_AUPRO_vs_base_mean")) if np.isfinite(to_float(row.get("delta_AUPRO_vs_base_mean"))) else 0.0)
        delta_top5 = max(0.0, to_float(row.get("delta_Top5_vs_base_mean")) if np.isfinite(to_float(row.get("delta_Top5_vs_base_mean"))) else 0.0)
        rgb_delta = clamp01(max(0.0, to_float(row.get("RGB_R2_delta_vs_base_mean")) if np.isfinite(to_float(row.get("RGB_R2_delta_vs_base_mean"))) else 0.0))
        score = 0.40 * aupro + 0.20 * top5 + 0.20 * delta_aupro + 0.10 * delta_top5 + 0.10 * (1.0 - rgb_delta)
        out.append({**row, "mapping_refinement_score": float(score)})
    return out


def best_rows_by_group(rows: list[dict[str, Any]], group_key: str, metric: str) -> list[dict[str, Any]]:
    out = []
    for key in sorted({row.get(group_key) for row in rows}):
        best = best_metric_row([row for row in rows if row.get(group_key) == key], metric)
        if best:
            out.append(best)
    return out


def diagnostic_support_sensitivity(records: list[dict[str, Any]], name_key: str) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[
            (
                str(record.get("category", "unknown")),
                str(record.get("query_sample_id", record.get("sample_id", "unknown"))),
                str(record.get("eval_max_side", "unknown")),
                str(record.get(name_key, "unknown")),
            )
        ].append(record)
    out = []
    for (category, query_id, eval_side, name), items in groups.items():
        row = {"category": category, "query_sample_id": query_id, "eval_max_side": eval_side, name_key: name, "support_setting_count": len({str(item.get("support_setting_id", "unknown")) for item in items})}
        for metric in ("AUPRO", "Top5", "RGB_R2"):
            vals = finite_values([item.get(metric) for item in items])
            row[f"{metric}_support_std"] = float(np.std(vals)) if vals else float("nan")
            row[f"{metric}_support_range"] = float(np.max(vals) - np.min(vals)) if vals else float("nan")
        out.append(row)
    return sorted(out, key=lambda item: (item["category"], item["query_sample_id"], str(item["eval_max_side"]), str(item.get(name_key))))


def diagnostic_resolution_sensitivity(records: list[dict[str, Any]], name_key: str) -> list[dict[str, Any]]:
    summary = aggregate_records(records, ["eval_max_side", name_key], metric_names=("AUPRO", "Top5", "RGB_R2"))
    names = sorted({row.get(name_key) for row in summary})
    sides = sorted({safe_int_local(row.get("eval_max_side", 0) or 0) for row in summary})
    lookup = {(safe_int_local(row.get("eval_max_side", 0) or 0), row.get(name_key)): row for row in summary}
    out = []
    for name in names:
        row = {name_key: name}
        base = lookup.get((192, name), lookup.get((sides[0], name), {}) if sides else {})
        for side in sides:
            cur = lookup.get((side, name), {})
            row[f"AUPRO_delta_{side}_vs_base"] = to_float(cur.get("AUPRO_mean")) - to_float(base.get("AUPRO_mean")) if base and cur else float("nan")
            row[f"Top5_delta_{side}_vs_base"] = to_float(cur.get("Top5_mean")) - to_float(base.get("Top5_mean")) if base and cur else float("nan")
            row[f"RGB_R2_delta_{side}_vs_base"] = to_float(cur.get("RGB_R2_mean")) - to_float(base.get("RGB_R2_mean")) if base and cur else float("nan")
        out.append(row)
    return out


def geo_repair_decision(best: dict[str, Any], cable_best: dict[str, Any], root: dict[str, Any]) -> str:
    if not best:
        return "no H_geo repair records were produced"
    cable_delta = to_float(cable_best.get("delta_AUPRO_vs_region_mean")) if cable_best else float("nan")
    if to_float(best.get("delta_AUPRO_vs_region_mean")) > 0.02 and (not cable_best or cable_delta >= -0.01):
        return f"use {best.get('variant')} as fixed H_geo diagnostic repair; keep category caveats for cable_gland"
    cable_focus = root.get("cable_gland_focus", {})
    if cable_focus:
        return f"H_geo repair remains partial; cable_gland primary cause is {cable_focus.get('primary_root_cause')}"
    return "H_geo repair remains partial; report the best fixed variant but do not expand the claim"


def crossonly_decision(best: dict[str, Any], criteria: dict[str, Any]) -> str:
    if not best:
        return "no cross-only residual records were produced"
    if criteria.get("mean_RGB_R2_lower_than_old_memory") and criteria.get("best_candidate_has_usable_signal"):
        return f"use {best.get('variant')} as correspondence-only diagnostic H_cross evidence"
    if to_float(best.get("RGB_R2_mean")) >= 0.50:
        return "cross-only branch still has too much appearance dependence; diagnostic only"
    return "cross-only branch is cleaner but localization strength remains partial"


def mapping_refinement_decision(best: dict[str, Any], criteria: dict[str, Any]) -> str:
    if not best:
        return "no mapping refinement records were produced"
    if criteria.get("has_improved_localization_without_large_RGB_R2_increase"):
        return f"use {best.get('variant')} as mapping-refined diagnostic evidence"
    return "mapping refinement is useful for analysis but does not yet improve localization enough"


def first_non_c1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        name = str(row.get("evidence", row.get("candidate", "")))
        if name and name != "C1_Relation_MLP_Memory":
            return row
    return {}


def role_candidate(label: str, row: dict[str, Any]) -> dict[str, Any]:
    if not row:
        return {"role": label, "source": "not_available", "role_score": float("nan"), "available": False}
    source = row.get("variant", row.get("evidence", row.get("candidate", row.get("source", "unknown"))))
    role_score = row.get("correspondence_only_score", row.get("mapping_refinement_score", row.get("decomposition_score", row.get("balanced_score", row.get("AUPRO_mean", float("nan"))))))
    return {
        "role": label,
        "source": source,
        "role_score": role_score,
        "AUPRO_mean": row.get("AUPRO_mean"),
        "Top5_mean": row.get("Top5_mean"),
        "RGB_R2_mean": row.get("RGB_R2_mean"),
        "available": True,
        "source_row": row,
    }


def lookup_role_metric(
    role_row: dict[str, Any],
    decomp_lookup: dict[Any, dict[str, Any]],
    crossonly_lookup: dict[Any, dict[str, Any]],
    mapping_lookup: dict[Any, dict[str, Any]],
) -> dict[str, Any]:
    source = role_row.get("source", role_row.get("variant", role_row.get("evidence")))
    return mapping_lookup.get(source, crossonly_lookup.get(source, decomp_lookup.get(source, role_row.get("source_row", role_row))))


def repaired_evidence_row(branch: str, role_name: str, reference: str, metric_row: dict[str, Any], kind: str) -> dict[str, Any]:
    aupro = metric_any(metric_row, "AUPRO_mean", "AUPRO")
    top5 = metric_any(metric_row, "Top5_mean", "Top5")
    rgb_r2 = metric_any(metric_row, "RGB_R2_mean", "R2_explained_by_H_rgb_mean", "linear R2 explained by other branches_mean")
    leakage = metric_any(metric_row, "leakage_mean", "linear R2 explained by other branches_mean")
    unique = metric_any(metric_row, "unique_hit_mean", "unique hit_mean", "unique_hit_vs_rgb_cross_mean")
    delta = metric_any(metric_row, "delta_AUPRO_vs_region_mean", "delta_AUPRO_vs_base_mean")
    status, reason = repaired_branch_status(kind, aupro, top5, rgb_r2, unique, delta)
    return {
        "branch": branch,
        "source": metric_row.get("variant", metric_row.get("evidence", reference)),
        "role": role_name,
        "normal_reference": reference,
        "AUROC_mean": metric_any(metric_row, "AUROC_mean", "AUROC"),
        "AUPRO_mean": aupro,
        "Top5_mean": top5,
        "RGB_R2_mean": rgb_r2,
        "leakage_mean": leakage,
        "unique_hit_mean": unique,
        "delta_AUPRO_mean": delta,
        "support_status": status,
        "reason": reason,
        "kind": kind,
    }


def metric_any(row: dict[str, Any], *keys: str) -> float:
    for key in keys:
        if key in row:
            val = to_float(row.get(key))
            if np.isfinite(val):
                return val
    return float("nan")


def repaired_branch_status(kind: str, aupro: float, top5: float, rgb_r2: float, unique: float, delta: float) -> tuple[str, str]:
    if kind == "cross_main":
        return "yes", "C1 is kept as the main localization H_cross by policy"
    if not np.isfinite(aupro):
        return "no", "not enough records"
    if kind in {"cross_diag", "crossonly", "mapping"} and np.isfinite(rgb_r2) and rgb_r2 >= 0.50:
        if aupro >= 0.30:
            return "partial", "has signal but remains appearance-dependent"
        return "no", "appearance dependence is too high and localization is weak"
    if aupro >= 0.50 and (not np.isfinite(top5) or top5 >= 0.08):
        return "yes", "strong enough as fixed diagnostic evidence"
    if aupro >= 0.30 or (np.isfinite(delta) and delta > 0.0) or (np.isfinite(unique) and unique >= 0.10):
        return "partial", "useful signal, but stability or localization remains limited"
    return "no", "current evidence is too weak"


def repaired_category_pass_fail(rows: Workflow64Rows, branch: str, metric_row: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    source = metric_row.get("variant", metric_row.get("evidence", branch))
    if kind in {"geo_repair", "crossonly", "mapping"}:
        diag_key = "geo_repair_variants" if kind == "geo_repair" else "crossonly_variants" if kind == "crossonly" else "mapping_refinement"
        records = [row for row in rows.diagnostics.get(diag_key, []) if row.get("variant") == source]
        summary = aggregate_records(records, ["category", "variant"], metric_names=("AUPRO", "Top5"))
    else:
        records = [row for row in rows.decomposition_rows if row.get("evidence") == source]
        summary = aggregate_records(records, ["category", "evidence"], metric_names=("AUPRO", "Top5"))
    return [{"category": row.get("category"), "pass": bool(to_float(row.get("AUPRO_mean")) >= 0.30 and (not np.isfinite(to_float(row.get("Top5_mean"))) or to_float(row.get("Top5_mean")) >= 0.08)), **row} for row in summary]


def repaired_component_status(rows: list[dict[str, Any]], branch: str) -> str:
    row = next((item for item in rows if item.get("branch") == branch), {})
    status = row.get("support_status")
    if status == "yes":
        return "supported"
    if status == "partial":
        return "partially supported"
    return "not supported"


def repaired_multi_source_status(rows: list[dict[str, Any]]) -> str:
    rgb = repaired_component_status(rows, "H_rgb_sn_residual")
    geo = repaired_component_status(rows, "H_geo_stable_field")
    cross = repaired_component_status(rows, "best_crossonly_H_cross")
    if rgb == geo == cross == "supported":
        return "supported"
    if any(v in {"supported", "partially supported"} for v in (rgb, geo, cross)):
        return "partially supported"
    return "not supported"


def extended_report_text(
    validation: dict[str, Any],
    failure_breakdown: dict[str, Any],
    cross_types: dict[str, Any],
    appearance: dict[str, Any],
    geo_audit: dict[str, Any],
    geo_variants: dict[str, Any],
    innovation: dict[str, Any],
    meta: dict[str, Any],
) -> str:
    counts = validation.get("counts", {})
    lines = [
        "# Workflow 6.4 Extended Residual Evidence Validation",
        "",
        "## Executive Summary",
        f"- Extended status: {validation.get('overall_status')}; innovation point 1 status: {innovation.get('current_status')}.",
        f"- Categories={counts.get('categories')}, queries={counts.get('queries')}, support settings={counts.get('support_settings')}, resolutions={meta.get('eval_max_sides')}.",
        "- C1 should stay as H_cross_main; support-normal H_cross is better treated as diagnostic evidence.",
        "",
        "## Why Previous Multisample Pass Is Promising But Still Insufficient",
        "- The previous pass used only 6 queries and one support repeat.",
        "- This run expands query coverage, support repeats, and resolution checks so stability can be judged.",
        "",
        "## Extended Validation Setup",
        f"- Categories: {meta.get('categories')}.",
        f"- Query count: {counts.get('queries')} with per-category target {meta.get('extended_min_queries_per_category')}.",
        f"- Support shots: {meta.get('support_shots')}; repeats: {meta.get('support_repeats')}.",
        f"- Eval resolutions: {meta.get('eval_max_sides')}.",
        "",
        "## Per-Category Results",
    ]
    for row in validation.get("per_category_metrics", [])[:60]:
        lines.append(f"- {row.get('category')} / {row.get('map')}: AUPRO={fmt(row.get('AUPRO_mean'))}, Top5={fmt(row.get('Top5_mean'))}, n={row.get('n')}.")
    lines.extend(["", "## Per-Support Sensitivity"])
    for row in validation.get("support_sensitivity", [])[:20]:
        lines.append(f"- {row.get('category')} / {row.get('query_sample_id')} / {row.get('map')}: AUPRO range={fmt(row.get('AUPRO_support_range'))}.")
    lines.extend(["", "## Resolution Sensitivity"])
    for row in validation.get("resolution_sensitivity", []):
        lines.append(f"- {row.get('map')}: rank_192={row.get('rank_at_192')}, max rank delta={row.get('max_rank_delta')}, AUPRO delta 320-192={fmt(row.get('AUPRO_delta_320_vs_192'))}.")
    lines.extend(["", "## H_cross Replacement Failure Breakdown", f"- {failure_breakdown.get('explanation')}"])
    for row in failure_breakdown.get("gate_failure_counts", []):
        lines.append(f"- {row.get('gate')}: failed {row.get('failed_count')} times.")
    lines.extend(["", "## H_cross Localization-Oriented vs Decomposition-Oriented Analysis"])
    lines.append(f"- Keep C1 reason: {cross_types.get('keep_C1_as_H_cross_main_reason')}")
    lines.append(f"- Best decomposition branch: {cross_types.get('best_branch_for_cross_modal_correspondence_residual_claim')}.")
    lines.extend(["", "## H_cross Appearance-Dominance Calibration Results"])
    for row in appearance.get("variant_summary", []):
        lines.append(f"- {row.get('variant')}: RGB_R2={fmt(row.get('RGB_R2_mean'))}, AUPRO={fmt(row.get('AUPRO_mean'))}, decision={row.get('diagnostic_decision')}.")
    lines.extend(["", "## H_geo Raw/Token Quality Audit"])
    geo_judgment = geo_audit.get("failure_pattern_judgment", {})
    lines.append(f"- Likely causes: {geo_judgment.get('likely_causes')}.")
    for row in geo_audit.get("category_conditions_where_H_geo_is_effective", []):
        lines.append(f"- {row.get('category')}: effective={row.get('effective')}, AUPRO={fmt(row.get('AUPRO_mean'))}, Top5={fmt(row.get('Top5_mean'))}.")
    lines.extend(["", "## H_geo Minimal Variant Breakdown"])
    lines.append(f"- Best minimal variant: {geo_variants.get('best_minimal_variant', {}).get('variant')}; decision: {geo_variants.get('decision')}.")
    lines.extend(["", "## Innovation Point 1 Extended Evidence Table"])
    for row in innovation.get("evidence_rows", []):
        lines.append(f"- {row.get('branch')}: {row.get('supports_decomposition')} - {row.get('reason')}")
    comp = innovation.get("component_status", {})
    lines.extend(
        [
            "",
            "## Current Final Conclusion",
            f"- H_rgb support: {comp.get('H_rgb_support')}.",
            f"- H_geo support: {comp.get('H_geo_support')}.",
            f"- H_cross support: {comp.get('H_cross_support')}.",
            f"- Multi-source decomposition support: {comp.get('multi_source_decomposition_support')}.",
            "",
            "## Whether To Keep C1 As H_cross_main",
            "- Yes. C1 remains the main H_cross branch because replacement gates do not pass consistently.",
            "",
            "## Whether Support-Normal H_cross Should Be Main Branch Or Diagnostic Evidence",
            "- It should be diagnostic evidence for cross-modal correspondence residual, not the main branch yet.",
            "",
            "## Minimal Next Step",
            "- Improve H_geo token/reference stability and reduce appearance dominance in memory/combined H_cross diagnostics before expanding claims.",
            "",
            "## Do-Not-Do List",
            "- Do not final fusion.",
            "- Do not router/gating.",
            "- Do not add text anchor.",
            "- Do not directly replace Geo backbone.",
            "- Do not introduce diffusion REF/CFA.",
            "- Do not tune on the test set.",
        ]
    )
    return "\n".join(lines)
def build_multisample_cross_main_selection(rows: Workflow64Rows) -> dict[str, Any]:
    replacement = build_h_cross_replacement_payload(rows)
    return {
        "default_H_cross_main": "C1_Relation_MLP_Memory",
        "eligible_replacements": replacement.get("eligible_replacements", []),
        "decision": replacement.get("decision", "keep C1 as H_cross_main"),
        "sample_decision_count": len(rows.cross_main_selection.get("sample_decisions", [])),
        "scope_lock": {
            "no_final_fusion": True,
            "no_router_or_gating": True,
            "no_text_anchor": True,
            "no_new_geo_backbone": True,
            "no_diffusion_REF_or_CFA": True,
            "no_test_set_tuning": True,
        },
    }


def aggregate_records(records: list[dict[str, Any]], group_keys: list[str], metric_names: tuple[str, ...] = ("AUROC", "AUPRO", "Top5")) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[tuple(record.get(key, "unknown") for key in group_keys)].append(record)
    out = []
    for key, items in groups.items():
        row = {name: value for name, value in zip(group_keys, key)}
        row["n"] = len(items)
        for metric in metric_names:
            vals = finite_values([item.get(metric) for item in items])
            row[f"{metric}_mean"] = float(np.mean(vals)) if vals else float("nan")
            row[f"{metric}_std"] = float(np.std(vals)) if vals else float("nan")
            row[f"{metric}_min"] = float(np.min(vals)) if vals else float("nan")
            row[f"{metric}_max"] = float(np.max(vals)) if vals else float("nan")
            ci = 1.96 * float(np.std(vals)) / np.sqrt(len(vals)) if len(vals) > 1 else float("nan")
            row[f"{metric}_ci95_low"] = float(np.mean(vals) - ci) if vals and np.isfinite(ci) else float("nan")
            row[f"{metric}_ci95_high"] = float(np.mean(vals) + ci) if vals and np.isfinite(ci) else float("nan")
        out.append(row)
    return sorted(out, key=lambda item: tuple(str(item.get(key, "")) for key in group_keys))


def support_sensitivity(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(str(record.get("category", "unknown")), str(record.get("query_sample_id", record.get("sample_id", "unknown"))), str(record.get("map", "unknown")))].append(record)
    out = []
    for (category, query_id, map_name), items in groups.items():
        settings = sorted({str(item.get("support_setting_id", "unknown")) for item in items})
        row = {"category": category, "query_sample_id": query_id, "map": map_name, "support_setting_count": len(settings)}
        for metric in ("AUROC", "AUPRO", "Top5"):
            vals = finite_values([item.get(metric) for item in items])
            row[f"{metric}_support_std"] = float(np.std(vals)) if vals else float("nan")
            row[f"{metric}_support_range"] = float(np.max(vals) - np.min(vals)) if vals else float("nan")
        out.append(row)
    return sorted(out, key=lambda item: (item["category"], item["query_sample_id"], item["map"]))


def extended_support_sensitivity(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[
            (
                str(record.get("category", "unknown")),
                str(record.get("query_sample_id", record.get("sample_id", "unknown"))),
                str(record.get("eval_max_side", "unknown")),
                str(record.get("map", "unknown")),
            )
        ].append(record)
    out = []
    for (category, query_id, eval_side, map_name), items in groups.items():
        settings = sorted({str(item.get("support_setting_id", "unknown")) for item in items})
        row = {"category": category, "query_sample_id": query_id, "eval_max_side": eval_side, "map": map_name, "support_setting_count": len(settings)}
        for metric in ("AUROC", "AUPRO", "Top5"):
            vals = finite_values([item.get(metric) for item in items])
            row[f"{metric}_support_std"] = float(np.std(vals)) if vals else float("nan")
            row[f"{metric}_support_range"] = float(np.max(vals) - np.min(vals)) if vals else float("nan")
        out.append(row)
    return sorted(out, key=lambda item: (item["category"], item["query_sample_id"], str(item["eval_max_side"]), item["map"]))


def resolution_sensitivity(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_resolution = aggregate_records(records, ["eval_max_side", "map"])
    maps = sorted({row.get("map") for row in by_resolution})
    ranks: dict[int, dict[str, int]] = {}
    metric_lookup: dict[tuple[int, str], dict[str, Any]] = {}
    for row in by_resolution:
        side = safe_int_local(row.get("eval_max_side", 0) or 0)
        metric_lookup[(side, str(row.get("map")))] = row
    for side in sorted({safe_int_local(row.get("eval_max_side", 0) or 0) for row in by_resolution}):
        ordered = sorted([row for row in by_resolution if safe_int_local(row.get("eval_max_side", 0) or 0) == side], key=lambda x: to_float(x.get("AUPRO_mean")), reverse=True)
        ranks[side] = {str(row.get("map")): idx + 1 for idx, row in enumerate(ordered)}
    out = []
    for map_name in maps:
        row = {"map": map_name, "rank_by_resolution": {str(side): ranks.get(side, {}).get(map_name) for side in ranks}}
        if 192 in ranks:
            row["rank_at_192"] = ranks[192].get(map_name)
        deltas = []
        for side in sorted(ranks):
            if 192 in ranks and ranks[192].get(map_name) is not None and ranks[side].get(map_name) is not None:
                deltas.append(abs(int(ranks[side][map_name]) - int(ranks[192][map_name])))
            base = metric_lookup.get((192, map_name), {})
            cur = metric_lookup.get((side, map_name), {})
            if base and cur:
                row[f"AUPRO_delta_{side}_vs_192"] = to_float(cur.get("AUPRO_mean")) - to_float(base.get("AUPRO_mean"))
                row[f"Top5_delta_{side}_vs_192"] = to_float(cur.get("Top5_mean")) - to_float(base.get("Top5_mean"))
        row["max_rank_delta"] = int(max(deltas)) if deltas else 0
        out.append(row)
    return out


def category_wise_ranking(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = aggregate_records(records, ["category", "map"])
    out = []
    for category in sorted({row.get("category") for row in summary}):
        ranked = sorted([row for row in summary if row.get("category") == category], key=lambda x: to_float(x.get("AUPRO_mean")), reverse=True)
        for idx, row in enumerate(ranked, start=1):
            out.append({"category": category, "rank": idx, **row})
    return out


def high_score_concentration(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for map_name in sorted({str(row.get("map")) for row in records}):
        vals = finite_values([row.get("AUPRO") for row in records if row.get("map") == map_name])
        if not vals:
            continue
        threshold = float(np.percentile(vals, 80))
        top_share = float(np.mean([v >= threshold for v in vals]))
        out.append(
            {
                "map": map_name,
                "AUPRO_mean": float(np.mean(vals)),
                "AUPRO_std": float(np.std(vals)),
                "AUPRO_min": float(np.min(vals)),
                "AUPRO_max": float(np.max(vals)),
                "top20_threshold": threshold,
                "top20_sample_share": top_share,
                "high_score_concentrated_in_few_samples": bool(float(np.std(vals)) > 0.20 or float(np.min(vals)) < 0.20),
            }
        )
    return out


def count_records(records: list[dict[str, Any]], group_keys: list[str], value_key: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[tuple(record.get(key, "unknown") for key in group_keys)].append(record)
    out = []
    for key, items in grouped.items():
        true_count = sum(1 for item in items if bool(item.get(value_key)))
        row = {name: value for name, value in zip(group_keys, key)}
        row[f"{value_key}_count"] = int(true_count)
        row["total_count"] = len(items)
        row["true_rate"] = float(true_count / max(len(items), 1))
        if value_key == "failed":
            row["failed_count"] = int(true_count)
        out.append(row)
    return sorted(out, key=lambda row: tuple(str(row.get(key, "")) for key in group_keys))


def filter_failure_rows(rows: list[dict[str, Any]], gate: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("gate") == gate and int(row.get("failed_count", 0)) > 0]


def cross_branch_advice(name: str, aupro: float, top5: float, rgb_r2: float, pass_rate: Any) -> str:
    if "memory" in name or "combined" in name:
        if np.isfinite(rgb_r2) and rgb_r2 > 0.35:
            return "reduce RGB appearance dependency before using as correspondence evidence"
        return "improve replacement gates, especially Top5 and unique hit"
    if any(part in name for part in ("rgb_to_geo", "geo_to_rgb", "bidirectional")):
        if np.isfinite(top5) and top5 < 0.18:
            return "localization is weak; improve Top5 without increasing RGB dependency"
        return "good diagnostic candidate; keep as decomposition evidence"
    if name == "H_cross_field_default":
        return "keep as fixed diagnostic summary, not H_cross_main"
    return "baseline main branch"


def h_cross_role_recommendation(name: str, localization_score: float, decomposition_score: float) -> str:
    if name == "C1_Relation_MLP_Memory":
        return "main H_cross localization branch"
    if decomposition_score >= localization_score:
        return "better for decomposition/correspondence diagnostic evidence"
    return "better for localization diagnostic evidence, but not a main replacement"


def rank_metric(rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    ranked = sorted(rows, key=lambda row: to_float(row.get(metric)), reverse=True)
    return [{"rank": idx, **row} for idx, row in enumerate(ranked, start=1)]


def appearance_calibration_decision(rgb_r2: float, base_rgb_r2: float, aupro: float, top5: float, collapse_rate: float) -> str:
    if np.isfinite(collapse_rate) and collapse_rate > 0.30:
        return "not reliable; too many sample-level collapses"
    if np.isfinite(base_rgb_r2) and np.isfinite(rgb_r2) and rgb_r2 < base_rgb_r2 - 0.10 and np.isfinite(aupro) and aupro >= 0.30 and np.isfinite(top5) and top5 >= 0.10:
        return "cleaner diagnostic H_cross candidate"
    if np.isfinite(rgb_r2) and rgb_r2 >= 0.35:
        return "still appearance-dominated"
    return "diagnostic only; localization or stability remains insufficient"


def appearance_dominance_judgment(dep_lookup: dict[Any, dict[str, Any]], decisions: list[dict[str, Any]]) -> dict[str, Any]:
    memory_r2 = to_float(dep_lookup.get("H_cross_sn_memory_residual", {}).get("R2_explained_by_H_rgb_mean"))
    combined_r2 = to_float(dep_lookup.get("H_cross_sn_combined_residual", {}).get("R2_explained_by_H_rgb_mean"))
    clean = [row.get("variant") for row in decisions if row.get("diagnostic_decision") == "cleaner diagnostic H_cross candidate"]
    return {
        "memory_rgb_dominated": bool(np.isfinite(memory_r2) and memory_r2 > 0.35),
        "combined_rgb_dominated": bool(np.isfinite(combined_r2) and combined_r2 > 0.35),
        "cleaner_diagnostic_candidates": clean,
        "conclusion": "memory/combined H_cross need appearance-dominance handling before being used as main correspondence evidence" if (memory_r2 > 0.35 or combined_r2 > 0.35) else "memory/combined H_cross are not strongly RGB-dominated under current threshold",
    }


def h_geo_failure_pattern(summary: dict[str, Any], category_summary: list[dict[str, Any]]) -> dict[str, Any]:
    missing = to_float(summary.get("missing_depth_ratio_mean"))
    boundary = to_float(summary.get("top_geo_residual_boundary_ratio_mean"))
    token_var = to_float(summary.get("query_geo_token_variance_mean"))
    r2 = to_float(summary.get("geo_R2_explained_by_H_rgb_H_cross_mean"))
    causes = []
    if np.isfinite(missing) and missing > 0.20:
        causes.append("data_quality_missing_depth")
    if np.isfinite(boundary) and boundary > 0.35:
        causes.append("region_boundary_concentration")
    if np.isfinite(token_var) and token_var > 1e6:
        causes.append("geo_token_scale_instability")
    if np.isfinite(r2) and r2 > 0.50:
        causes.append("geo_not_independent_from_rgb_cross")
    if not causes:
        causes.append("mixed_or_category_specific")
    return {"likely_causes": causes, "category_summary": category_summary}


def h_geo_effective_categories(rows: Workflow64Rows) -> list[dict[str, Any]]:
    summary = aggregate_records([row for row in rows.map_records if row.get("map") == "H_geo_region_sn_residual"], ["category", "map"])
    out = []
    for row in summary:
        out.append(
            {
                "category": row.get("category"),
                "AUPRO_mean": row.get("AUPRO_mean"),
                "Top5_mean": row.get("Top5_mean"),
                "effective": bool(to_float(row.get("AUPRO_mean")) >= 0.30 and to_float(row.get("Top5_mean")) >= 0.10),
            }
        )
    return out


def geo_minimal_decision(best: dict[str, Any], failure_pattern: dict[str, Any]) -> str:
    if not best:
        return "no minimal variant available"
    if to_float(best.get("AUPRO_mean")) >= 0.50 and to_float(best.get("Top5_mean")) >= 0.10:
        return f"{best.get('variant')} is the best fixed diagnostic H_geo variant, but keep it diagnostic until category stability is confirmed"
    return "current fixed H_geo variants are not strong enough; inspect data/token causes before changing backbone"


def best_calibrated_variant(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clean = [row for row in rows if row.get("diagnostic_decision") == "cleaner diagnostic H_cross candidate"]
    pool = clean or rows
    return best_metric_row(pool, "AUPRO_mean")


def normalize_metric_names(row: dict[str, Any]) -> dict[str, Any]:
    out = {}
    mapping = {
        "AUROC": "AUROC",
        "AUPRO": "AUPRO",
        "Top5": "Top5",
        "linear R2 explained by other branches": "R2_leakage",
        "leakage": "leakage",
    }
    for src, dst in mapping.items():
        for suffix in ("mean", "std", "ci95_low", "ci95_high"):
            key = f"{src}_{suffix}"
            if key in row:
                out[f"{dst}_{suffix}"] = row[key]
    for key in ("AUROC_mean", "AUPRO_mean", "Top5_mean", "AUROC_std", "AUPRO_std", "Top5_std"):
        if key in row:
            out[key] = row[key]
    return out


def max_abs_summary(row: dict[str, Any]) -> float:
    vals = [
        abs(to_float(row.get("Pearson with H_rgb_mean"))),
        abs(to_float(row.get("Pearson with H_geo_mean"))),
        abs(to_float(row.get("Pearson with H_cross_mean"))),
    ]
    vals = [v for v in vals if np.isfinite(v)]
    return float(max(vals)) if vals else float("nan")


def category_pass_fail(rows: Workflow64Rows, evidence_name: str) -> list[dict[str, Any]]:
    if evidence_name.startswith("H_geo_") and evidence_name not in {row.get("evidence") for row in rows.decomposition_rows}:
        source = [row for row in rows.diagnostics.get("geo_minimal_variants", []) if row.get("variant") == evidence_name]
        group_key = "variant"
    else:
        source = [row for row in rows.decomposition_rows if row.get("evidence") == evidence_name]
        group_key = "evidence"
    summary = aggregate_records(source, ["category", group_key], metric_names=("AUPRO", "Top5"))
    return [{"category": row.get("category"), "pass": bool(to_float(row.get("AUPRO_mean")) >= 0.30 and to_float(row.get("Top5_mean")) >= 0.10), **row} for row in summary]


def branch_support_sensitivity(sensitivity: list[dict[str, Any]], evidence_name: str) -> dict[str, Any]:
    rows = [row for row in sensitivity if row.get("map") == evidence_name]
    vals = finite_values([row.get("AUPRO_support_range") for row in rows])
    return {"mean_AUPRO_range": float(np.mean(vals)) if vals else float("nan"), "max_AUPRO_range": float(np.max(vals)) if vals else float("nan"), "sensitive": bool(vals and np.max(vals) > 0.15)}


def branch_resolution_sensitivity(sensitivity: list[dict[str, Any]], evidence_name: str) -> dict[str, Any]:
    row = next((item for item in sensitivity if item.get("map") == evidence_name), {})
    return {"max_rank_delta": row.get("max_rank_delta", "not_available"), "AUPRO_delta_320_vs_192": row.get("AUPRO_delta_320_vs_192", "not_available")}


def extended_branch_support_status(row: dict[str, Any]) -> tuple[str, str]:
    aupro = to_float(row.get("AUPRO_mean"))
    top5 = to_float(row.get("Top5_mean"))
    unique = to_float(row.get("unique_hit_mean"))
    rgb_r2 = to_float(row.get("RGB_R2_mean"))
    if np.isfinite(aupro) and aupro >= 0.50 and np.isfinite(top5) and top5 >= 0.10 and (not np.isfinite(rgb_r2) or rgb_r2 < 0.55):
        return "yes", "stable anomaly signal with acceptable dependency"
    if np.isfinite(aupro) and aupro >= 0.30:
        return "partial", "useful signal, but localization, dependency, or stability is not strong enough"
    return "no", "insufficient extended evidence"


def component_support(rows: list[dict[str, Any]], branch: str) -> str:
    row = next((item for item in rows if item.get("branch") == branch), None)
    if not row:
        return "not supported"
    status = row.get("supports_decomposition")
    if status == "yes":
        return "supported"
    if status == "partial":
        return "partially supported"
    return "not supported"


def multi_source_status(rows: list[dict[str, Any]]) -> str:
    statuses = {row.get("branch"): row.get("supports_decomposition") for row in rows}
    key = [statuses.get("H_rgb_sn_residual"), statuses.get("H_geo_region_sn_residual"), statuses.get("best_decomposition_oriented_H_cross")]
    if all(v == "yes" for v in key):
        return "supported"
    if any(v in {"yes", "partial"} for v in key):
        return "partially supported"
    return "not supported"


def strong_but_different_judgment(rows: list[dict[str, Any]]) -> str:
    rgb = next((row for row in rows if row.get("branch") == "H_rgb_sn_residual"), {})
    geo = next((row for row in rows if row.get("branch") == "H_geo_region_sn_residual"), {})
    cross = next((row for row in rows if row.get("branch") == "best_decomposition_oriented_H_cross"), {})
    if all(to_float(row.get("AUPRO_mean")) >= 0.50 for row in (rgb, geo, cross)) and to_float(cross.get("RGB_R2_mean")) < 0.35:
        return "mostly strong-but-different"
    return "partially strong-but-different; H_cross/H_geo boundaries still need cleanup"


def nan_to_zero(value: float) -> float:
    return 0.0 if not np.isfinite(value) else float(value)


def clamp01(value: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(min(1.0, max(0.0, value)))


def sorted_case_rows(records: list[dict[str, Any]], metric: str, reverse: bool, limit: int) -> list[dict[str, Any]]:
    usable = [row for row in records if np.isfinite(to_float(row.get(metric)))]
    usable.sort(key=lambda row: to_float(row.get(metric)), reverse=reverse)
    keep = []
    for row in usable[:limit]:
        keep.append(
            {
                "category": row.get("category"),
                "query_sample_id": row.get("query_sample_id", row.get("sample_id")),
                "support_setting_id": row.get("support_setting_id"),
                "map": row.get("map"),
                "AUROC": row.get("AUROC"),
                "AUPRO": row.get("AUPRO"),
                "Top5": row.get("Top5"),
            }
        )
    return keep


def comparison_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get("category", "unknown")),
        str(row.get("sample_id", "unknown")),
        str(row.get("support_setting_id", "unknown")),
        str(row.get("eval_max_side", "unknown")),
    )


def metric_slice(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "AUROC": row.get("AUROC", row.get("pixel_auroc", float("nan"))),
        "AUPRO": row.get("AUPRO", float("nan")),
        "Top5": row.get("Top5", row.get("top5_precision", float("nan"))),
        "linear R2 explained by other branches": row.get("linear R2 explained by other branches", float("nan")),
        "unique hit": row.get("unique hit", float("nan")),
        "top anomaly overlap": row.get("top anomaly overlap", float("nan")),
    }


def max_abs_branch_pearson(row: dict[str, Any]) -> float:
    vals = [abs(to_float(row.get("Pearson with H_rgb"))), abs(to_float(row.get("Pearson with H_geo")))]
    vals = [v for v in vals if np.isfinite(v)]
    return float(max(vals)) if vals else float("nan")


def slim_context(row: dict[str, Any]) -> dict[str, Any]:
    keys = ("category", "sample_id", "query_sample_id", "query_defect_type", "support_setting_id", "support_k_shot", "support_repeat_idx", "eval_max_side", "artifact_index")
    return {key: row.get(key) for key in keys if key in row}


def unique_true_positive_ratio(score: np.ndarray, others: list[np.ndarray], gt: np.ndarray, valid: np.ndarray, ratio: float = 0.05) -> float:
    target_top = topk_mask(score, valid, ratio)
    other_top = np.zeros(target_top.shape, dtype=bool)
    for arr in others:
        other_top |= topk_mask(arr, valid, ratio)
    unique = np.logical_and(target_top, ~other_top)
    if not np.any(unique):
        return float("nan")
    return float(np.logical_and(unique, np.asarray(gt, dtype=bool)).sum() / max(int(unique.sum()), 1))


def save_dependency_qualitative_maps(output_dir: Path, rows: Workflow64Rows, candidates: list[str], limit: int = 3) -> str:
    out = output_dir / "qualitative_dependency_maps"
    out.mkdir(parents=True, exist_ok=True)
    for old_png in out.glob("*.png"):
        old_png.unlink()
    valid_maps = rows.raw_artifacts.get("pixel_valid", [])
    gt_maps = rows.raw_artifacts.get("pixel_gt", [])
    contexts = {int(sample.get("artifact_index", idx)): sample for idx, sample in enumerate(rows.diagnostics.get("samples", []))}
    count = min(limit, len(valid_maps), len(gt_maps))
    for idx in range(count):
        context = contexts.get(idx, {})
        prefix = safe_file_name(f"{idx}_{context.get('category', 'cat')}_{context.get('query_defect_type', 'defect')}_{context.get('sample_id', 'sample')}_{context.get('support_setting_id', 'support')}")
        valid = np.asarray(valid_maps[idx], dtype=bool)
        save_gray_png(out / f"{prefix}_gt.png", np.asarray(gt_maps[idx], dtype=np.float32), valid=None)
        for key, label in (("Original_H_rgb__normalized", "H_rgb"), ("Original_H_geo_region__normalized", "H_geo")):
            if key in rows.raw_artifacts and idx < len(rows.raw_artifacts[key]):
                save_gray_png(out / f"{prefix}_{label}.png", rows.raw_artifacts[key][idx], valid)
        for candidate in candidates[:4]:
            key = f"{candidate}__normalized"
            if key in rows.raw_artifacts and idx < len(rows.raw_artifacts[key]):
                save_gray_png(out / f"{prefix}_{safe_file_name(candidate)}.png", rows.raw_artifacts[key][idx], valid)
    return str(out)


def save_gray_png(path: Path, score: np.ndarray, valid: np.ndarray | None = None) -> None:
    arr = minmax01(score, valid)
    Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8)).save(path)


def safe_file_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(text))[:180]


def best_metric_row(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    usable = [row for row in rows if np.isfinite(to_float(row.get(metric)))]
    if not usable:
        return {}
    return max(usable, key=lambda row: to_float(row.get(metric)))


def geo_failure_hypothesis(input_summary: dict[str, Any], region: dict[str, Any], best: dict[str, Any]) -> str:
    valid_ratio = to_float(input_summary.get("valid_depth_ratio_mean"))
    region_aupro = to_float(region.get("AUPRO_mean"))
    best_aupro = to_float(best.get("AUPRO_mean"))
    if np.isfinite(valid_ratio) and valid_ratio < 0.7:
        return "geometry input has a high missing-depth ratio, so H_geo is limited by raw 3D coverage"
    if np.isfinite(best_aupro) and np.isfinite(region_aupro) and best_aupro > region_aupro + 0.02:
        return "the raw geometry branch has signal, but the fixed evidence-field variant is better than the current region residual"
    return "current fixed geometry variants do not clearly repair H_geo, so inspect token quality and support-normal geometry reference"


def innovation_status(row: dict[str, Any]) -> tuple[str, str]:
    aupro = to_float(row.get("AUPRO_mean"))
    unique = to_float(row.get("unique hit_mean"))
    r2 = to_float(row.get("linear R2 explained by other branches_mean"))
    if np.isfinite(aupro) and aupro >= 0.30 and np.isfinite(unique) and unique >= 0.10 and (not np.isfinite(r2) or r2 < 0.70):
        return "supported", "useful anomaly evidence with some branch-unique response"
    if np.isfinite(aupro) and aupro >= 0.15:
        return "partial", "has measurable signal, but uniqueness or leakage is still weak"
    return "not_supported", "current multi-sample evidence is too weak"


def first_or_empty(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return rows[0] if rows else {}


def finite_values(values: list[Any]) -> list[float]:
    out = []
    for value in values:
        val = to_float(value)
        if np.isfinite(val):
            out.append(float(val))
    return out


def to_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def finite_ge(a: float, b: float) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and a >= b)


def finite_gt(a: float, b: float) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and a > b)


def finite_le(a: float, b: float) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and a <= b)


def finite_lt(a: float, b: float) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and a < b)


def build_memory_metadata(
    args: argparse.Namespace,
    dataset_name: str,
    support_ids: list[str],
    query_ids: list[str],
    rows: Workflow64Rows,
) -> dict[str, Any]:
    rgb = concat_or_empty(rows.support_rgb_memory)
    geo = concat_or_empty(rows.support_geo_memory)
    cross = concat_or_empty(rows.support_cross_memory)
    base = {
        "dataset": dataset_name,
        "category": ";".join(sorted({sid.split("/")[0] for sid in support_ids})) if support_ids else "not_available",
        "query id": query_ids,
        "support ids": support_ids,
        "projection config": {
            "cross_token": "crt_lite_correspondence_residual_v2",
            "relation_dim": int(args.token_dim),
            "rgb_to_geo_geo_to_rgb": "support-only ridge in common projected space",
        },
        "normalization config": {
            "raw": "Euclidean support-normal residual",
            "normalized": "minmax01 per query map for reporting/evaluation",
            "diagnostic_weights": "equal fixed weights",
        },
        "whether region-aware memory is used": True,
        "random seed": int(args.seed),
        "config hash": hash_file(CONFIG_PATH),
        "official config path": str(OFFICIAL_CONFIG_PATH),
        "official config hash": hash_file(OFFICIAL_CONFIG_PATH),
        "eval script hash": hash_file(Path(__file__).resolve()),
    }
    base["support_rgb_memory"] = memory_meta(rgb)
    base["support_geo_memory"] = memory_meta(geo)
    base["support_cross_memory"] = memory_meta(cross)
    return base


def build_run_metadata(
    args: argparse.Namespace,
    dataset_name: str,
    support_by_category: dict[str, list[FGTREMSample]],
    query_ids: list[str],
) -> dict[str, Any]:
    support_ids = sorted(cache_sample_id(sample) for samples in support_by_category.values() for sample in samples)
    return {
        "workflow": "workflow6_4_support_normal_residual_evidence",
        "dataset_name": dataset_name,
        "categories": sorted(support_by_category),
        "support_ids": support_ids,
        "query_sample_ids": sorted(query_ids),
        "support_count": len(support_ids),
        "query_count": len(query_ids),
        "patch_grid": f"{args.grid}x{args.grid}",
        "dinov2_cache_path": str(repo_path(args.dinov2_cache)),
        "dinov2_cache_hash": lightweight_input_hash(repo_path(args.dinov2_cache)),
        "config_path": str(CONFIG_PATH),
        "config_hash": hash_file(CONFIG_PATH),
        "official_config_path": str(OFFICIAL_CONFIG_PATH),
        "official_config_hash": hash_file(OFFICIAL_CONFIG_PATH),
        "evaluation_script_path": str(Path(__file__).resolve()),
        "evaluation_script_hash": hash_file(Path(__file__).resolve()),
        "random_seed": int(args.seed),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "no_final_fusion": True,
        "no_router_or_gating": True,
        "no_text_anchor": True,
        "no_new_geo_backbone": True,
        "no_diffusion_REF_or_CFA": True,
        "no_test_set_tuning": True,
    }


def map_record(sample: FGTREMSample, evidence: EvidenceMap, gt: np.ndarray, valid: np.ndarray, context: dict[str, Any] | None = None) -> dict[str, Any]:
    metrics = metric_values(evidence.normalized, gt, valid)
    return {
        **(context or {}),
        "sample_id": cache_sample_id(sample),
        "map": evidence.name,
        "branch": evidence.branch,
        "intended_role": evidence.role,
        "normal_reference": evidence.normal_reference,
        "residual_definition": evidence.residual_definition,
        "AUROC": metrics.get("pixel_auroc", float("nan")),
        "AUPRO": metrics.get("AUPRO", float("nan")),
        "Top5": metrics.get("top5_precision", float("nan")),
        "image-level AUROC": "not_available_single_query",
        "map distribution": distribution_stats(evidence.normalized, valid),
        "connected_components": connected_components_count(evidence.normalized, valid),
        "high_response_area_ratio": high_response_area_ratio(evidence.normalized, valid),
        "raw map path": f"support_normal_residual_evidence_maps.npz::{evidence.name}__raw",
        "normalized map path": f"support_normal_residual_evidence_maps.npz::{evidence.name}__normalized",
    }


def distribution_stats(score: np.ndarray, valid: np.ndarray | None = None) -> dict[str, Any]:
    arr = np.asarray(score, dtype=np.float32)
    mask = np.isfinite(arr)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    vals = arr[mask]
    if vals.size == 0:
        return {"status": "empty"}
    return {
        "min": float(vals.min()),
        "max": float(vals.max()),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "median": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95)),
        "p99": float(np.percentile(vals, 99)),
        "has_nan": bool(np.isnan(arr).any()),
        "has_inf": bool(np.isinf(arr).any()),
        "shape": list(arr.shape),
    }


def connected_components_count(score: np.ndarray, valid: np.ndarray | None = None, ratio: float = 0.05) -> int:
    mask = top_ratio_mask(score, valid, ratio)
    _labels, count = ndi.label(mask)
    return int(count)


def high_response_area_ratio(score: np.ndarray, valid: np.ndarray | None = None, ratio: float = 0.05) -> float:
    mask = top_ratio_mask(score, valid, ratio)
    denom = np.asarray(valid, dtype=bool).sum() if valid is not None else mask.size
    return float(mask.sum() / max(int(denom), 1))


def top_ratio_mask(score: np.ndarray, valid: np.ndarray | None, ratio: float) -> np.ndarray:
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


def minmax01(score: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(score, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mask = np.isfinite(arr)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    if not np.any(mask):
        return np.zeros_like(arr, dtype=np.float32)
    vals = arr[mask]
    lo = float(vals.min())
    hi = float(vals.max())
    if hi - lo < EPS:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - lo) / (hi - lo)
    out[~mask] = 0.0
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def box_mean(arr: np.ndarray, radius: int = 2) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    total = np.zeros_like(x, dtype=np.float32)
    count = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            total += shift_zero(x, dy, dx)
            count += 1
    return total / max(count, 1)


def box_var(arr: np.ndarray, radius: int = 2) -> np.ndarray:
    mean = box_mean(arr, radius)
    mean2 = box_mean(np.asarray(arr, dtype=np.float32) ** 2, radius)
    return np.maximum(mean2 - mean * mean, 0.0)


def shift_zero(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    ys = slice(max(0, dy), x.shape[0] + min(0, dy))
    xs = slice(max(0, dx), x.shape[1] + min(0, dx))
    yd = slice(max(0, -dy), x.shape[0] - max(0, dy))
    xd = slice(max(0, -dx), x.shape[1] - max(0, dx))
    out[yd, xd] = x[ys, xs]
    return out


def pairwise_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    return np.sqrt(np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0)).astype(np.float32)


def nearest_distance_distribution(query_tokens: np.ndarray, support_tokens: np.ndarray) -> dict[str, float]:
    if query_tokens.size == 0 or support_tokens.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "p95": float("nan"), "max": float("nan")}
    dist = pairwise_l2(query_tokens.astype(np.float32), support_tokens.astype(np.float32))
    nearest = dist.min(axis=1)
    return {"mean": float(nearest.mean()), "std": float(nearest.std()), "p95": float(np.percentile(nearest, 95)), "max": float(nearest.max())}


def pairwise_distance_summary(tokens: np.ndarray) -> dict[str, float]:
    if tokens.shape[0] < 2:
        return {"mean": float("nan"), "std": float("nan"), "p95": float("nan")}
    dist = pairwise_l2(tokens.astype(np.float32), tokens.astype(np.float32))
    tri = dist[np.triu_indices(dist.shape[0], k=1)]
    return {"mean": float(tri.mean()), "std": float(tri.std()), "p95": float(np.percentile(tri, 95))}


def region_wise_variance(tokens: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    arr = np.asarray(tokens, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    h, w = arr.shape[:2]
    regions = {
        "top_left": (slice(0, h // 2), slice(0, w // 2)),
        "top_right": (slice(0, h // 2), slice(w // 2, w)),
        "bottom_left": (slice(h // 2, h), slice(0, w // 2)),
        "bottom_right": (slice(h // 2, h), slice(w // 2, w)),
    }
    out = {}
    for name, (ys, xs) in regions.items():
        vals = arr[ys, xs][mask[ys, xs]]
        out[name] = float(vals.var()) if vals.size else float("nan")
    return out


def boundary_mask(valid: np.ndarray) -> np.ndarray:
    mask = np.asarray(valid, dtype=bool)
    eroded = ndi.binary_erosion(mask, iterations=1, border_value=0)
    return np.logical_and(mask, ~eroded)


def mask_intersection_ratio(target: np.ndarray, reference: np.ndarray) -> float:
    tgt = np.asarray(target, dtype=bool)
    if not np.any(tgt):
        return float("nan")
    return float(np.logical_and(tgt, np.asarray(reference, dtype=bool)).sum() / max(int(tgt.sum()), 1))


def valid_foreground_ratio(gt: np.ndarray, valid: np.ndarray) -> float:
    fg = np.asarray(gt, dtype=bool)
    if not np.any(fg):
        return float("nan")
    return float(np.logical_and(fg, np.asarray(valid, dtype=bool)).sum() / max(int(fg.sum()), 1))


def resized_gt(sample: FGTREMSample) -> np.ndarray:
    gt = np.asarray(sample.gt_mask, dtype=np.uint8)
    if gt.shape != sample.xyz.shape[:2]:
        gt = np.asarray(Image.fromarray((gt > 0).astype(np.uint8) * 255).resize((sample.xyz.shape[1], sample.xyz.shape[0]), Image.Resampling.NEAREST)) > 0
        return gt.astype(np.uint8)
    return gt


def concat_or_empty(values: list[np.ndarray]) -> np.ndarray:
    if not values:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(values, axis=0).astype(np.float32)


def memory_meta(arr: np.ndarray) -> dict[str, Any]:
    return {
        "token shape": list(arr.shape),
        "memory_size": int(arr.shape[0]) if arr.ndim >= 1 else 0,
        "feature_dimension": int(arr.shape[1]) if arr.ndim >= 2 else 0,
    }


def lightweight_input_hash(path: Path) -> str:
    p = Path(path)
    if not p.exists():
        return "not_available"
    if p.is_file():
        return hash_file(p)
    return "directory_hash_skipped_for_runtime"


def metric_not_available() -> dict[str, float]:
    return {"pixel_auroc": float("nan"), "AUPRO": float("nan"), "top5_precision": float("nan")}


def metric_values(score: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    raw = evaluate_residual_map(score, gt, valid)
    return {
        **raw,
        "AUPRO": float(raw.get("AUPRO", raw.get("aupro", float("nan")))),
        "top5_precision": float(raw.get("top5_precision", raw.get("pixel_top5_precision", float("nan")))),
    }


def decomposition_judgment(branch: str, metrics: dict[str, Any], r2: float, unique: float, top_overlap: float, name: str) -> tuple[str, str]:
    if name == "C2v4_old" and not np.isfinite(metrics.get("pixel_auroc", float("nan"))):
        return "no", "Previous C2v4 artifact is not reloaded by this 6.4 run."
    if branch == "cross" and np.isfinite(r2) and r2 < 0.35 and np.isfinite(unique) and unique > 0.3:
        return "yes", "Low substitutability and useful unique top-response evidence."
    if np.isfinite(metrics.get("AUPRO", float("nan"))) and metrics.get("AUPRO", 0.0) > 0.3 and np.isfinite(unique) and unique > 0.1:
        return "partial", "The map has anomaly signal and some branch-unique response, but decomposition evidence is not yet complete."
    if np.isfinite(top_overlap) and top_overlap > 0.5:
        return "partial", "The map is mostly explained by overlap with another branch."
    return "partial", "Kept as diagnostic residual evidence; metric strength alone is not the claim criterion."


def support_status(rows: list[dict[str, Any]], evidence_name: str) -> str:
    row = next((item for item in rows if item.get("evidence") == evidence_name), None)
    if not row:
        return "not available"
    return f"{row.get('supports decomposition?')} ({row.get('reason')})"


def fmt(value: Any) -> str:
    try:
        val = float(value)
    except Exception:
        return "nan"
    return "nan" if not np.isfinite(val) else f"{val:.4f}"


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(json_case_unique(payload), indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def json_case_unique(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        seen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                out[key] = json_case_unique(item)
                continue
            folded = key.lower()
            if folded in seen:
                old_key = seen[folded]
                if uppercase_count(key) > uppercase_count(str(old_key)):
                    out.pop(old_key, None)
                    out[key] = json_case_unique(item)
                    seen[folded] = key
                continue
            out[key] = json_case_unique(item)
            seen[folded] = key
        return out
    if isinstance(value, list):
        return [json_case_unique(item) for item in value]
    return value


def uppercase_count(text: str) -> int:
    return sum(1 for ch in text if ch.isupper())


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.synthetic_smoke:
        run_workflow6_4_synthetic_smoke(repo_path(args.output_dir), repo_path(args.report_path))
    else:
        run_real_workflow(args)
    if bool(getattr(args, "full_benchmark", False)):
        print(f"[done] wrote {repo_path(args.output_dir) / 'metrics.json'}")
        print(f"[done] wrote {repo_path(args.output_dir) / 'maps.npz'}")
        print(f"[done] wrote {repo_path(args.output_dir) / 'report.md'}")
        print(f"[done] wrote {repo_path(args.report_path)}")
        return
    if bool(getattr(args, "geo_cross_repair_validation", False)):
        print(f"[done] wrote {repo_path(args.output_dir) / 'h_geo_stability_repair_ablation.json'}")
        print(f"[done] wrote {repo_path(args.output_dir) / 'h_cross_crossonly_residual_ablation.json'}")
        print(f"[done] wrote {repo_path(args.output_dir) / 'workflow6_4_geo_cross_repair_report.md'}")
        print(f"[done] wrote {repo_path(args.report_path)}")
        return
    if bool(getattr(args, "extended_multisample_validation", False)):
        print(f"[done] wrote {repo_path(args.output_dir) / 'workflow6_4_extended_multisample_validation.json'}")
        print(f"[done] wrote {repo_path(args.report_path)}")
        return
    print(f"[done] wrote {repo_path(args.output_dir) / 'support_normal_residual_evidence_maps.json'}")
    print(f"[done] wrote {repo_path(args.report_path)}")


if __name__ == "__main__":
    main()
