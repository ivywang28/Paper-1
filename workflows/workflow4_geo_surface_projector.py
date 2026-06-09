from __future__ import annotations

"""
Workflow 4: Geo Local Surface Projector for innovation point 1.

Purpose:
Train a support-only local 3D surface projector, build position-aware normal
surface memory, and output H_geo variants on the same patch grid as H_rgb and
H_cross. The script does not implement image-level fusion, gating, router, or
final anomaly decisions.

Example:
python workflows/workflow4_geo_surface_projector.py \
  --single_input_dir outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe \
  --workflow2_dir outputs/geo_targeted_reconstruction_workflow2_probe \
  --output_dir outputs/workflow4_geo_surface_projector_probe \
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
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "experiments"
for path in (ROOT, EXPERIMENTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from modules.geo_surface_memory import GeoSurfaceMemory
from modules.local_surface_projector import LocalSurfaceProjector, LocalSurfaceProjectorConfig
from run_residual_disentanglement import compute_aupro, normalize_to_uint8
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


FOCUS_CATEGORIES = {"foam", "bagel", "rope", "dowel", "carrot", "potato"}
BASELINE_VARIANTS = ("current_H_geo", "C1_height_depth_residual", "W2_soft_valid_current", "W2_multiscale_component_ensemble")
LEARNED_VARIANTS = (
    "G0_surface_projector_position",
    "G1_surface_projector_global",
    "G2_no_masked_reconstruction",
    "G3_no_augmentation_consistency",
    "G4_no_local_manifold_compactness",
    "G5_depth_only_position",
    "G6_xyz_normal_position",
    "G7_without_valid_mask_handling",
)
ALL_VARIANTS = (*BASELINE_VARIANTS, *LEARNED_VARIANTS)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run support-trained Geo local surface projector workflow.")
    parser.add_argument("--single_input_dir", type=Path, default=Path("outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"))
    parser.add_argument("--workflow2_dir", type=Path, default=Path("outputs/geo_targeted_reconstruction_workflow2_probe"))
    parser.add_argument("--feature_cache", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/workflow4_geo_surface_projector_probe"))
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1])
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--token_dim", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_visuals_per_variant", type=int, default=2)
    parser.add_argument("--save_heatmaps", action="store_true")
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


def resolve_feature_cache(args: argparse.Namespace) -> Path:
    if args.feature_cache is not None:
        return repo_path(args.feature_cache)
    cfg_path = repo_path(args.single_input_dir) / "run_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cache = cfg.get("cache_dir")
        if cache:
            return repo_path(Path(cache))
    return repo_path(args.single_input_dir) / "feature_cache"


def feature_cache_glob(cache_dir: Path, category: str, split: str, defect_type: str, sample_id: str) -> Path | None:
    matches = sorted(cache_dir.glob(f"{category}_{split}_{defect_type}_{sample_id}_*.npz"))
    return matches[0] if matches else None


def load_feature_payload(cache_dir: Path, category: str, split: str, defect_type: str, sample_id: str) -> dict[str, np.ndarray] | None:
    path = feature_cache_glob(cache_dir, category, split, defect_type, sample_id)
    if path is None:
        return None
    with np.load(path) as data:
        return {key: data[key].astype(np.float32) for key in ("rgb_feat", "geo_feat", "patch_gt") if key in data.files}


def row_group(row: dict[str, str]) -> tuple[str, int, int]:
    return row.get("category", ""), safe_int(row.get("k_shot")), safe_int(row.get("repeat_idx"))


def row_sample_key(row: dict[str, str]) -> tuple[str, int, int, str, str]:
    return row.get("category", ""), safe_int(row.get("k_shot")), safe_int(row.get("repeat_idx")), row.get("defect_type", ""), row.get("sample_id", "")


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


def load_maps(row: dict[str, str], input_dir: Path) -> dict[str, np.ndarray] | None:
    npz_path = resolve_output_path(row.get("npz_path", ""), input_dir)
    if not npz_path.exists():
        return None
    with np.load(npz_path) as data:
        return {
            "H_rgb": data["R_rgb"].astype(np.float32),
            "H_geo": data["R_geo"].astype(np.float32),
            "H_cross": data["R_cross"].astype(np.float32),
            "gt_mask": data["gt_mask"].astype(np.uint8),
            "valid_mask": data["valid_mask"].astype(bool),
            "rgb_image": data["rgb_image"].astype(np.uint8),
            "xyz_vis": data["xyz_vis"].astype(np.float32),
        }


def load_workflow2_index(workflow2_dir: Path) -> dict[tuple[str, int, int, str, str], str]:
    rows = read_csv(workflow2_dir / "workflow2_geo_sample_metrics.csv") if (workflow2_dir / "workflow2_geo_sample_metrics.csv").exists() else []
    index = {}
    for row in rows:
        if row.get("variant") == "W2_current_H_geo":
            index[row_sample_key(row)] = row.get("workflow2_npz_path", "")
    return index


def workflow2_maps(row: dict[str, str], workflow2_index: dict[tuple[str, int, int, str, str], str], fallback: np.ndarray) -> dict[str, np.ndarray]:
    path_txt = workflow2_index.get(row_sample_key(row), "")
    path = Path(path_txt)
    if path_txt and not path.is_absolute():
        path = ROOT / path
    out = {
        "C1_height_depth_residual": fallback,
        "W2_soft_valid_current": fallback,
        "W2_multiscale_component_ensemble": fallback,
    }
    if path.exists():
        with np.load(path) as data:
            for key in out:
                if key in data.files:
                    out[key] = data[key].astype(np.float32)
    return out


def variant_configs(token_dim: int, seed: int) -> dict[str, tuple[LocalSurfaceProjectorConfig, str, bool]]:
    base = dict(token_dim=token_dim, seed=seed)
    return {
        "G0_surface_projector_position": (LocalSurfaceProjectorConfig(**base), "position", True),
        "G1_surface_projector_global": (LocalSurfaceProjectorConfig(**base), "global", True),
        "G2_no_masked_reconstruction": (LocalSurfaceProjectorConfig(**base, masked_reconstruction=False), "position", True),
        "G3_no_augmentation_consistency": (LocalSurfaceProjectorConfig(**base, augmentation_consistency=False), "position", True),
        "G4_no_local_manifold_compactness": (LocalSurfaceProjectorConfig(**base, manifold_compactness=False), "position", True),
        "G5_depth_only_position": (LocalSurfaceProjectorConfig(**base, depth_only=True), "position", True),
        "G6_xyz_normal_position": (LocalSurfaceProjectorConfig(**base, xyz_normal_only=True), "position", True),
        "G7_without_valid_mask_handling": (LocalSurfaceProjectorConfig(**base), "position", False),
    }


def metric_for_map(scores: np.ndarray, maps: dict[str, np.ndarray], image_label: int) -> dict[str, float]:
    valid = maps["valid_mask"].astype(bool)
    gt = maps["gt_mask"].astype(np.uint8)
    return {
        "image_score_mean": aggregate_image_score(scores, valid, "mean"),
        "image_score_valid_top5": aggregate_image_score(scores, valid, "valid_top5"),
        "sample_pixel_auroc": pixel_auroc(scores, gt, valid),
        "top5_precision": gt_topk_precision(scores, gt, valid, 0.05) if image_label == 1 else float("nan"),
        "normal_false_response": aggregate_image_score(scores, valid, "valid_top5") if image_label == 0 else float("nan"),
    }


def save_npz(sample_dir: Path, maps: dict[str, np.ndarray], variants: dict[str, np.ndarray], z_geo: np.ndarray | None) -> Path:
    sample_dir.mkdir(parents=True, exist_ok=True)
    path = sample_dir / "workflow4_geo_surface_maps.npz"
    payload = {
        **variants,
        "H_rgb": maps["H_rgb"],
        "H_cross": maps["H_cross"],
        "gt_mask": maps["gt_mask"],
        "valid_mask": maps["valid_mask"],
        "rgb_image": maps["rgb_image"],
        "xyz_vis": maps["xyz_vis"],
    }
    if z_geo is not None:
        payload["z_geo_G0_surface_projector_position"] = z_geo.astype(np.float32)
    np.savez_compressed(path, **payload)
    return path


def collect_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    input_dir = repo_path(args.single_input_dir)
    workflow2_dir = repo_path(args.workflow2_dir)
    output_dir = repo_path(args.output_dir)
    cache_dir = resolve_feature_cache(args)
    rows = read_csv(input_dir / "residual_samples.csv")
    grouped = group_rows(rows, set(args.k_shots), args.max_samples)
    workflow2_index = load_workflow2_index(workflow2_dir)
    records: list[dict[str, Any]] = []
    configs = variant_configs(args.token_dim, args.seed)

    for (category, k_shot, repeat_idx), parts in sorted(grouped.items(), key=lambda item: str(item[0])):
        support_ids = [sid for sid in str(parts[0].get("support_samples", "")).split(";") if sid]
        support_payloads = [load_feature_payload(cache_dir, category, "train", "good", sid) for sid in support_ids]
        support_payloads = [p for p in support_payloads if p is not None and "geo_feat" in p]
        if not support_payloads:
            continue
        support_geo = np.stack([p["geo_feat"] for p in support_payloads]).astype(np.float32)
        support_valid_default = LocalSurfaceProjector.valid_from_geo_features(support_geo)
        trained = {}
        for variant, (cfg, memory_mode, use_valid) in configs.items():
            support_valid = support_valid_default if use_valid else np.ones(support_valid_default.shape, dtype=bool)
            projector = LocalSurfaceProjector.fit(support_geo, support_valid, args.grid, cfg)
            support_tokens = projector.transform(support_geo)
            memory = GeoSurfaceMemory.fit(support_tokens, support_valid, args.grid, mode=memory_mode, k_neighbors=1, neighbor_radius=1 if memory_mode == "position" else 0)
            trained[variant] = (projector, memory, support_valid)

        for row in parts:
            maps = load_maps(row, input_dir)
            payload = load_feature_payload(cache_dir, category, "test", row.get("defect_type", ""), row.get("sample_id", ""))
            if maps is None or payload is None or "geo_feat" not in payload:
                continue
            label = safe_int(row.get("image_label"))
            variants: dict[str, np.ndarray] = {"current_H_geo": maps["H_geo"].astype(np.float32)}
            variants.update(workflow2_maps(row, workflow2_index, maps["H_geo"].astype(np.float32)))
            z_geo_main = None
            query_valid = maps["valid_mask"].reshape(-1).astype(bool)
            for variant, (projector, memory, _support_valid) in trained.items():
                z_geo = projector.transform(payload["geo_feat"])
                score = memory.score(z_geo, query_valid).reshape(args.grid, args.grid)
                variants[variant] = score
                if variant == "G0_surface_projector_position":
                    z_geo_main = z_geo
            sample_dir = output_dir / "samples" / category / f"k{k_shot}" / f"repeat_{repeat_idx}" / f"{row.get('defect_type')}_{row.get('sample_id')}"
            npz_path = save_npz(sample_dir, maps, variants, z_geo_main)
            for variant, scores in variants.items():
                rec = {
                    "category": category,
                    "k_shot": k_shot,
                    "repeat_idx": repeat_idx,
                    "seed": row.get("seed", ""),
                    "defect_type": row.get("defect_type", ""),
                    "sample_id": row.get("sample_id", ""),
                    "image_label": label,
                    "variant": variant,
                    "variant_group": "baseline" if variant in BASELINE_VARIANTS else "learned_projector",
                    "workflow4_npz_path": str(npz_path),
                    "support_samples": ";".join(support_ids),
                }
                rec.update(metric_for_map(scores, maps, label))
                if variant in trained:
                    rec.update({f"train_{k}": v for k, v in trained[variant][0].diagnostics.items()})
                records.append(rec)
    return records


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
                gt = np.stack([load_npz_array(Path(str(p["workflow4_npz_path"])), "gt_mask") for p in vparts])
                valid = np.stack([load_npz_array(Path(str(p["workflow4_npz_path"])), "valid_mask").astype(bool) for p in vparts])
                mask = valid.reshape(-1).astype(bool)
                row = {
                    "scope": scope,
                    "variant": variant,
                    "variant_group": "baseline" if variant in BASELINE_VARIANTS else "learned_projector",
                    "n_samples": len(vparts),
                    "image_auroc": safe_auroc([safe_int(p.get("image_label")) for p in vparts], [safe_float(p.get("image_score_valid_top5")) for p in vparts]),
                    "pixel_auroc": safe_auroc(gt.reshape(-1)[mask], scores.reshape(-1)[mask]),
                    "aupro": compute_aupro(gt, scores, valid),
                    "top5_precision": finite_mean(safe_float(p.get("top5_precision")) for p in vparts if safe_int(p.get("image_label")) == 1),
                    "normal_false_response": finite_mean(safe_float(p.get("normal_false_response")) for p in vparts if safe_int(p.get("image_label")) == 0),
                    "normal_score_mean": finite_mean(safe_float(p.get("image_score_valid_top5")) for p in vparts if safe_int(p.get("image_label")) == 0),
                    "anomaly_score_mean": finite_mean(safe_float(p.get("image_score_valid_top5")) for p in vparts if safe_int(p.get("image_label")) == 1),
                }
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
    with np.load(Path(str(record["workflow4_npz_path"]))) as data:
        return data[variant].astype(np.float32)


def finite_mean(values) -> float:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float32)
    return float(vals.mean()) if vals.size else float("nan")


def table_lines(rows: list[dict[str, Any]], cols: list[str], limit: int | None = None) -> list[str]:
    selected = rows[:limit] if limit else rows
    out = ["|" + "|".join(cols) + "|", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in selected:
        vals = []
        for col in cols:
            val = row.get(col, "")
            vals.append(f"{val:.4f}" if isinstance(val, float) and np.isfinite(val) else str(val))
        out.append("|" + "|".join(vals) + "|")
    return out


def save_heatmaps(args: argparse.Namespace, records: list[dict[str, Any]], summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not args.save_heatmaps:
        return []
    output_dir = repo_path(args.output_dir)
    overall = [r for r in summary_rows if r.get("scope") == "overall"]
    best = sorted(overall, key=lambda r: safe_float(r.get("pixel_auroc")), reverse=True)[:3]
    variants = [r["variant"] for r in best] + ["current_H_geo", "G0_surface_projector_position"]
    saved = []
    for variant in dict.fromkeys(variants):
        vparts = [r for r in records if r["variant"] == variant]
        anomaly = [r for r in vparts if safe_int(r.get("image_label")) == 1]
        normal = [r for r in vparts if safe_int(r.get("image_label")) == 0]
        choices = sorted(anomaly, key=lambda r: safe_float(r.get("top5_precision")), reverse=True)[: args.max_visuals_per_variant]
        choices += sorted(normal, key=lambda r: safe_float(r.get("normal_false_response")), reverse=True)[: args.max_visuals_per_variant]
        for rec in choices:
            with np.load(Path(str(rec["workflow4_npz_path"]))) as data:
                panels = [
                    ("RGB", data["rgb_image"].astype(np.uint8)),
                    ("Depth", data["xyz_vis"].astype(np.float32)),
                    ("GT", data["gt_mask"].astype(np.float32)),
                    ("H_rgb", data["H_rgb"].astype(np.float32)),
                    (variant, data[variant].astype(np.float32)),
                    ("H_cross", data["H_cross"].astype(np.float32)),
                    ("Top5", topk_mask(data[variant].astype(np.float32), data["valid_mask"].astype(bool), 0.05).astype(np.float32)),
                ]
            out = output_dir / "case_visualizations" / variant / f"{rec['category']}_{rec['defect_type']}_{rec['sample_id']}_label{rec['image_label']}.png"
            draw_panel(panels, out)
            saved.append({"variant": variant, "category": rec["category"], "path": str(out)})
    return saved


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


def draw_panel(panels: list[tuple[str, np.ndarray]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    size = 160
    pad = 24
    canvas = Image.new("RGB", (len(panels) * size, size + pad), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, arr) in enumerate(panels):
        image = to_pil(arr).resize((size, size), Image.Resampling.NEAREST)
        canvas.paste(image, (idx * size, pad))
        draw.text((idx * size + 4, 4), title[:24], fill=(0, 0, 0))
    canvas.save(out)


def to_pil(arr: np.ndarray) -> Image.Image:
    a = np.asarray(arr)
    if a.ndim == 3:
        return Image.fromarray(a.astype(np.uint8), mode="RGB")
    return Image.fromarray(normalize_to_uint8(a)).convert("RGB")


def write_report(args: argparse.Namespace, summary_rows: list[dict[str, Any]], delta_rows: list[dict[str, Any]], visual_rows: list[dict[str, Any]]) -> None:
    output_dir = repo_path(args.output_dir)
    overall = [r for r in summary_rows if r.get("scope") == "overall"]
    focus = [r for r in summary_rows if r.get("scope") == "category" and str(r.get("category")) in FOCUS_CATEGORIES]
    best = max(overall, key=lambda r: safe_float(r.get("pixel_auroc"))) if overall else {}
    g0 = next((r for r in overall if r.get("variant") == "G0_surface_projector_position"), {})
    lines = [
        "# Workflow 4 Geo Surface Projector Report",
        "",
        "## Scope",
        "",
        "This workflow stays inside innovation point 1. It learns local 3D surface tokens from normal support data and outputs H_geo residual maps only.",
        "",
        "## Overall Metrics",
        "",
        *table_lines(overall, ["variant", "pixel_auroc", "aupro", "top5_precision", "normal_false_response", "image_auroc"]),
        "",
        "## Delta Versus Current H_geo",
        "",
        *table_lines(delta_rows, ["variant", "delta_pixel_auroc", "delta_aupro", "delta_top5_precision", "delta_normal_false_response"]),
        "",
        "## Focus Categories",
        "",
        *table_lines(focus, ["category", "variant", "pixel_auroc", "aupro", "top5_precision", "normal_false_response"], limit=80),
        "",
        "## Judgment",
        "",
        f"- Best Geo variant: `{best.get('variant', '')}` with pixel={safe_float(best.get('pixel_auroc')):.4f}, AUPRO={safe_float(best.get('aupro')):.4f}, top5={safe_float(best.get('top5_precision')):.4f}.",
        f"- Main learned projector G0: pixel={safe_float(g0.get('pixel_auroc')):.4f}, AUPRO={safe_float(g0.get('aupro')):.4f}, top5={safe_float(g0.get('top5_precision')):.4f}.",
        f"- First target reached: {'yes' if safe_float(best.get('pixel_auroc')) >= 0.80 and safe_float(best.get('aupro')) >= 0.55 and safe_float(best.get('top5_precision')) >= 0.14 else 'no'}.",
        f"- Case visualizations saved: {len(visual_rows)} PNG files.",
        "",
        "## Saved Artifacts",
        "",
        "- workflow4_geo_sample_metrics.csv",
        "- workflow4_geo_summary.csv",
        "- workflow4_geo_delta_vs_current.csv",
        "- workflow4_geo_case_visualizations.csv",
    ]
    (output_dir / "workflow4_geo_surface_projector_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def delta_vs_current(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    overall = [r for r in summary_rows if r.get("scope") == "overall"]
    current = next((r for r in overall if r.get("variant") == "current_H_geo"), {})
    rows = []
    for row in overall:
        rows.append(
            {
                "variant": row.get("variant"),
                "delta_pixel_auroc": safe_float(row.get("pixel_auroc")) - safe_float(current.get("pixel_auroc")),
                "delta_aupro": safe_float(row.get("aupro")) - safe_float(current.get("aupro")),
                "delta_top5_precision": safe_float(row.get("top5_precision")) - safe_float(current.get("top5_precision")),
                "delta_normal_false_response": safe_float(row.get("normal_false_response")) - safe_float(current.get("normal_false_response")),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = collect_records(args)
    summary_rows = summarize(records)
    delta_rows = delta_vs_current(summary_rows)
    visual_rows = save_heatmaps(args, records, summary_rows)
    write_csv(output_dir / "workflow4_geo_sample_metrics.csv", records)
    write_csv(output_dir / "workflow4_geo_summary.csv", summary_rows)
    write_csv(output_dir / "workflow4_geo_delta_vs_current.csv", delta_rows)
    write_csv(output_dir / "workflow4_geo_case_visualizations.csv", visual_rows)
    (output_dir / "workflow4_run_config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    write_report(args, summary_rows, delta_rows, visual_rows)
    print(f"[done] wrote {output_dir / 'workflow4_geo_summary.csv'}")
    print(f"[done] wrote {output_dir / 'workflow4_geo_surface_projector_report.md'}")


if __name__ == "__main__":
    main()
