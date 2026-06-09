from __future__ import annotations

"""
Analyze whether RGB, 3D and cross-modal residual evidence maps are decoupled.

This script reads outputs from experiments/run_residual_disentanglement.py and
validates the first innovation from four angles: independent branch metrics,
heatmap correlation/top-k overlap, cross-residual independence, and multi-source
complementarity.

Example:
python experiments/analyze_residual_decoupling.py \
  --input_dir outputs/residual_disentanglement_dinov2_surface_adapter_vfilter \
  --output_dir outputs/residual_decoupling_analysis_dinov2_vfilter

Fast smoke example:
python experiments/analyze_residual_decoupling.py \
  --input_dir outputs/residual_disentanglement_smoke \
  --output_dir outputs/residual_decoupling_analysis_smoke \
  --max_samples 20
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score

EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from run_residual_disentanglement import normalize_to_uint8  # noqa: E402

BRANCHES = ("rgb", "geo", "cross")
BRANCH_ARRAYS = {"rgb": "R_rgb", "geo": "R_geo", "cross": "R_cross"}
BRANCH_SCORE_COLS = {"rgb": "R_rgb_topk", "geo": "R_geo_topk", "cross": "R_cross_topk"}
PAIR_NAMES = (("rgb", "geo"), ("rgb", "cross"), ("geo", "cross"))
COMBOS = {
    "rgb": ("rgb",),
    "geo": ("geo",),
    "cross": ("cross",),
    "rgb_geo": ("rgb", "geo"),
    "rgb_cross": ("rgb", "cross"),
    "geo_cross": ("geo", "cross"),
    "rgb_geo_cross": ("rgb", "geo", "cross"),
}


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
    val = safe_float(value, float(default))
    if not np.isfinite(val):
        return default
    return int(val)


def safe_auroc(labels: Iterable[int], scores: Iterable[float]) -> float:
    y = np.asarray(list(labels), dtype=np.uint8)
    s = np.asarray(list(scores), dtype=np.float32)
    finite = np.isfinite(s)
    y = y[finite]
    s = s[finite]
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def safe_corr(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if valid is not None:
        mask &= valid.astype(bool)
    av = a[mask].astype(np.float64)
    bv = b[mask].astype(np.float64)
    if av.size < 2 or float(av.std()) <= 1e-12 or float(bv.std()) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(av, bv)[0, 1])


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


def topk_overlap(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None, topk_ratio: float = 0.05) -> float:
    ma = topk_mask(a, valid, topk_ratio)
    mb = topk_mask(b, valid, topk_ratio)
    denom = int(min(ma.sum(), mb.sum()))
    if denom == 0:
        return float("nan")
    return float((ma & mb).sum() / denom)


def gt_topk_overlap(scores: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None, topk_ratio: float = 0.05) -> float:
    top = topk_mask(scores, valid, topk_ratio)
    if int(top.sum()) == 0:
        return float("nan")
    return float((top & gt.astype(bool)).sum() / max(int(top.sum()), 1))


def pixel_auroc(scores: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None) -> float:
    mask = np.isfinite(scores)
    if valid is not None:
        mask &= valid.astype(bool)
    return safe_auroc(gt.astype(np.uint8)[mask], scores.astype(np.float32)[mask])


def robust_z(values: np.ndarray) -> np.ndarray:
    vals = values.astype(np.float32, copy=False)
    finite = np.isfinite(vals)
    if not finite.any():
        return np.zeros_like(vals, dtype=np.float32)
    med = float(np.median(vals[finite]))
    mad = float(np.median(np.abs(vals[finite] - med)))
    scale = max(1.4826 * mad, float(vals[finite].std()), 1e-6)
    out = (vals - med) / scale
    out[~finite] = 0.0
    return out.astype(np.float32)


def linear_predict_r2(target: np.ndarray, predictors: list[np.ndarray], valid: np.ndarray | None = None) -> float:
    mask = np.isfinite(target)
    for pred in predictors:
        mask &= np.isfinite(pred)
    if valid is not None:
        mask &= valid.astype(bool)
    y = target[mask].astype(np.float64).reshape(-1)
    if y.size < len(predictors) + 2 or float(y.std()) <= 1e-12:
        return float("nan")
    x = np.stack([pred[mask].astype(np.float64).reshape(-1) for pred in predictors], axis=1)
    x = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    y_hat = x @ coef
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - float(y.mean())) ** 2))
    if ss_tot <= 1e-12:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def resolve_output_path(raw: str, input_dir: Path) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    for candidate in (input_dir / path, input_dir.parent / path, input_dir.parent.parent / path):
        if candidate.exists():
            return candidate
    return path


def finite_mean(values: list[float]) -> float:
    vals = np.asarray(values, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(vals.mean())


def finite_std(values: list[float]) -> float:
    vals = np.asarray(values, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size <= 1:
        return 0.0 if vals.size == 1 else float("nan")
    return float(vals.std(ddof=0))


def aggregate_rows(rows: list[dict[str, Any]], group_fields: list[str], value_fields: list[str], scope: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(field, "") for field in group_fields)].append(row)
    out: list[dict[str, Any]] = []
    for key, parts in sorted(grouped.items()):
        record: dict[str, Any] = {"scope": scope, "n": len(parts)}
        record.update(dict(zip(group_fields, key)))
        for field in value_fields:
            vals = [safe_float(row.get(field)) for row in parts]
            record[f"{field}_mean"] = finite_mean(vals)
            record[f"{field}_std"] = finite_std(vals)
        out.append(record)
    return out


def summarize_branch_metrics(metrics_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    typed = [
        {
            "category": row.get("category", ""),
            "k_shot": safe_int(row.get("k_shot")),
            "repeat_idx": safe_int(row.get("repeat_idx")),
            "branch": row.get("branch", ""),
            "image_auroc": safe_float(row.get("image_auroc")),
            "pixel_auroc": safe_float(row.get("pixel_auroc")),
            "aupro": safe_float(row.get("aupro")),
        }
        for row in metrics_rows
    ]
    value_fields = ["image_auroc", "pixel_auroc", "aupro"]
    out: list[dict[str, Any]] = []
    out.extend(aggregate_rows(typed, ["branch"], value_fields, "overall"))
    out.extend(aggregate_rows(typed, ["category", "branch"], value_fields, "category"))
    out.extend(aggregate_rows(typed, ["k_shot", "branch"], value_fields, "k_shot"))
    return out


def load_npz_maps(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path) as data:
        maps = {name: data[array_name].astype(np.float32) for name, array_name in BRANCH_ARRAYS.items()}
        maps["gt_mask"] = data["gt_mask"].astype(np.uint8)
        maps["valid_mask"] = data["valid_mask"].astype(bool) if "valid_mask" in data.files else np.ones(maps["gt_mask"].shape, dtype=bool)
        if "rgb_image" in data.files:
            maps["rgb_image"] = data["rgb_image"]
        if "xyz_vis" in data.files:
            maps["xyz_vis"] = data["xyz_vis"]
    return maps


def analyze_manifest_heatmaps(
    manifest_path: Path,
    input_dir: Path,
    topk_ratio: float = 0.05,
    max_samples: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    heatmap_rows: list[dict[str, Any]] = []
    cross_rows: list[dict[str, Any]] = []
    processed = 0
    for row in read_csv(manifest_path):
        if max_samples is not None and processed >= max_samples:
            break
        npz_path = resolve_output_path(row.get("npz_path", ""), input_dir)
        if not npz_path.exists():
            continue
        maps = load_npz_maps(npz_path)
        valid = maps["valid_mask"].astype(bool)
        gt = maps["gt_mask"].astype(np.uint8)
        meta = {
            "dataset": row.get("dataset", ""),
            "category": row.get("category", ""),
            "k_shot": safe_int(row.get("k_shot")),
            "repeat_idx": safe_int(row.get("repeat_idx")),
            "seed": safe_int(row.get("seed")),
            "defect_type": row.get("defect_type", ""),
            "sample_id": row.get("sample_id", ""),
            "image_label": safe_int(row.get("image_label")),
            "npz_path": str(npz_path),
        }
        heat: dict[str, Any] = dict(meta)
        for a, b in PAIR_NAMES:
            heat[f"{a}_{b}_corr"] = safe_corr(maps[a], maps[b], valid)
            heat[f"{a}_{b}_topk_overlap"] = topk_overlap(maps[a], maps[b], valid, topk_ratio)
        for branch in BRANCHES:
            heat[f"{branch}_gt_topk_overlap"] = gt_topk_overlap(maps[branch], gt, valid, topk_ratio)
            heat[f"{branch}_pixel_auroc_sample"] = pixel_auroc(maps[branch], gt, valid)
        heatmap_rows.append(heat)

        rgb_z = robust_z(maps["rgb"])
        geo_z = robust_z(maps["geo"])
        cross_z = robust_z(maps["cross"])
        cross: dict[str, Any] = dict(meta)
        cross["cross_corr_with_rgb_plus_geo"] = safe_corr(cross_z, rgb_z + geo_z, valid)
        cross["cross_linear_r2_from_rgb_geo"] = linear_predict_r2(cross_z, [rgb_z, geo_z], valid)
        cross["cross_rgb_corr"] = safe_corr(cross_z, rgb_z, valid)
        cross["cross_geo_corr"] = safe_corr(cross_z, geo_z, valid)
        cross_rows.append(cross)
        processed += 1
    return heatmap_rows, cross_rows


def summarize_heatmap_rows(heatmap_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    value_fields: list[str] = []
    for a, b in PAIR_NAMES:
        value_fields.extend([f"{a}_{b}_corr", f"{a}_{b}_topk_overlap"])
    for branch in BRANCHES:
        value_fields.extend([f"{branch}_gt_topk_overlap", f"{branch}_pixel_auroc_sample"])
    out: list[dict[str, Any]] = []
    out.extend(aggregate_rows(heatmap_rows, [], value_fields, "overall"))
    out.extend(aggregate_rows(heatmap_rows, ["category"], value_fields, "category"))
    out.extend(aggregate_rows(heatmap_rows, ["k_shot"], value_fields, "k_shot"))
    return out


def summarize_cross_rows(cross_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    value_fields = ["cross_corr_with_rgb_plus_geo", "cross_linear_r2_from_rgb_geo", "cross_rgb_corr", "cross_geo_corr"]
    out: list[dict[str, Any]] = []
    out.extend(aggregate_rows(cross_rows, [], value_fields, "overall"))
    out.extend(aggregate_rows(cross_rows, ["category"], value_fields, "category"))
    out.extend(aggregate_rows(cross_rows, ["k_shot"], value_fields, "k_shot"))
    return out


def grouped_sample_rows(sample_rows: list[dict[str, str]]) -> dict[tuple[str, int, int], list[dict[str, Any]]]:
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in sample_rows:
        typed = dict(row)
        typed["category"] = row.get("category", "")
        typed["k_shot"] = safe_int(row.get("k_shot"))
        typed["repeat_idx"] = safe_int(row.get("repeat_idx"))
        typed["image_label"] = safe_int(row.get("image_label"))
        for branch, col in BRANCH_SCORE_COLS.items():
            typed[f"{branch}_score"] = safe_float(row.get(col))
        groups[(typed["category"], typed["k_shot"], typed["repeat_idx"])].append(typed)
    return groups


def compute_fusion_metrics(sample_rows: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    run_rows: list[dict[str, Any]] = []
    scored_samples: list[dict[str, Any]] = []
    for (category, k_shot, repeat_idx), rows in grouped_sample_rows(sample_rows).items():
        labels = np.asarray([row["image_label"] for row in rows], dtype=np.uint8)
        branch_z = {
            branch: robust_z(np.asarray([row[f"{branch}_score"] for row in rows], dtype=np.float32))
            for branch in BRANCHES
        }
        for idx, row in enumerate(rows):
            enriched = dict(row)
            for branch in BRANCHES:
                enriched[f"{branch}_z"] = float(branch_z[branch][idx])
            scored_samples.append(enriched)
        for combo_name, combo_branches in COMBOS.items():
            score = np.mean(np.stack([branch_z[b] for b in combo_branches], axis=0), axis=0)
            run_rows.append(
                {
                    "scope": "run",
                    "category": category,
                    "k_shot": k_shot,
                    "repeat_idx": repeat_idx,
                    "combo": combo_name,
                    "branches": "+".join(combo_branches),
                    "image_auroc": safe_auroc(labels, score),
                    "n_images": len(rows),
                }
            )
    agg_rows: list[dict[str, Any]] = list(run_rows)
    agg_rows.extend(aggregate_rows(run_rows, ["combo", "branches"], ["image_auroc"], "overall"))
    agg_rows.extend(aggregate_rows(run_rows, ["category", "combo", "branches"], ["image_auroc"], "category"))
    agg_rows.extend(aggregate_rows(run_rows, ["k_shot", "combo", "branches"], ["image_auroc"], "k_shot"))
    return agg_rows, scored_samples


def mine_complementary_samples(scored_samples: list[dict[str, Any]], max_rows: int = 200) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in scored_samples:
        if safe_int(row.get("image_label")) != 1:
            continue
        rgb_z = safe_float(row.get("rgb_z"))
        geo_z = safe_float(row.get("geo_z"))
        cross_z = safe_float(row.get("cross_z"))
        cases = [
            ("rgb_low_geo_high", geo_z - rgb_z, geo_z),
            ("rgb_low_cross_high", cross_z - rgb_z, cross_z),
            ("rgb_geo_low_cross_high", cross_z - max(rgb_z, geo_z), cross_z),
        ]
        for case, margin, responder in cases:
            if np.isfinite(margin) and margin > 0.75 and responder > 0.5:
                rows.append(
                    {
                        "case_type": case,
                        "margin": float(margin),
                        "category": row.get("category", ""),
                        "k_shot": safe_int(row.get("k_shot")),
                        "repeat_idx": safe_int(row.get("repeat_idx")),
                        "defect_type": row.get("defect_type", ""),
                        "sample_id": row.get("sample_id", ""),
                        "rgb_z": rgb_z,
                        "geo_z": geo_z,
                        "cross_z": cross_z,
                        "npz_path": row.get("npz_path", ""),
                        "rgb_png": row.get("rgb_png", ""),
                        "xyz_png": row.get("xyz_png", ""),
                    }
                )
    rows.sort(key=lambda r: safe_float(r.get("margin")), reverse=True)
    return rows[:max_rows]


def candidate_target_branch(case_type: str) -> str:
    if case_type == "rgb_low_geo_high":
        return "geo"
    return "cross"


def evaluate_complementary_candidates(
    candidate_rows: list[dict[str, Any]],
    input_dir: Path,
    topk_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    unique: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for cand in candidate_rows:
        npz_path = resolve_output_path(str(cand.get("npz_path", "")), input_dir)
        if not npz_path.exists():
            continue
        maps = load_npz_maps(npz_path)
        gt = maps["gt_mask"].astype(np.uint8)
        valid = maps["valid_mask"].astype(bool)
        case_type = str(cand.get("case_type", ""))
        target = candidate_target_branch(case_type)
        record: dict[str, Any] = {
            "case_type": case_type,
            "target_branch": target,
            "category": cand.get("category", ""),
            "k_shot": safe_int(cand.get("k_shot")),
            "repeat_idx": safe_int(cand.get("repeat_idx")),
            "defect_type": cand.get("defect_type", ""),
            "sample_id": cand.get("sample_id", ""),
            "margin": safe_float(cand.get("margin")),
            "npz_path": str(npz_path),
        }
        for branch in BRANCHES:
            record[f"{branch}_gt_topk_precision"] = gt_topk_overlap(maps[branch], gt, valid, topk_ratio)
            record[f"{branch}_pixel_auroc"] = pixel_auroc(maps[branch], gt, valid)
        target_precision = safe_float(record.get(f"{target}_gt_topk_precision"))
        target_auc = safe_float(record.get(f"{target}_pixel_auroc"))
        rgb_precision = safe_float(record.get("rgb_gt_topk_precision"))
        rgb_auc = safe_float(record.get("rgb_pixel_auroc"))
        record["target_beats_rgb_precision"] = int(np.isfinite(target_precision) and np.isfinite(rgb_precision) and target_precision > rgb_precision)
        record["target_beats_rgb_auc"] = int(np.isfinite(target_auc) and np.isfinite(rgb_auc) and target_auc > rgb_auc)
        record["target_true_positive"] = int(
            np.isfinite(target_precision)
            and np.isfinite(target_auc)
            and target_precision > max(rgb_precision, 0.0)
            and target_auc > 0.5
        )
        rows.append(record)
        if record["target_true_positive"]:
            key = (
                str(record["category"]),
                str(record["defect_type"]),
                str(record["sample_id"]),
                str(record["target_branch"]),
            )
            prev = unique.get(key)
            if prev is None or safe_float(record.get("margin")) > safe_float(prev.get("margin")):
                unique[key] = record

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in unique.values():
        grouped[(str(row.get("category", "")), str(row.get("target_branch", "")))].append(row)
    summary: list[dict[str, Any]] = []
    for (category, target), parts in sorted(grouped.items()):
        summary.append(
            {
                "category": category,
                "target_branch": target,
                "unique_true_positive_samples": len(parts),
                "mean_target_gt_topk_precision": finite_mean([safe_float(p.get(f"{target}_gt_topk_precision")) for p in parts]),
                "mean_target_pixel_auroc": finite_mean([safe_float(p.get(f"{target}_pixel_auroc")) for p in parts]),
            }
        )
    overall_by_branch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in unique.values():
        overall_by_branch[str(row.get("target_branch", ""))].append(row)
    for target, parts in sorted(overall_by_branch.items()):
        summary.append(
            {
                "category": "OVERALL",
                "target_branch": target,
                "unique_true_positive_samples": len(parts),
                "mean_target_gt_topk_precision": finite_mean([safe_float(p.get(f"{target}_gt_topk_precision")) for p in parts]),
                "mean_target_pixel_auroc": finite_mean([safe_float(p.get(f"{target}_pixel_auroc")) for p in parts]),
            }
        )
    return rows, summary


def panel_from_array(arr: np.ndarray, size: int = 160, rgb: bool = False) -> Image.Image:
    if rgb:
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    else:
        img = Image.fromarray(normalize_to_uint8(arr), mode="L").convert("RGB")
    return img.resize((size, size), Image.Resampling.NEAREST if not rgb else Image.Resampling.BICUBIC)


def save_contact_sheet(npz_path: Path, out_path: Path, title: str) -> bool:
    if not npz_path.exists():
        return False
    with np.load(npz_path) as data:
        rgb = data["rgb_image"] if "rgb_image" in data.files else np.zeros((*data["R_rgb"].shape, 3), dtype=np.uint8)
        xyz = data["xyz_vis"] if "xyz_vis" in data.files else np.zeros(data["R_rgb"].shape, dtype=np.float32)
        panels = [
            ("RGB", panel_from_array(rgb, rgb=True)),
            ("Depth", panel_from_array(xyz)),
            ("GT", panel_from_array(data["gt_mask"])),
            ("Valid", panel_from_array(data["valid_mask"].astype(np.float32))),
            ("R_rgb", panel_from_array(data["R_rgb"])),
            ("R_geo", panel_from_array(data["R_geo"])),
            ("R_cross", panel_from_array(data["R_cross"])),
        ]
    label_h = 24
    title_h = 28
    w = 160 * len(panels)
    h = 160 + label_h + title_h
    sheet = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), title[:160], fill=(0, 0, 0))
    for idx, (label, img) in enumerate(panels):
        x = idx * 160
        sheet.paste(img, (x, title_h))
        draw.text((x + 4, title_h + 162), label, fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return True



def save_gt_true_positive_visualizations(
    gt_rows: list[dict[str, Any]],
    input_dir: Path,
    output_dir: Path,
) -> list[dict[str, Any]]:
    visual_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in gt_rows:
        if safe_int(row.get("target_true_positive")) != 1:
            continue
        key = (
            str(row.get("category", "")),
            str(row.get("defect_type", "")),
            str(row.get("sample_id", "")),
            str(row.get("target_branch", "")),
        )
        if key in seen:
            continue
        seen.add(key)
        npz_path = resolve_output_path(str(row.get("npz_path", "")), input_dir)
        target = str(row.get("target_branch", ""))
        out_path = (
            output_dir
            / "gt_true_positive_visualizations"
            / target
            / f"{row.get('category','cat')}_{row.get('defect_type','defect')}_{row.get('sample_id','id')}.png"
        )
        title = (
            f"{target} TP {row.get('category','')} {row.get('defect_type','')} {row.get('sample_id','')} "
            f"precision={safe_float(row.get(target + '_gt_topk_precision')):.3f} "
            f"auc={safe_float(row.get(target + '_pixel_auroc')):.3f}"
        )
        if save_contact_sheet(npz_path, out_path, title):
            visual_rows.append(
                {
                    "target_branch": target,
                    "category": row.get("category", ""),
                    "defect_type": row.get("defect_type", ""),
                    "sample_id": row.get("sample_id", ""),
                    "source_npz": str(npz_path),
                    "visual_path": str(out_path),
                }
            )
    return visual_rows
def save_visual_examples(
    sample_rows: list[dict[str, str]],
    complementary_rows: list[dict[str, Any]],
    input_dir: Path,
    output_dir: Path,
    examples_per_category: int,
) -> list[dict[str, Any]]:
    visual_rows: list[dict[str, Any]] = []
    by_category_label: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in sample_rows:
        by_category_label[(row.get("category", ""), safe_int(row.get("image_label")))].append(row)
    for (category, label), rows in sorted(by_category_label.items()):
        seen_samples: set[str] = set()
        kept = 0
        for row in rows:
            sample_key = f"{row.get('defect_type', '')}_{row.get('sample_id', '')}"
            if sample_key in seen_samples:
                continue
            seen_samples.add(sample_key)
            npz_path = resolve_output_path(row.get("npz_path", ""), input_dir)
            kind = "normal" if label == 0 else "anomaly"
            out_path = output_dir / "visual_examples" / category / f"{kind}_{kept:02d}_{row.get('defect_type','')}_{row.get('sample_id','')}.png"
            if save_contact_sheet(npz_path, out_path, f"{category} {kind} {row.get('defect_type','')} {row.get('sample_id','')}"):
                visual_rows.append({"kind": kind, "category": category, "source_npz": str(npz_path), "visual_path": str(out_path)})
                kept += 1
            if kept >= examples_per_category:
                break
    for idx, row in enumerate(complementary_rows[: min(60, len(complementary_rows))]):
        npz_path = resolve_output_path(str(row.get("npz_path", "")), input_dir)
        out_path = output_dir / "visual_examples" / "complementary" / f"{idx:03d}_{row.get('case_type','case')}_{row.get('category','cat')}_{row.get('sample_id','id')}.png"
        if save_contact_sheet(npz_path, out_path, f"{row.get('case_type','')} margin={safe_float(row.get('margin')):.2f}"):
            visual_rows.append({"kind": "complementary", "category": row.get("category", ""), "case_type": row.get("case_type", ""), "source_npz": str(npz_path), "visual_path": str(out_path)})
    return visual_rows


def write_perturbation_protocol(output_dir: Path) -> None:
    rows = [
        {
            "perturbation_type": "rgb_only",
            "operation": "local color shift / local texture noise / local blur on RGB only",
            "expected_main_response": "R_rgb",
            "secondary_response": "R_cross may increase if RGB-3D appearance correspondence changes",
            "status": "requires rerunning feature extraction on perturbed query inputs",
        },
        {
            "perturbation_type": "geo_only",
            "operation": "local depth bump / depth dent / height offset / normal disturbance on XYZ only",
            "expected_main_response": "R_geo",
            "secondary_response": "R_cross may increase if geometry no longer matches RGB",
            "status": "requires rerunning geometry feature extraction on perturbed query inputs",
        },
        {
            "perturbation_type": "correspondence",
            "operation": "local depth patch shift / patch shuffle / same-class normal 3D patch replacement",
            "expected_main_response": "R_cross",
            "secondary_response": "R_geo may increase if replacement changes local geometry statistics",
            "status": "requires a dedicated perturbation runner to recompute residuals against the same support memory",
        },
    ]
    write_csv(output_dir / "perturbation_protocol.csv", rows)


def report_metric(summary_rows: list[dict[str, Any]], scope: str, branch: str, metric: str) -> float:
    for row in summary_rows:
        if row.get("scope") == scope and row.get("branch") == branch:
            return safe_float(row.get(f"{metric}_mean"))
    return float("nan")


def overall_summary_value(rows: list[dict[str, Any]], field: str) -> float:
    for row in rows:
        if row.get("scope") == "overall":
            return safe_float(row.get(f"{field}_mean"))
    return float("nan")


def best_combo(fusion_rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [row for row in fusion_rows if row.get("scope") == "overall" and np.isfinite(safe_float(row.get("image_auroc_mean")))]
    if not candidates:
        return {}
    return max(candidates, key=lambda r: safe_float(r.get("image_auroc_mean")))


def write_report(
    path: Path,
    input_dir: Path,
    branch_summary: list[dict[str, Any]],
    heatmap_summary: list[dict[str, Any]],
    cross_summary: list[dict[str, Any]],
    fusion_rows: list[dict[str, Any]],
    complementary_rows: list[dict[str, Any]],
    gt_complementarity_summary: list[dict[str, Any]],
    perturbation_summary: list[dict[str, str]] | None,
    feature_cross_summary: list[dict[str, str]] | None,
    max_samples: int | None,
    corr_threshold: float,
    r2_threshold: float,
) -> None:
    rgb_pixel = report_metric(branch_summary, "overall", "rgb", "pixel_auroc")
    geo_pixel = report_metric(branch_summary, "overall", "geo", "pixel_auroc")
    cross_pixel = report_metric(branch_summary, "overall", "cross", "pixel_auroc")
    rgb_geo_corr = overall_summary_value(heatmap_summary, "rgb_geo_corr")
    rgb_cross_corr = overall_summary_value(heatmap_summary, "rgb_cross_corr")
    geo_cross_corr = overall_summary_value(heatmap_summary, "geo_cross_corr")
    rgb_geo_overlap = overall_summary_value(heatmap_summary, "rgb_geo_topk_overlap")
    rgb_cross_overlap = overall_summary_value(heatmap_summary, "rgb_cross_topk_overlap")
    geo_cross_overlap = overall_summary_value(heatmap_summary, "geo_cross_topk_overlap")
    cross_r2 = overall_summary_value(cross_summary, "cross_linear_r2_from_rgb_geo")
    cross_sum_corr = overall_summary_value(cross_summary, "cross_corr_with_rgb_plus_geo")
    best = best_combo(fusion_rows)
    geo_tp = 0
    cross_tp = 0
    for row in gt_complementarity_summary:
        if row.get("category") == "OVERALL" and row.get("target_branch") == "geo":
            geo_tp = safe_int(row.get("unique_true_positive_samples"))
        if row.get("category") == "OVERALL" and row.get("target_branch") == "cross":
            cross_tp = safe_int(row.get("unique_true_positive_samples"))
    perturbation_status = "not run"
    feature_cross_status = "not run"
    feature_cross_support = False
    feature_cross_overall: dict[str, str] | None = None
    if feature_cross_summary:
        for row in feature_cross_summary:
            if row.get("scope") == "overall":
                feature_cross_overall = row
                break
        if feature_cross_overall:
            cross_dom = safe_float(feature_cross_overall.get("cross_dominance_rate"))
            z_rgb = abs(safe_float(feature_cross_overall.get("z_rgb_mean")))
            z_geo = abs(safe_float(feature_cross_overall.get("z_geo_mean")))
            z_cross = safe_float(feature_cross_overall.get("z_cross_mean"))
            ratio = safe_float(feature_cross_overall.get("cross_geo_response_ratio_mean"))
            feature_cross_support = bool(cross_dom >= 0.70 and z_cross > 0.5 and z_rgb < 0.1 and z_geo < 0.1)
            feature_cross_status = f"cross dominance rate={cross_dom:.4f}, z_rgb={z_rgb:.4f}, z_geo={z_geo:.4f}, z_cross={z_cross:.4f}, cross/geo ratio={ratio:.4f}"
    if perturbation_summary:
        winners = [row for row in perturbation_summary if row.get("scope") == "family"]
        if winners:
            correct = sum(1 for row in winners if row.get("expected_branch") == row.get("winning_branch"))
            perturbation_status = f"{correct}/{len(winners)} perturbation families matched the expected main branch"
    max_abs_corr = float(np.nanmax(np.asarray([abs(rgb_geo_corr), abs(rgb_cross_corr), abs(geo_cross_corr)], dtype=np.float32)))
    max_overlap = float(np.nanmax(np.asarray([rgb_geo_overlap, rgb_cross_overlap, geo_cross_overlap], dtype=np.float32)))
    gt_support = geo_tp + cross_tp
    perturbation_support = False
    if perturbation_summary:
        family_rows = [row for row in perturbation_summary if row.get("scope") == "family"]
        perturbation_support = bool(family_rows) and all(row.get("expected_branch") == row.get("winning_branch") for row in family_rows)
    if (
        np.isfinite(max_abs_corr)
        and np.isfinite(cross_r2)
        and max_abs_corr < corr_threshold
        and cross_r2 < r2_threshold
        and gt_support > 0
        and perturbation_support
        and feature_cross_support
    ):
        judgment = "strong functional decoupling"
    elif np.isfinite(max_abs_corr) and np.isfinite(cross_r2) and max_abs_corr < corr_threshold and cross_r2 < r2_threshold:
        judgment = "reasonable decoupling"
    elif np.isfinite(max_abs_corr) and max_abs_corr < 0.92:
        judgment = "partial decoupling"
    else:
        judgment = "insufficient decoupling risk"

    lines = [
        "# Decoupling Analysis Report",
        "",
        f"Input directory: `{input_dir}`",
        f"Sample limit: `{max_samples if max_samples is not None else 'all available samples'}`",
        "",
        "## Branch Evidence",
        "",
        f"- RGB pixel AUROC: {rgb_pixel:.4f}",
        f"- Geo pixel AUROC: {geo_pixel:.4f}",
        f"- Cross pixel AUROC: {cross_pixel:.4f}",
        "",
        "## Heatmap Redundancy",
        "",
        f"- corr(R_rgb, R_geo): {rgb_geo_corr:.4f}",
        f"- corr(R_rgb, R_cross): {rgb_cross_corr:.4f}",
        f"- corr(R_geo, R_cross): {geo_cross_corr:.4f}",
        f"- top-k overlap RGB/Geo: {rgb_geo_overlap:.4f}",
        f"- top-k overlap RGB/Cross: {rgb_cross_overlap:.4f}",
        f"- top-k overlap Geo/Cross: {geo_cross_overlap:.4f}",
        f"- maximum absolute pairwise correlation: {max_abs_corr:.4f}",
        f"- maximum top-k overlap: {max_overlap:.4f}",
        "",
        "Low-to-moderate correlation and incomplete top-k overlap indicate non-identical spatial evidence. Very high values would indicate insufficient decoupling.",
        "",
        "## Cross Residual Independence",
        "",
        f"- corr(R_cross, z(R_rgb)+z(R_geo)): {cross_sum_corr:.4f}",
        f"- linear R2 predicting R_cross from R_rgb and R_geo: {cross_r2:.4f}",
        "",
        "If the linear R2 is low or moderate, the cross residual is not simply a linear copy of RGB and Geo residuals. If it is high, cross evidence may be redundant.",
        "",
        "## Multi-source Complementarity",
        "",
        f"- Best overall image-level combo: `{best.get('combo', 'NA')}` with mean AUROC {safe_float(best.get('image_auroc_mean')):.4f}",
        f"- Complementary anomaly candidates mined: {len(complementary_rows)}",
        f"- GT-validated unique Geo true-positive contributions: {geo_tp}",
        f"- GT-validated unique Cross true-positive contributions: {cross_tp}",
        "",
        "The complementary sample list highlights cases where RGB is weak but Geo or Cross has stronger normalized response.",
        "",
        "## Controlled Perturbation Status",
        "",
        f"- Input-level sanity perturbations: {perturbation_status}",
        f"- Feature-level cross-only perturbation: {feature_cross_status}",
        "",
        ("The feature-level cross-only probe keeps RGB and Geo branch inputs unchanged and only changes F_geo_for_cross. Input-level RGB/Geo sanity probes also rerun feature extraction against the same support memory." if feature_cross_summary else "The saved heatmap analysis does not fake perturbation response. A true perturbation response test must rerun feature extraction and residual matching on perturbed RGB/XYZ query inputs against the same support memory."),
        "",
        "## Final Judgment",
        "",
        f"Current evidence level: **{judgment}**.",
        "",
        (
            "Recommended next step: expand the pure cross-only probe to more categories and more normal query samples for a stronger paper table."
            if feature_cross_summary
            else "Recommended next step: design a more correspondence-pure misregistration probe that keeps local 3D geometry valid while only changing RGB-3D pairing."
            if perturbation_summary
            else "Recommended next step: run a dedicated perturbation probe for RGB-only, Geo-only and RGB-Geo correspondence changes, then append its score-increase table to this report."
        ),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze decoupling of RGB, Geo and Cross residual maps.")
    parser.add_argument("--input_dir", "--input-dir", dest="input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", type=Path, default=None)
    parser.add_argument("--topk_ratio", "--topk-ratio", dest="topk_ratio", type=float, default=0.05)
    parser.add_argument("--max_samples", "--max-samples", dest="max_samples", type=int, default=None)
    parser.add_argument("--visual_examples_per_category", "--visual-examples-per-category", dest="visual_examples_per_category", type=int, default=2)
    parser.add_argument("--max_complementary_samples", "--max-complementary-samples", dest="max_complementary_samples", type=int, default=200)
    parser.add_argument("--corr_threshold", "--corr-threshold", dest="corr_threshold", type=float, default=0.85)
    parser.add_argument("--linear_r2_threshold", "--linear-r2-threshold", dest="linear_r2_threshold", type=float, default=0.80)
    parser.add_argument("--perturbation_summary", "--perturbation-summary", dest="perturbation_summary", type=Path, default=None)
    parser.add_argument("--feature_cross_summary", "--feature-cross-summary", dest="feature_cross_summary", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    input_dir = args.input_dir.resolve()
    output_dir = (args.output_dir or (input_dir / "decoupling_analysis")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = input_dir / "residual_branch_metrics.csv"
    manifest_path = input_dir / "residual_samples.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics CSV: {metrics_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing samples CSV: {manifest_path}")

    metrics_rows = read_csv(metrics_path)
    sample_rows = read_csv(manifest_path)

    branch_summary = summarize_branch_metrics(metrics_rows)
    write_csv(output_dir / "branch_independent_summary.csv", branch_summary)

    heatmap_rows, cross_rows = analyze_manifest_heatmaps(manifest_path, input_dir, args.topk_ratio, args.max_samples)
    write_csv(output_dir / "heatmap_correlation_per_sample.csv", heatmap_rows)
    heatmap_summary = summarize_heatmap_rows(heatmap_rows)
    write_csv(output_dir / "heatmap_correlation_summary.csv", heatmap_summary)

    write_csv(output_dir / "cross_independence_per_sample.csv", cross_rows)
    cross_summary = summarize_cross_rows(cross_rows)
    write_csv(output_dir / "cross_independence_summary.csv", cross_summary)

    fusion_rows, scored_samples = compute_fusion_metrics(sample_rows)
    write_csv(output_dir / "fusion_complementarity_metrics.csv", fusion_rows)
    complementary_rows = mine_complementary_samples(scored_samples, args.max_complementary_samples)
    write_csv(output_dir / "complementary_failure_cases.csv", complementary_rows)
    gt_complementarity_rows, gt_complementarity_summary = evaluate_complementary_candidates(
        complementary_rows,
        input_dir,
        args.topk_ratio,
    )
    write_csv(output_dir / "gt_aware_complementarity_candidates.csv", gt_complementarity_rows)
    write_csv(output_dir / "unique_true_positive_contribution.csv", gt_complementarity_summary)
    gt_tp_visual_rows = save_gt_true_positive_visualizations(gt_complementarity_rows, input_dir, output_dir)
    write_csv(output_dir / "gt_true_positive_visualizations_manifest.csv", gt_tp_visual_rows)

    visual_rows = save_visual_examples(sample_rows, complementary_rows, input_dir, output_dir, args.visual_examples_per_category)
    write_csv(output_dir / "visual_examples_manifest.csv", visual_rows)
    write_perturbation_protocol(output_dir)
    perturbation_summary = read_csv(args.perturbation_summary) if args.perturbation_summary and args.perturbation_summary.exists() else None
    feature_cross_summary = read_csv(args.feature_cross_summary) if args.feature_cross_summary and args.feature_cross_summary.exists() else None

    write_report(
        output_dir / "updated_decoupling_probe_report.md",
        input_dir,
        branch_summary,
        heatmap_summary,
        cross_summary,
        fusion_rows,
        complementary_rows,
        gt_complementarity_summary,
        perturbation_summary,
        feature_cross_summary,
        args.max_samples,
        args.corr_threshold,
        args.linear_r2_threshold,
    )
    print(f"[done] wrote {output_dir / 'branch_independent_summary.csv'}")
    print(f"[done] wrote {output_dir / 'heatmap_correlation_summary.csv'}")
    print(f"[done] wrote {output_dir / 'cross_independence_summary.csv'}")
    print(f"[done] wrote {output_dir / 'fusion_complementarity_metrics.csv'}")
    print(f"[done] wrote {output_dir / 'updated_decoupling_probe_report.md'}")


if __name__ == "__main__":
    main()



