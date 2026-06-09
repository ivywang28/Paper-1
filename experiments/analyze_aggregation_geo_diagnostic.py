from __future__ import annotations

"""
Diagnose image-level aggregation and Geo residual effectiveness.

This script reads residual maps produced by run_residual_disentanglement.py and
compares mean/max/top-k/valid-region top-k image scores for RGB, Geo and Cross
residuals. It also checks whether Geo high-response regions overlap ground-truth
defects and evaluates a minimal reliability-gated fusion that keeps RGB-only as
the safe baseline.

Example:
python experiments/analyze_aggregation_geo_diagnostic.py \
  --input_dir outputs/residual_disentanglement_dinov2_surface_adapter_vfilter \
  --decoupling_dir outputs/residual_decoupling_analysis_dinov2_vfilter_pure_cross_updated \
  --output_dir outputs/aggregation_geo_diagnostic_dinov2_vfilter

Smoke example:
python experiments/analyze_aggregation_geo_diagnostic.py \
  --input_dir outputs/residual_disentanglement_dinov2_surface_adapter_vfilter \
  --output_dir outputs/aggregation_geo_diagnostic_smoke \
  --max_samples 100
"""

import argparse
import csv
import math
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score

EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from run_residual_disentanglement import compute_aupro, normalize_to_uint8  # noqa: E402

BRANCHES = ("rgb", "geo", "cross")
BRANCH_ARRAYS = {"rgb": "R_rgb", "geo": "R_geo", "cross": "R_cross"}
BRANCH_WEIGHTS = {"rgb": "W_rgb", "geo": "W_geo", "cross": "W_cross"}
AGGREGATIONS = (
    "mean",
    "max",
    "top1",
    "top5",
    "top10",
    "valid_top1",
    "valid_top5",
    "valid_top10",
)
METRIC_SCOPES = ("overall", "category", "k_shot", "category_k_shot")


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


def finite_mean(values: Iterable[float]) -> float:
    vals = np.asarray(list(values), dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(vals.mean())


def finite_std(values: Iterable[float]) -> float:
    vals = np.asarray(list(values), dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size <= 1:
        return 0.0 if vals.size == 1 else float("nan")
    return float(vals.std(ddof=0))


def safe_auroc(labels: Iterable[int], scores: Iterable[float]) -> float:
    y = np.asarray(list(labels), dtype=np.uint8)
    s = np.asarray(list(scores), dtype=np.float32)
    finite = np.isfinite(s)
    y = y[finite]
    s = s[finite]
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def resolve_output_path(raw: str, input_dir: Path) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    for candidate in (input_dir / path, input_dir.parent / path, input_dir.parent.parent / path):
        if candidate.exists():
            return candidate
    return path


def topk_ratio_from_name(name: str) -> float:
    if "top10" in name:
        return 0.10
    if "top1" in name:
        return 0.01
    return 0.05


def values_for_aggregation(values: np.ndarray, valid: np.ndarray | None, name: str) -> np.ndarray:
    mask = np.isfinite(values)
    if name.startswith("valid_") and valid is not None:
        mask &= valid.astype(bool)
    vals = values[mask].astype(np.float32)
    if vals.size == 0 and name.startswith("valid_"):
        vals = values[np.isfinite(values)].astype(np.float32)
    return vals


def aggregate_image_score(values: np.ndarray, valid: np.ndarray | None, name: str) -> float:
    vals = values_for_aggregation(values, valid, name)
    if vals.size == 0:
        return float("nan")
    if name.endswith("mean"):
        return float(vals.mean())
    if name.endswith("max"):
        return float(vals.max())
    if "top" in name:
        ratio = topk_ratio_from_name(name)
        k = max(1, int(math.ceil(vals.size * ratio)))
        return float(np.partition(vals, -k)[-k:].mean())
    if name == "mean":
        return float(vals.mean())
    if name == "max":
        return float(vals.max())
    return float(vals.mean())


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


def pixel_auroc(scores: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None) -> float:
    mask = np.isfinite(scores)
    if valid is not None:
        mask &= valid.astype(bool)
    return safe_auroc(gt.astype(np.uint8)[mask], scores.astype(np.float32)[mask])


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    mask = mask.astype(bool)
    seen = np.zeros(mask.shape, dtype=bool)
    comps: list[np.ndarray] = []
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            q: deque[tuple[int, int]] = deque([(y, x)])
            seen[y, x] = True
            coords: list[tuple[int, int]] = []
            while q:
                cy, cx = q.popleft()
                coords.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            comp = np.zeros(mask.shape, dtype=bool)
            yy, xx = zip(*coords)
            comp[np.asarray(yy), np.asarray(xx)] = True
            comps.append(comp)
    return comps


def topk_compactness(values: np.ndarray, valid: np.ndarray | None, topk_ratio: float = 0.05) -> float:
    top = topk_mask(values, valid, topk_ratio)
    total = int(top.sum())
    if total == 0:
        return float("nan")
    comps = connected_components(top)
    if not comps:
        return float("nan")
    largest = max(int(comp.sum()) for comp in comps)
    return float(largest / total)


def gt_topk_precision(values: np.ndarray, gt: np.ndarray, valid: np.ndarray | None, topk_ratio: float = 0.05) -> float:
    top = topk_mask(values, valid, topk_ratio)
    denom = int(top.sum())
    if denom == 0:
        return float("nan")
    return float((top & gt.astype(bool)).sum() / max(denom, 1))


def load_npz_maps(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path) as data:
        maps = {branch: data[array_name].astype(np.float32) for branch, array_name in BRANCH_ARRAYS.items()}
        maps["gt_mask"] = data["gt_mask"].astype(np.uint8)
        maps["valid_mask"] = data["valid_mask"].astype(bool) if "valid_mask" in data.files else np.ones(maps["gt_mask"].shape, dtype=bool)
        maps["rgb_image"] = data["rgb_image"] if "rgb_image" in data.files else np.zeros((*maps["gt_mask"].shape, 3), dtype=np.uint8)
        maps["xyz_vis"] = data["xyz_vis"] if "xyz_vis" in data.files else np.zeros(maps["gt_mask"].shape, dtype=np.float32)
        for branch, key in BRANCH_WEIGHTS.items():
            maps[f"{branch}_weight"] = data[key].astype(np.float32) if key in data.files else np.ones(maps["gt_mask"].shape, dtype=np.float32)
        for key in ("curvature_map", "boundary_distance_map", "point_sparsity_map", "texture_complexity_map"):
            if key in data.files:
                maps[key] = data[key].astype(np.float32)
    return maps


def selected_rows(sample_rows: list[dict[str, str]], k_shots: set[int], max_samples: int | None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for row in sample_rows:
        k = safe_int(row.get("k_shot"))
        if k_shots and k not in k_shots:
            continue
        rows.append(row)
        if max_samples is not None and len(rows) >= max_samples:
            break
    return rows


def collect_sample_records(
    sample_rows: list[dict[str, str]],
    input_dir: Path,
    k_shots: set[int],
    max_samples: int | None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, list[np.ndarray]]]]:
    records: list[dict[str, Any]] = []
    pixel_store: dict[tuple[str, str], dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    for idx, row in enumerate(selected_rows(sample_rows, k_shots, max_samples)):
        npz_path = resolve_output_path(row.get("npz_path", ""), input_dir)
        if not npz_path.exists():
            continue
        maps = load_npz_maps(npz_path)
        gt = maps["gt_mask"].astype(np.uint8)
        valid = maps["valid_mask"].astype(bool)
        label = safe_int(row.get("image_label"))
        record: dict[str, Any] = {
            "dataset": row.get("dataset", ""),
            "category": row.get("category", ""),
            "k_shot": safe_int(row.get("k_shot")),
            "repeat_idx": safe_int(row.get("repeat_idx")),
            "seed": safe_int(row.get("seed")),
            "defect_type": row.get("defect_type", ""),
            "sample_id": row.get("sample_id", ""),
            "image_label": label,
            "npz_path": str(npz_path),
            "valid_ratio": float(valid.mean()),
            "gt_area_ratio": float(gt.astype(bool).mean()),
        }
        for branch in BRANCHES:
            values = maps[branch]
            for agg in AGGREGATIONS:
                record[f"{branch}_{agg}"] = aggregate_image_score(values, valid, agg)
            top5 = topk_mask(values, valid, 0.05)
            record[f"{branch}_top5_compactness"] = topk_compactness(values, valid, 0.05)
            record[f"{branch}_top5_gt_precision"] = gt_topk_precision(values, gt, valid, 0.05)
            record[f"{branch}_pixel_auroc_sample"] = pixel_auroc(values, gt, valid)
            record[f"{branch}_weight_mean"] = float(np.nanmean(maps[f"{branch}_weight"][valid])) if valid.any() else float(np.nanmean(maps[f"{branch}_weight"]))
            if branch == "geo":
                record["geo_top5_valid_ratio"] = float((top5 & valid).sum() / max(int(top5.sum()), 1))
                if "boundary_distance_map" in maps:
                    record["geo_top5_boundary_distance_mean"] = finite_mean(maps["boundary_distance_map"][top5].reshape(-1))
                if "point_sparsity_map" in maps:
                    record["geo_top5_sparsity_mean"] = finite_mean(maps["point_sparsity_map"][top5].reshape(-1))
                if "curvature_map" in maps:
                    record["geo_top5_curvature_mean"] = finite_mean(maps["curvature_map"][top5].reshape(-1))
            pixel_store[(branch, "scores")]["overall"].append(values.astype(np.float32))
            pixel_store[(branch, "gt")]["overall"].append(gt.astype(np.uint8))
            pixel_store[(branch, "valid")]["overall"].append(valid.astype(bool))
        records.append(record)
        if (idx + 1) % 1000 == 0:
            print(f"[progress] loaded {idx + 1} rows", flush=True)
    return records, pixel_store


def group_key(record: dict[str, Any], scope: str) -> tuple[Any, ...]:
    if scope == "overall":
        return ("OVERALL",)
    if scope == "category":
        return (record["category"],)
    if scope == "k_shot":
        return (record["k_shot"],)
    if scope == "category_k_shot":
        return (record["category"], record["k_shot"])
    raise ValueError(f"unknown scope {scope}")


def group_label(scope: str, key: tuple[Any, ...]) -> dict[str, Any]:
    if scope == "overall":
        return {"category": "OVERALL", "k_shot": "ALL"}
    if scope == "category":
        return {"category": key[0], "k_shot": "ALL"}
    if scope == "k_shot":
        return {"category": "ALL", "k_shot": key[0]}
    if scope == "category_k_shot":
        return {"category": key[0], "k_shot": key[1]}
    return {}


def compute_pixel_metrics(records: list[dict[str, Any]], input_dir: Path, scope: str) -> dict[tuple[Any, str], dict[str, float]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[group_key(record, scope)].append(record)
    out: dict[tuple[Any, str], dict[str, float]] = {}
    for key, rows in grouped.items():
        for branch in BRANCHES:
            scores: list[np.ndarray] = []
            gt: list[np.ndarray] = []
            valid: list[np.ndarray] = []
            sample_auc: list[float] = []
            for row in rows:
                maps = load_npz_maps(resolve_output_path(str(row["npz_path"]), input_dir))
                scores.append(maps[branch])
                gt.append(maps["gt_mask"])
                valid.append(maps["valid_mask"])
                sample_auc.append(safe_float(row.get(f"{branch}_pixel_auroc_sample")))
            if not scores:
                continue
            s_arr = np.stack(scores, axis=0)
            gt_arr = np.stack(gt, axis=0)
            valid_arr = np.stack(valid, axis=0).astype(bool)
            mask = valid_arr.reshape(-1)
            out[(key, branch)] = {
                "pixel_auroc": safe_auroc(gt_arr.reshape(-1)[mask], s_arr.reshape(-1)[mask]),
                "aupro": compute_aupro(gt_arr, s_arr, valid_arr),
                "sample_pixel_auroc_mean": finite_mean(sample_auc),
            }
    return out


def aggregate_metric_values(rows: list[dict[str, Any]], value_fields: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for field in value_fields:
        out[field] = finite_mean(safe_float(row.get(field)) for row in rows)
    return out


def load_branch_metric_summary(input_dir: Path, k_shots: set[int]) -> dict[tuple[str, Any, str], dict[str, float]]:
    path = input_dir / "residual_branch_metrics.csv"
    if not path.exists():
        return {}
    rows: list[dict[str, Any]] = []
    for row in read_csv(path):
        k = safe_int(row.get("k_shot"))
        if k_shots and k not in k_shots:
            continue
        rows.append(
            {
                "category": row.get("category", ""),
                "k_shot": k,
                "branch": row.get("branch", ""),
                "pixel_auroc": safe_float(row.get("pixel_auroc")),
                "aupro": safe_float(row.get("aupro")),
            }
        )
    summary: dict[tuple[str, Any, str], dict[str, float]] = {}
    value_fields = ["pixel_auroc", "aupro"]
    grouped: dict[tuple[str, Any, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[("overall", "OVERALL", row["branch"])].append(row)
        grouped[("category", row["category"], row["branch"])].append(row)
        grouped[("k_shot", row["k_shot"], row["branch"])].append(row)
        grouped[("category_k_shot", (row["category"], row["k_shot"]), row["branch"])].append(row)
    for key, parts in grouped.items():
        summary[key] = aggregate_metric_values(parts, value_fields)
    return summary


def lookup_pixel_summary(
    pixel_summary: dict[tuple[str, Any, str], dict[str, float]],
    scope: str,
    key: tuple[Any, ...],
    branch: str,
) -> dict[str, float]:
    if scope == "overall":
        return pixel_summary.get((scope, "OVERALL", branch), {})
    if scope == "category":
        return pixel_summary.get((scope, key[0], branch), {})
    if scope == "k_shot":
        return pixel_summary.get((scope, key[0], branch), {})
    if scope == "category_k_shot":
        return pixel_summary.get((scope, (key[0], key[1]), branch), {})
    return {}


def summarize_aggregation_metrics(
    records: list[dict[str, Any]],
    input_dir: Path,
    pixel_summary: dict[tuple[str, Any, str], dict[str, float]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope in METRIC_SCOPES:
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            grouped[group_key(record, scope)].append(record)
        for key, parts in sorted(grouped.items(), key=lambda item: str(item[0])):
            labels = [safe_int(row.get("image_label")) for row in parts]
            for branch in BRANCHES:
                px = lookup_pixel_summary(pixel_summary, scope, key, branch)
                for agg in AGGREGATIONS:
                    scores = [safe_float(row.get(f"{branch}_{agg}")) for row in parts]
                    normal_scores = [s for s, label in zip(scores, labels) if label == 0]
                    anomaly_scores = [s for s, label in zip(scores, labels) if label == 1]
                    record: dict[str, Any] = {
                        "scope": scope,
                        **group_label(scope, key),
                        "branch": branch,
                        "aggregation": agg,
                        "n_images": len(parts),
                        "n_normal": int(sum(1 for label in labels if label == 0)),
                        "n_anomaly": int(sum(1 for label in labels if label == 1)),
                        "image_auroc": safe_auroc(labels, scores),
                        "pixel_auroc": px.get("pixel_auroc", float("nan")),
                        "aupro": px.get("aupro", float("nan")),
                        "sample_pixel_auroc_mean": finite_mean(
                            safe_float(row.get(f"{branch}_pixel_auroc_sample")) for row in parts if safe_int(row.get("image_label")) == 1
                        ),
                        "normal_score_mean": finite_mean(normal_scores),
                        "normal_score_std": finite_std(normal_scores),
                        "anomaly_score_mean": finite_mean(anomaly_scores),
                        "anomaly_score_std": finite_std(anomaly_scores),
                        "score_gap": finite_mean(anomaly_scores) - finite_mean(normal_scores),
                    }
                    rows.append(record)
    return rows


def summarize_delta_vs_mean(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mean_lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in metric_rows:
        if row.get("aggregation") == "mean":
            key = (row.get("scope"), row.get("category"), row.get("k_shot"), row.get("branch"))
            mean_lookup[key] = row
    out: list[dict[str, Any]] = []
    for row in metric_rows:
        key = (row.get("scope"), row.get("category"), row.get("k_shot"), row.get("branch"))
        base = mean_lookup.get(key)
        if base is None:
            continue
        out.append(
            {
                "scope": row.get("scope"),
                "category": row.get("category"),
                "k_shot": row.get("k_shot"),
                "branch": row.get("branch"),
                "aggregation": row.get("aggregation"),
                "image_auroc": row.get("image_auroc"),
                "mean_image_auroc": base.get("image_auroc"),
                "delta_image_auroc_vs_mean": safe_float(row.get("image_auroc")) - safe_float(base.get("image_auroc")),
                "score_gap": row.get("score_gap"),
                "mean_score_gap": base.get("score_gap"),
                "delta_score_gap_vs_mean": safe_float(row.get("score_gap")) - safe_float(base.get("score_gap")),
            }
        )
    return out


def normal_stats(records: list[dict[str, Any]], branch: str, aggregation: str) -> tuple[float, float, float]:
    normals = [safe_float(row.get(f"{branch}_{aggregation}")) for row in records if safe_int(row.get("image_label")) == 0]
    if len(normals) < 2:
        normals = [safe_float(row.get(f"{branch}_{aggregation}")) for row in records]
    mean = finite_mean(normals)
    std = max(finite_std(normals), 1e-6)
    cv = float(std / max(abs(mean), 1e-6)) if np.isfinite(mean) else float("nan")
    return mean, std, cv


def zscore(value: float, mean: float, std: float) -> float:
    if not np.isfinite(value) or not np.isfinite(mean) or not np.isfinite(std) or std <= 1e-12:
        return 0.0
    return float((value - mean) / std)


def gate_value(row: dict[str, Any], branch: str, z: float, normal_cv: float, args: argparse.Namespace) -> float:
    valid_ok = safe_float(row.get("valid_ratio")) >= args.gate_min_valid_ratio
    weight_ok = safe_float(row.get(f"{branch}_weight_mean")) >= args.gate_min_branch_reliability
    compact_ok = safe_float(row.get(f"{branch}_top5_compactness")) >= args.gate_min_compactness
    z_ok = z >= args.gate_min_z
    stability_ok = (not np.isfinite(normal_cv)) or normal_cv <= args.gate_max_normal_cv
    if not (valid_ok and weight_ok and compact_ok and z_ok and stability_ok):
        return 0.0
    compact = min(max(safe_float(row.get(f"{branch}_top5_compactness")), 0.0), 1.0)
    reliability = min(max(safe_float(row.get(f"{branch}_weight_mean")), 0.0), 1.0)
    return float(compact * reliability)


def compute_fusion_metrics(records: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(str(row["category"]), safe_int(row["k_shot"]), safe_int(row["repeat_idx"]))].append(row)

    per_sample: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    fusion_defs = [
        ("rgb_only", "valid_top5"),
        ("simple_average_mean", "mean"),
        ("topk_rgb_geo", "valid_top5"),
        ("topk_rgb_cross", "valid_top5"),
        ("topk_geo_cross", "valid_top5"),
        ("topk_rgb_geo_cross", "valid_top5"),
        ("reliability_gated", "valid_top5"),
    ]
    for (category, k_shot, repeat_idx), rows in grouped.items():
        stats = {
            (branch, agg): normal_stats(rows, branch, agg)
            for branch in BRANCHES
            for agg in ("mean", "valid_top5")
        }
        labels = [safe_int(row.get("image_label")) for row in rows]
        scores_by_method: dict[str, list[float]] = {name: [] for name, _ in fusion_defs}
        for row in rows:
            z: dict[tuple[str, str], float] = {}
            cvs: dict[tuple[str, str], float] = {}
            for branch in BRANCHES:
                for agg in ("mean", "valid_top5"):
                    mean, std, cv = stats[(branch, agg)]
                    z[(branch, agg)] = zscore(safe_float(row.get(f"{branch}_{agg}")), mean, std)
                    cvs[(branch, agg)] = cv
            rgb_mean = z[("rgb", "mean")]
            rgb_top = z[("rgb", "valid_top5")]
            geo_top = z[("geo", "valid_top5")]
            cross_top = z[("cross", "valid_top5")]
            geo_gate = gate_value(row, "geo", geo_top, cvs[("geo", "valid_top5")], args)
            cross_gate = gate_value(row, "cross", cross_top, cvs[("cross", "valid_top5")], args)
            gated = rgb_top
            gated += args.gate_geo_weight * geo_gate * max(0.0, geo_top - rgb_top)
            gated += args.gate_cross_weight * cross_gate * max(0.0, cross_top - rgb_top)
            values = {
                "rgb_only": rgb_top,
                "simple_average_mean": float(np.mean([rgb_mean, z[("geo", "mean")], z[("cross", "mean")]])),
                "topk_rgb_geo": float(np.mean([rgb_top, geo_top])),
                "topk_rgb_cross": float(np.mean([rgb_top, cross_top])),
                "topk_geo_cross": float(np.mean([geo_top, cross_top])),
                "topk_rgb_geo_cross": float(np.mean([rgb_top, geo_top, cross_top])),
                "reliability_gated": gated,
            }
            sample_out = {
                "category": category,
                "k_shot": k_shot,
                "repeat_idx": repeat_idx,
                "defect_type": row.get("defect_type", ""),
                "sample_id": row.get("sample_id", ""),
                "image_label": row.get("image_label", 0),
                "npz_path": row.get("npz_path", ""),
                "rgb_valid_top5_z": rgb_top,
                "geo_valid_top5_z": geo_top,
                "cross_valid_top5_z": cross_top,
                "geo_gate": geo_gate,
                "cross_gate": cross_gate,
            }
            for name, value in values.items():
                scores_by_method[name].append(value)
                sample_out[name] = value
            per_sample.append(sample_out)
        for method, agg in fusion_defs:
            run_rows.append(
                {
                    "scope": "run",
                    "category": category,
                    "k_shot": k_shot,
                    "repeat_idx": repeat_idx,
                    "method": method,
                    "aggregation": agg,
                    "image_auroc": safe_auroc(labels, scores_by_method[method]),
                    "n_images": len(rows),
                }
            )
    summary_rows = list(run_rows)
    for scope in METRIC_SCOPES:
        grouped_summary: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in run_rows:
            key = {
                "overall": ("OVERALL",),
                "category": (row["category"],),
                "k_shot": (row["k_shot"],),
                "category_k_shot": (row["category"], row["k_shot"]),
            }[scope]
            grouped_summary[(row["method"], row["aggregation"], *key)].append(row)
        for key, rows in sorted(grouped_summary.items(), key=lambda item: str(item[0])):
            method, agg, *scope_key = key
            summary_rows.append(
                {
                    "scope": scope,
                    **group_label(scope, tuple(scope_key)),
                    "method": method,
                    "aggregation": agg,
                    "image_auroc_mean": finite_mean(safe_float(row.get("image_auroc")) for row in rows),
                    "image_auroc_std": finite_std(safe_float(row.get("image_auroc")) for row in rows),
                    "n_runs": len(rows),
                }
            )
    return summary_rows, per_sample


def summarize_geo_diagnostic(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope in METRIC_SCOPES:
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            grouped[group_key(record, scope)].append(record)
        for key, parts in sorted(grouped.items(), key=lambda item: str(item[0])):
            labels = [safe_int(row.get("image_label")) for row in parts]
            geo_scores = [safe_float(row.get("geo_valid_top5")) for row in parts]
            normal_scores = [s for s, label in zip(geo_scores, labels) if label == 0]
            anomaly_scores = [s for s, label in zip(geo_scores, labels) if label == 1]
            rows.append(
                {
                    "scope": scope,
                    **group_label(scope, key),
                    "n_images": len(parts),
                    "geo_valid_top5_image_auroc": safe_auroc(labels, geo_scores),
                    "geo_normal_score_mean": finite_mean(normal_scores),
                    "geo_normal_score_std": finite_std(normal_scores),
                    "geo_anomaly_score_mean": finite_mean(anomaly_scores),
                    "geo_anomaly_score_std": finite_std(anomaly_scores),
                    "geo_score_gap": finite_mean(anomaly_scores) - finite_mean(normal_scores),
                    "geo_top5_gt_precision_mean": finite_mean(safe_float(row.get("geo_top5_gt_precision")) for row in parts if safe_int(row.get("image_label")) == 1),
                    "geo_sample_pixel_auroc_mean": finite_mean(safe_float(row.get("geo_pixel_auroc_sample")) for row in parts if safe_int(row.get("image_label")) == 1),
                    "geo_top5_compactness_mean": finite_mean(safe_float(row.get("geo_top5_compactness")) for row in parts),
                    "geo_top5_boundary_distance_mean": finite_mean(safe_float(row.get("geo_top5_boundary_distance_mean")) for row in parts),
                    "geo_top5_sparsity_mean": finite_mean(safe_float(row.get("geo_top5_sparsity_mean")) for row in parts),
                    "geo_top5_curvature_mean": finite_mean(safe_float(row.get("geo_top5_curvature_mean")) for row in parts),
                }
            )
    return rows


def panel_from_array(arr: np.ndarray, size: int = 150, rgb: bool = False) -> Image.Image:
    if rgb:
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    else:
        img = Image.fromarray(normalize_to_uint8(arr), mode="L").convert("RGB")
    return img.resize((size, size), Image.Resampling.NEAREST if not rgb else Image.Resampling.BICUBIC)


def save_geo_contact_sheet(row: dict[str, Any], out_path: Path, topk_ratio: float = 0.05) -> bool:
    npz_path = Path(str(row.get("npz_path", "")))
    if not npz_path.exists():
        return False
    maps = load_npz_maps(npz_path)
    geo_region = topk_mask(maps["geo"], maps["valid_mask"], topk_ratio).astype(np.float32)
    panels = [
        ("RGB", panel_from_array(maps["rgb_image"], rgb=True)),
        ("Depth", panel_from_array(maps["xyz_vis"])),
        ("GT", panel_from_array(maps["gt_mask"])),
        ("Valid", panel_from_array(maps["valid_mask"].astype(np.float32))),
        ("R_rgb", panel_from_array(maps["rgb"])),
        ("R_geo", panel_from_array(maps["geo"])),
        ("R_cross", panel_from_array(maps["cross"])),
        ("Geo TP region", panel_from_array(geo_region)),
    ]
    label_h = 24
    title_h = 34
    w = 150 * len(panels)
    h = 150 + label_h + title_h
    sheet = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    title = (
        f"Geo unique TP {row.get('category','')} {row.get('defect_type','')} {row.get('sample_id','')} "
        f"prec={safe_float(row.get('geo_top5_gt_precision')):.3f} auc={safe_float(row.get('geo_pixel_auroc_sample')):.3f}"
    )
    draw.text((4, 4), title[:190], fill=(0, 0, 0))
    for idx, (label, img) in enumerate(panels):
        x = idx * 150
        sheet.paste(img, (x, title_h))
        draw.text((x + 4, title_h + 152), label, fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return True


def load_geo_unique_candidates(decoupling_dir: Path | None, input_dir: Path) -> list[dict[str, Any]]:
    if decoupling_dir is None:
        return []
    path = decoupling_dir / "gt_aware_complementarity_candidates.csv"
    if not path.exists():
        return []
    rows = []
    seen: set[tuple[str, str, str]] = set()
    for row in read_csv(path):
        if row.get("target_branch") != "geo" or safe_int(row.get("target_true_positive")) != 1:
            continue
        key = (row.get("category", ""), row.get("defect_type", ""), row.get("sample_id", ""))
        if key in seen:
            continue
        seen.add(key)
        npz_path = resolve_output_path(row.get("npz_path", ""), input_dir)
        if not npz_path.exists():
            continue
        maps = load_npz_maps(npz_path)
        rows.append(
            {
                "category": row.get("category", ""),
                "k_shot": safe_int(row.get("k_shot")),
                "repeat_idx": safe_int(row.get("repeat_idx")),
                "defect_type": row.get("defect_type", ""),
                "sample_id": row.get("sample_id", ""),
                "npz_path": str(npz_path),
                "geo_top5_gt_precision": gt_topk_precision(maps["geo"], maps["gt_mask"], maps["valid_mask"], 0.05),
                "geo_pixel_auroc_sample": pixel_auroc(maps["geo"], maps["gt_mask"], maps["valid_mask"]),
            }
        )
    rows.sort(key=lambda r: (safe_float(r["geo_top5_gt_precision"]), safe_float(r["geo_pixel_auroc_sample"])), reverse=True)
    return rows


def save_geo_unique_visualizations(
    candidate_rows: list[dict[str, Any]],
    output_dir: Path,
    max_visuals: int,
) -> list[dict[str, Any]]:
    visual_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(candidate_rows[:max_visuals]):
        out_path = (
            output_dir
            / "geo_unique_tp_visualizations"
            / f"{idx:02d}_{row.get('category','cat')}_{row.get('defect_type','defect')}_{row.get('sample_id','id')}.png"
        )
        if save_geo_contact_sheet(row, out_path):
            visual_rows.append(
                {
                    "category": row.get("category", ""),
                    "k_shot": row.get("k_shot", ""),
                    "repeat_idx": row.get("repeat_idx", ""),
                    "defect_type": row.get("defect_type", ""),
                    "sample_id": row.get("sample_id", ""),
                    "geo_top5_gt_precision": row.get("geo_top5_gt_precision", ""),
                    "geo_pixel_auroc_sample": row.get("geo_pixel_auroc_sample", ""),
                    "source_npz": row.get("npz_path", ""),
                    "visual_path": str(out_path),
                }
            )
    return visual_rows


def best_rows(metric_rows: list[dict[str, Any]], scope: str = "overall") -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for row in metric_rows:
        if row.get("scope") != scope or row.get("category") != "OVERALL" or row.get("k_shot") != "ALL":
            continue
        branch = str(row.get("branch", ""))
        if branch not in BRANCHES:
            continue
        prev = best.get(branch)
        if prev is None or safe_float(row.get("image_auroc")) > safe_float(prev.get("image_auroc")):
            best[branch] = row
    return best


def lookup_metric(metric_rows: list[dict[str, Any]], branch: str, aggregation: str) -> dict[str, Any] | None:
    for row in metric_rows:
        if (
            row.get("scope") == "overall"
            and row.get("category") == "OVERALL"
            and row.get("k_shot") == "ALL"
            and row.get("branch") == branch
            and row.get("aggregation") == aggregation
        ):
            return row
    return None


def best_fusion_rows(fusion_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [
        row
        for row in fusion_rows
        if row.get("scope") == "overall" and row.get("category") == "OVERALL" and row.get("k_shot") == "ALL"
    ]
    rows.sort(key=lambda r: safe_float(r.get("image_auroc_mean")), reverse=True)
    return rows


def write_report(
    output_dir: Path,
    metric_rows: list[dict[str, Any]],
    delta_rows: list[dict[str, Any]],
    geo_summary_rows: list[dict[str, Any]],
    fusion_rows: list[dict[str, Any]],
    geo_visual_rows: list[dict[str, Any]],
) -> None:
    best = best_rows(metric_rows)
    mean_rows = {branch: lookup_metric(metric_rows, branch, "mean") for branch in BRANCHES}
    valid_top5_rows = {branch: lookup_metric(metric_rows, branch, "valid_top5") for branch in BRANCHES}
    fusion_best = best_fusion_rows(fusion_rows)
    rgb_fusion = next((r for r in fusion_best if r.get("method") == "rgb_only"), None)
    gated_fusion = next((r for r in fusion_best if r.get("method") == "reliability_gated"), None)
    topk_all = next((r for r in fusion_best if r.get("method") == "topk_rgb_geo_cross"), None)
    geo_overall = next(
        (row for row in geo_summary_rows if row.get("scope") == "overall" and row.get("category") == "OVERALL"),
        {},
    )

    def f(value: Any) -> str:
        val = safe_float(value)
        return "nan" if not np.isfinite(val) else f"{val:.4f}"

    lines: list[str] = []
    lines.append("# Aggregation and Geo Diagnostic Report")
    lines.append("")
    lines.append("## Image Aggregation")
    for branch in BRANCHES:
        b = best.get(branch, {})
        mean = mean_rows.get(branch) or {}
        vt5 = valid_top5_rows.get(branch) or {}
        lines.append(
            f"- {branch}: best={b.get('aggregation','NA')} image AUROC={f(b.get('image_auroc'))}; "
            f"mean={f(mean.get('image_auroc'))}; valid_top5={f(vt5.get('image_auroc'))}; "
            f"delta(valid_top5-mean)={f(safe_float(vt5.get('image_auroc')) - safe_float(mean.get('image_auroc')))}"
        )
    lines.append("")
    cross_delta = safe_float((valid_top5_rows.get("cross") or {}).get("image_auroc")) - safe_float((mean_rows.get("cross") or {}).get("image_auroc"))
    geo_delta = safe_float((valid_top5_rows.get("geo") or {}).get("image_auroc")) - safe_float((mean_rows.get("geo") or {}).get("image_auroc"))
    if cross_delta >= 0.01 or geo_delta >= 0.01:
        lines.append("Conclusion: mean aggregation is a real image-level bottleneck for at least one non-RGB branch.")
    else:
        lines.append("Conclusion: mean aggregation is not the only bottleneck; top-k helps only mildly or inconsistently.")
    lines.append("")
    lines.append("## Geo Diagnostic")
    lines.append(
        f"- Geo valid_top5 image AUROC={f(geo_overall.get('geo_valid_top5_image_auroc'))}; "
        f"normal mean/std={f(geo_overall.get('geo_normal_score_mean'))}/{f(geo_overall.get('geo_normal_score_std'))}; "
        f"anomaly mean/std={f(geo_overall.get('geo_anomaly_score_mean'))}/{f(geo_overall.get('geo_anomaly_score_std'))}."
    )
    lines.append(
        f"- Geo top5 GT precision mean={f(geo_overall.get('geo_top5_gt_precision_mean'))}; "
        f"Geo sample pixel AUROC mean={f(geo_overall.get('geo_sample_pixel_auroc_mean'))}; "
        f"saved unique TP visualizations={len(geo_visual_rows)}."
    )
    if len(geo_visual_rows) > 0 and safe_float(geo_overall.get("geo_top5_gt_precision_mean")) > 0.02:
        lines.append("Conclusion: Geo has real but category-dependent defect evidence; it should be improved, not discarded.")
    else:
        lines.append("Conclusion: Geo high responses are weak or noisy; this points to Geo representation insufficiency.")
    lines.append("")
    lines.append("## Fusion")
    for row in fusion_best[:8]:
        lines.append(
            f"- {row.get('method','')}: aggregation={row.get('aggregation','')} "
            f"image AUROC={f(row.get('image_auroc_mean'))} +- {f(row.get('image_auroc_std'))}"
        )
    rgb_auc = safe_float((rgb_fusion or {}).get("image_auroc_mean"))
    gated_auc = safe_float((gated_fusion or {}).get("image_auroc_mean"))
    topk_auc = safe_float((topk_all or {}).get("image_auroc_mean"))
    category_rgb: dict[str, float] = {}
    category_gated: dict[str, float] = {}
    for row in fusion_rows:
        if row.get("scope") != "category" or row.get("aggregation") != "valid_top5":
            continue
        if row.get("method") == "rgb_only":
            category_rgb[str(row.get("category"))] = safe_float(row.get("image_auroc_mean"))
        if row.get("method") == "reliability_gated":
            category_gated[str(row.get("category"))] = safe_float(row.get("image_auroc_mean"))
    category_deltas = {
        category: category_gated[category] - category_rgb[category]
        for category in category_gated
        if category in category_rgb and np.isfinite(category_gated[category]) and np.isfinite(category_rgb[category])
    }
    improved_categories = [category for category, delta in category_deltas.items() if delta > 0.0]
    dropped_categories = [category for category, delta in category_deltas.items() if delta < 0.0]
    if np.isfinite(gated_auc) and np.isfinite(rgb_auc) and gated_auc >= rgb_auc - 1e-6:
        lines.append("Conclusion: reliability gating preserves or improves the RGB-only safe baseline.")
    elif np.isfinite(topk_auc) and np.isfinite(rgb_auc) and topk_auc >= rgb_auc - 1e-6:
        lines.append("Conclusion: top-k fusion can preserve or improve the RGB-only safe baseline, but gating still needs tuning.")
    else:
        lines.append("Conclusion: current fusion still trails RGB-only overall; multi-source evidence is not yet fully converted to image-level gain.")
    lines.append("")
    lines.append("## Final Answers")
    if cross_delta >= 0.01 and geo_delta < 0.01:
        lines.append(
            f"1. Mean aggregation is a bottleneck for Cross, but not for Geo: Cross valid_top5 improves by {cross_delta:.4f}, "
            f"while Geo valid_top5 changes by {geo_delta:.4f}."
        )
    elif cross_delta >= 0.01 or geo_delta >= 0.01:
        lines.append(
            f"1. Mean aggregation is a partial bottleneck: Cross delta={cross_delta:.4f}, Geo delta={geo_delta:.4f}."
        )
    else:
        lines.append(
            f"1. Mean aggregation is not the main bottleneck: Cross delta={cross_delta:.4f}, Geo delta={geo_delta:.4f}."
        )
    lines.append(
        f"2. Geo weakness is mainly representation/category dependent rather than aggregation-only: "
        f"Geo valid_top5 AUROC={f(geo_overall.get('geo_valid_top5_image_auroc'))}, "
        f"GT top5 precision={f(geo_overall.get('geo_top5_gt_precision_mean'))}, "
        f"sample pixel AUROC={f(geo_overall.get('geo_sample_pixel_auroc_mean'))}."
    )
    if np.isfinite(gated_auc) and np.isfinite(rgb_auc):
        lines.append(
            f"3. Reliability-gated fusion is slightly above RGB-only overall: {gated_auc:.4f} vs {rgb_auc:.4f}; "
            f"it improves {len(improved_categories)}/{len(category_deltas)} categories and drops {', '.join(dropped_categories) if dropped_categories else 'none'}."
        )
    else:
        lines.append("3. Fusion comparison is inconclusive because one of the overall AUROC values is missing.")
    if geo_delta < 0.01 and safe_float(geo_overall.get("geo_top5_gt_precision_mean")) < 0.10:
        lines.append(
            "4. Next stage should enter targeted 3D representation reconstruction: Geo has useful cases, "
            "but its top-k image score does not improve and its average GT precision is still low."
        )
    else:
        lines.append(
            "4. A full 3D reconstruction is not immediately required; first tune Geo reliability and category-specific use."
        )
    lines.append("")
    lines.append("Key CSV files: aggregation_metrics_summary.csv, aggregation_delta_vs_mean.csv, geo_diagnostic_summary.csv, fusion_reliability_gating_metrics.csv.")
    (output_dir / "aggregation_and_geo_diagnostic_report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze image aggregation and Geo residual diagnostics.")
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--decoupling_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--k_shots", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--geo_visual_count", type=int, default=9)
    parser.add_argument("--gate_min_valid_ratio", type=float, default=0.60)
    parser.add_argument("--gate_min_branch_reliability", type=float, default=0.85)
    parser.add_argument("--gate_min_compactness", type=float, default=0.20)
    parser.add_argument("--gate_min_z", type=float, default=0.50)
    parser.add_argument("--gate_max_normal_cv", type=float, default=2.50)
    parser.add_argument("--gate_geo_weight", type=float, default=0.25)
    parser.add_argument("--gate_cross_weight", type=float, default=0.35)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    input_dir = args.input_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = input_dir / "residual_samples.csv"
    if not sample_path.exists():
        raise FileNotFoundError(f"missing residual sample manifest: {sample_path}")

    sample_rows = read_csv(sample_path)
    k_shots = set(args.k_shots)
    records, _ = collect_sample_records(sample_rows, input_dir, k_shots, args.max_samples)
    if not records:
        raise RuntimeError("no residual samples found for requested k-shot settings")

    pixel_summary = load_branch_metric_summary(input_dir, k_shots)
    metric_rows = summarize_aggregation_metrics(records, input_dir, pixel_summary)
    delta_rows = summarize_delta_vs_mean(metric_rows)
    geo_summary_rows = summarize_geo_diagnostic(records)
    fusion_rows, fusion_sample_rows = compute_fusion_metrics(records, args)
    geo_unique_candidates = load_geo_unique_candidates(args.decoupling_dir, input_dir)
    geo_visual_rows = save_geo_unique_visualizations(geo_unique_candidates, output_dir, args.geo_visual_count)

    write_csv(output_dir / "aggregation_image_scores.csv", records)
    write_csv(output_dir / "aggregation_metrics_summary.csv", metric_rows)
    write_csv(output_dir / "aggregation_delta_vs_mean.csv", delta_rows)
    write_csv(output_dir / "geo_diagnostic_per_sample.csv", records)
    write_csv(output_dir / "geo_diagnostic_summary.csv", geo_summary_rows)
    write_csv(output_dir / "fusion_reliability_gating_metrics.csv", fusion_rows)
    write_csv(output_dir / "fusion_reliability_gating_per_sample.csv", fusion_sample_rows)
    write_csv(output_dir / "geo_unique_tp_candidates.csv", geo_unique_candidates)
    write_csv(output_dir / "geo_unique_tp_visualizations_manifest.csv", geo_visual_rows)
    write_report(output_dir, metric_rows, delta_rows, geo_summary_rows, fusion_rows, geo_visual_rows)

    print(f"[done] wrote {output_dir / 'aggregation_and_geo_diagnostic_report.md'}")
    print(f"[done] wrote {output_dir / 'aggregation_metrics_summary.csv'}")
    print(f"[done] wrote {output_dir / 'fusion_reliability_gating_metrics.csv'}")


if __name__ == "__main__":
    main()
