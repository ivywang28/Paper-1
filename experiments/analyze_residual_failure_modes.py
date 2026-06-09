from __future__ import annotations

"""
Analyze failure modes of disentangled RGB-3D residual maps.

This script reads outputs from experiments/run_residual_disentanglement.py and
summarizes residual distribution stability, normal-region variance versus
surface state, and branch response differences by defect type.

Example:
python experiments/analyze_residual_failure_modes.py \
  --input_dir outputs/residual_disentanglement \
  --output_dir outputs/residual_failure_analysis

Fast smoke check after a synthetic residual run:
python experiments/analyze_residual_failure_modes.py \
  --input_dir outputs/residual_disentanglement_smoke \
  --output_dir outputs/residual_failure_analysis_smoke
"""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from run_residual_disentanglement import finite_mad  # noqa: E402


BRANCH_MAPS = {
    "rgb": "R_rgb",
    "geo": "R_geo",
    "cross": "R_cross",
}
STATE_MAPS = {
    "texture_complexity": "texture_complexity_map",
    "curvature": "curvature_map",
    "boundary_distance": "boundary_distance_map",
    "point_sparsity": "point_sparsity_map",
}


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


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resolve_npz_path(raw: str, manifest_path: Path) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    candidate = manifest_path.parent / path
    if candidate.exists():
        return candidate
    return path


def finite_stats(values: np.ndarray) -> dict[str, float]:
    vals = values[np.isfinite(values)].astype(np.float32)
    if vals.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "variance": float("nan"), "mad": float("nan"), "cv": float("nan")}
    mean = float(vals.mean())
    std = float(vals.std(ddof=0))
    return {
        "mean": mean,
        "std": std,
        "variance": float(vals.var(ddof=0)),
        "mad": finite_mad(vals),
        "cv": float(std / max(abs(mean), 1e-6)),
    }


def make_bin_edges(values: np.ndarray, bins: int) -> np.ndarray:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return np.linspace(0.0, 1.0, bins + 1, dtype=np.float32)
    lo = float(vals.min())
    hi = float(vals.max())
    if hi <= lo:
        hi = lo + max(abs(lo), 1.0) * 1e-6
    edges = np.quantile(vals, np.linspace(0.0, 1.0, bins + 1)).astype(np.float64)
    eps = max(abs(hi - lo), 1.0) * 1e-9
    for idx in range(1, len(edges)):
        if edges[idx] <= edges[idx - 1]:
            edges[idx] = edges[idx - 1] + eps
    return edges.astype(np.float32)


def metadata_value(row: dict[str, str], key: str, default: str = "") -> str:
    value = row.get(key, default)
    return default if value is None else value


def add_values(grouped: dict[tuple[Any, ...], list[np.ndarray]], key: tuple[Any, ...], values: np.ndarray) -> None:
    vals = values[np.isfinite(values)].astype(np.float32)
    if vals.size:
        grouped.setdefault(key, []).append(vals)


def analyze_samples(manifest_paths: list[Path], state_bins: int = 5) -> list[dict[str, Any]]:
    residual_groups: dict[tuple[Any, ...], list[np.ndarray]] = {}
    defect_normal_groups: dict[tuple[Any, ...], list[np.ndarray]] = {}
    defect_anomaly_groups: dict[tuple[Any, ...], list[np.ndarray]] = {}
    state_rows: list[dict[str, Any]] = []

    for manifest_path in manifest_paths:
        for row in read_manifest(manifest_path):
            npz_path = resolve_npz_path(metadata_value(row, "npz_path"), manifest_path)
            if not npz_path.exists():
                continue
            with np.load(npz_path) as data:
                gt = data["gt_mask"].astype(np.uint8) > 0
                valid = data["valid_mask"].astype(bool) if "valid_mask" in data.files else np.ones(gt.shape, dtype=bool)
                category = metadata_value(row, "category", "unknown")
                k_shot = int(float(metadata_value(row, "k_shot", "0")))
                repeat_idx = int(float(metadata_value(row, "repeat_idx", "0")))
                seed = int(float(metadata_value(row, "seed", "0")))
                defect_type = metadata_value(row, "defect_type", "unknown")
                image_label = int(float(metadata_value(row, "image_label", "0")))

                normal_mask = valid & ~gt
                anomaly_mask = valid & gt
                for branch, array_name in BRANCH_MAPS.items():
                    residual = data[array_name].astype(np.float32)
                    add_values(
                        residual_groups,
                        (category, k_shot, repeat_idx, seed, branch),
                        residual[valid],
                    )
                    add_values(
                        defect_normal_groups,
                        (category, k_shot, defect_type, image_label, branch),
                        residual[normal_mask],
                    )
                    add_values(
                        defect_anomaly_groups,
                        (category, k_shot, defect_type, image_label, branch),
                        residual[anomaly_mask],
                    )

                    for state_name, state_array in STATE_MAPS.items():
                        if state_array not in data.files:
                            continue
                        state = data[state_array].astype(np.float32)
                        state_values = state[normal_mask & np.isfinite(state) & np.isfinite(residual)]
                        residual_values = residual[normal_mask & np.isfinite(state) & np.isfinite(residual)]
                        if state_values.size == 0:
                            continue
                        edges = make_bin_edges(state_values, state_bins)
                        bin_ids = np.digitize(state_values, edges[1:-1], right=False)
                        for bin_idx in range(len(edges) - 1):
                            vals = residual_values[bin_ids == bin_idx]
                            stats = finite_stats(vals)
                            state_rows.append(
                                {
                                    "analysis_type": "state_relation",
                                    "category": category,
                                    "k_shot": k_shot,
                                    "repeat_idx": repeat_idx,
                                    "seed": seed,
                                    "defect_type": defect_type,
                                    "image_label": image_label,
                                    "branch": branch,
                                    "state_metric": state_name,
                                    "bin_index": bin_idx,
                                    "bin_min": float(edges[bin_idx]),
                                    "bin_max": float(edges[bin_idx + 1]),
                                    "n_patches": int(vals.size),
                                    **stats,
                                }
                            )

    rows: list[dict[str, Any]] = []
    for (category, k_shot, repeat_idx, seed, branch), parts in sorted(residual_groups.items()):
        vals = np.concatenate(parts, axis=0)
        rows.append(
            {
                "analysis_type": "residual_distribution",
                "category": category,
                "k_shot": k_shot,
                "repeat_idx": repeat_idx,
                "seed": seed,
                "branch": branch,
                "n_patches": int(vals.size),
                **finite_stats(vals),
            }
        )

    defect_keys = sorted(set(defect_normal_groups) | set(defect_anomaly_groups))
    for key in defect_keys:
        category, k_shot, defect_type, image_label, branch = key
        normal_vals = np.concatenate(defect_normal_groups.get(key, [np.array([], dtype=np.float32)]), axis=0)
        anomaly_vals = np.concatenate(defect_anomaly_groups.get(key, [np.array([], dtype=np.float32)]), axis=0)
        normal_stats = finite_stats(normal_vals)
        anomaly_stats = finite_stats(anomaly_vals)
        rows.append(
            {
                "analysis_type": "defect_response",
                "category": category,
                "k_shot": k_shot,
                "defect_type": defect_type,
                "image_label": image_label,
                "branch": branch,
                "normal_n_patches": int(normal_vals.size),
                "anomaly_n_patches": int(anomaly_vals.size),
                "normal_mean": normal_stats["mean"],
                "anomaly_mean": anomaly_stats["mean"],
                "response_gap": float(anomaly_stats["mean"] - normal_stats["mean"])
                if math.isfinite(anomaly_stats["mean"]) and math.isfinite(normal_stats["mean"])
                else float("nan"),
                "normal_std": normal_stats["std"],
                "anomaly_std": anomaly_stats["std"],
            }
        )

    rows.extend(state_rows)
    return rows


def mean_by_key(rows: list[dict[str, Any]], analysis_type: str, key_fields: list[str], value_field: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[float]] = {}
    for row in rows:
        if row.get("analysis_type") != analysis_type:
            continue
        value = row.get(value_field)
        try:
            f = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(f):
            continue
        key = tuple(row.get(field) for field in key_fields)
        grouped.setdefault(key, []).append(f)
    out = []
    for key, values in grouped.items():
        current = {field: key[idx] for idx, field in enumerate(key_fields)}
        current[value_field] = float(np.mean(values))
        out.append(current)
    return out


def plot_outputs(rows: list[dict[str, Any]], output_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    cv_rows = mean_by_key(rows, "residual_distribution", ["k_shot", "branch"], "cv")
    if cv_rows:
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        for branch in sorted({r["branch"] for r in cv_rows}):
            branch_rows = sorted([r for r in cv_rows if r["branch"] == branch], key=lambda x: int(x["k_shot"]))
            ax.plot([int(r["k_shot"]) for r in branch_rows], [float(r["cv"]) for r in branch_rows], marker="o", label=branch)
        ax.set_xlabel("k-shot")
        ax.set_ylabel("Residual CV")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "kshot_residual_cv.png", dpi=220)
        plt.close(fig)

    state_rows = mean_by_key(rows, "state_relation", ["state_metric", "branch", "bin_index"], "variance")
    if state_rows:
        fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), sharey=True)
        for ax, state in zip(axes, STATE_MAPS):
            for branch in sorted({r["branch"] for r in state_rows if r["state_metric"] == state}):
                branch_rows = sorted(
                    [r for r in state_rows if r["state_metric"] == state and r["branch"] == branch],
                    key=lambda x: int(x["bin_index"]),
                )
                ax.plot([int(r["bin_index"]) for r in branch_rows], [float(r["variance"]) for r in branch_rows], marker="o", label=branch)
            ax.set_title(state)
            ax.set_xlabel("state bin")
        axes[0].set_ylabel("normal residual variance")
        axes[-1].legend()
        fig.tight_layout()
        fig.savefig(output_dir / "state_residual_variance.png", dpi=220)
        plt.close(fig)

    defect_rows = mean_by_key(rows, "defect_response", ["defect_type", "branch"], "response_gap")
    if defect_rows:
        branches = sorted({r["branch"] for r in defect_rows})
        defects = sorted({r["defect_type"] for r in defect_rows})
        x = np.arange(len(defects))
        width = 0.8 / max(len(branches), 1)
        fig, ax = plt.subplots(figsize=(max(5.5, len(defects) * 0.8), 3.2))
        for idx, branch in enumerate(branches):
            vals = []
            for defect in defects:
                match = [r for r in defect_rows if r["defect_type"] == defect and r["branch"] == branch]
                vals.append(float(match[0]["response_gap"]) if match else float("nan"))
            ax.bar(x + idx * width, vals, width=width, label=branch)
        ax.set_xticks(x + width * (len(branches) - 1) / 2)
        ax.set_xticklabels(defects, rotation=35, ha="right")
        ax.set_ylabel("anomaly-normal response gap")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "defect_branch_response.png", dpi=220)
        plt.close(fig)


def find_manifest_paths(input_dir: Path) -> list[Path]:
    if input_dir.is_file():
        return [input_dir]
    paths = sorted(input_dir.rglob("residual_samples.csv"))
    if not paths:
        raise FileNotFoundError(f"No residual_samples.csv found under {input_dir}")
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze RGB-3D residual failure modes.")
    parser.add_argument("--input_dir", "--input-dir", dest="input_dir", type=Path, default=Path("outputs/residual_disentanglement"))
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", type=Path, default=Path("outputs/residual_failure_analysis"))
    parser.add_argument("--state_bins", "--state-bins", dest="state_bins", type=int, default=5)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifests = find_manifest_paths(args.input_dir)
    rows = analyze_samples(manifests, args.state_bins)
    write_csv(args.output_dir / "residual_failure_stats.csv", rows)
    plot_outputs(rows, args.output_dir)
    print(f"[done] wrote {args.output_dir / 'residual_failure_stats.csv'}")


if __name__ == "__main__":
    main()
