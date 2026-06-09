from __future__ import annotations

"""
Run controlled perturbation probes for disentangled RGB-3D residual maps.

The probe reconstructs the same support memory used by
experiments/run_residual_disentanglement.py, perturbs normal query inputs, then
re-extracts RGB/3D features and recomputes R_rgb, R_geo and R_cross.

Example:
python experiments/run_residual_perturbation_probe.py \
  --input_dir outputs/residual_disentanglement_dinov2_surface_adapter_vfilter \
  --output_dir outputs/residual_perturbation_probe_dinov2_vfilter \
  --categories bagel cookie dowel foam tire \
  --k_shots 1 16 \
  --samples_per_category 2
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
from PIL import Image, ImageFilter

EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from region_residual_probe import (  # noqa: E402
    DINOv2RGBExtractor,
    Sample,
    extract_rgb_features,
    extract_xyz_features,
    list_samples,
    patch_max,
    read_xyz_tiff,
)
from residual_adapters import DINOv3RGBExtractor, extract_rgb_texture_adapter_features  # noqa: E402
from run_residual_disentanglement import (  # noqa: E402
    LoadedSample,
    apply_geo_adapter_features,
    compute_branch_residuals,
    normalize_to_uint8,
    discover_mvtec3d_categories,
    image_score_from_map,
    load_real_category,
    parse_args as parse_residual_args,
    select_support,
    surface_state_from_xyz,
    texture_complexity_from_rgb,
    valid_patch_mask_from_xyz,
    xyz_depth_visualization,
)

BRANCHES = ("rgb", "geo", "cross")
PERTURBATIONS = (
    ("rgb_color_shift", "rgb_only", "rgb"),
    ("rgb_texture_noise", "rgb_only", "rgb"),
    ("rgb_local_blur", "rgb_only", "rgb"),
    ("rgb_brightness", "rgb_only", "rgb"),
    ("geo_depth_bump", "geo_only", "geo"),
    ("geo_depth_dent", "geo_only", "geo"),
    ("geo_height_offset", "geo_only", "geo"),
    ("geo_normal_ramp", "geo_only", "geo"),
)

FEATURE_CROSS_ONLY_PERTURBATIONS = (
    "cross_feature_shift_1",
    "cross_feature_shift_2",
    "cross_feature_shift_4",
    "cross_feature_block_shuffle",
    "cross_feature_same_category_swap",
)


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


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        if value in (None, "", "nan", "None"):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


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


def local_box(height: int, width: int, ratio: float = 0.25) -> tuple[int, int, int, int]:
    box_h = max(4, int(round(height * ratio)))
    box_w = max(4, int(round(width * ratio)))
    y0 = max(0, (height - box_h) // 2)
    x0 = max(0, (width - box_w) // 2)
    return y0, x0, min(height, y0 + box_h), min(width, x0 + box_w)


def patch_mask_from_box(shape: tuple[int, int], grid: int, box: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    y0, x0, y1, x1 = box
    mask[y0:y1, x0:x1] = 255
    return patch_max(mask, grid)


def finite_z_amplitude(xyz: np.ndarray, fraction: float = 0.08) -> float:
    z = xyz[..., 2]
    valid = np.isfinite(z) & (np.abs(xyz).sum(axis=-1) > 1e-12)
    if not valid.any():
        return 1.0
    lo, hi = np.percentile(z[valid], [5, 95])
    return float(max(abs(hi - lo) * fraction, 1e-3))


def apply_rgb_perturbation(rgb: np.ndarray, kind: str, box: tuple[int, int, int, int], rng: np.random.Generator) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    y0, x0, y1, x1 = box
    region = out[y0:y1, x0:x1]
    if kind == "rgb_color_shift":
        region += np.array([45.0, -25.0, 30.0], dtype=np.float32)
    elif kind == "rgb_texture_noise":
        region += rng.normal(0.0, 35.0, size=region.shape).astype(np.float32)
    elif kind == "rgb_brightness":
        region *= 1.35
        region += 10.0
    elif kind == "rgb_local_blur":
        patch = Image.fromarray(np.clip(region, 0, 255).astype(np.uint8), mode="RGB")
        patch = patch.filter(ImageFilter.GaussianBlur(radius=3))
        region[...] = np.asarray(patch).astype(np.float32)
    else:
        raise ValueError(f"Unknown RGB perturbation: {kind}")
    out[y0:y1, x0:x1] = region
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_geo_perturbation(
    xyz: np.ndarray,
    kind: str,
    box: tuple[int, int, int, int],
    rng: np.random.Generator,
    replacement_xyz: np.ndarray | None = None,
) -> np.ndarray:
    out = xyz.astype(np.float32).copy()
    y0, x0, y1, x1 = box
    amp = finite_z_amplitude(out)
    region = out[y0:y1, x0:x1]
    valid = np.isfinite(region).all(axis=-1) & (np.abs(region).sum(axis=-1) > 1e-12)
    if kind == "geo_depth_bump":
        region[..., 2] = np.where(valid, region[..., 2] + amp, region[..., 2])
    elif kind == "geo_depth_dent":
        region[..., 2] = np.where(valid, region[..., 2] - amp, region[..., 2])
    elif kind == "geo_height_offset":
        region[..., 2] = np.where(valid, region[..., 2] + 1.5 * amp, region[..., 2])
    elif kind == "geo_normal_ramp":
        yy, xx = np.indices(valid.shape)
        ramp = ((xx - xx.mean()) + (yy - yy.mean())) / max(max(valid.shape), 1)
        region[..., 2] = np.where(valid, region[..., 2] + amp * ramp.astype(np.float32), region[..., 2])
    elif kind == "corr_depth_patch_shift":
        dy = max(1, (y1 - y0) // 2)
        dx = max(1, (x1 - x0) // 2)
        sy0 = min(max(0, y0 + dy), out.shape[0] - (y1 - y0))
        sx0 = min(max(0, x0 + dx), out.shape[1] - (x1 - x0))
        region[...] = out[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
    elif kind == "corr_depth_patch_shuffle":
        flat = region.reshape(-1, region.shape[-1]).copy()
        rng.shuffle(flat, axis=0)
        region[...] = flat.reshape(region.shape)
    elif kind == "corr_normal_3d_replace":
        if replacement_xyz is None:
            raise ValueError("replacement_xyz is required for corr_normal_3d_replace")
        region[...] = replacement_xyz[y0:y1, x0:x1]
    else:
        raise ValueError(f"Unknown geometry perturbation: {kind}")
    out[y0:y1, x0:x1] = region
    return out.astype(np.float32)


def load_gt(sample: Sample, rgb_shape: tuple[int, int]) -> np.ndarray:
    if sample.gt_path.exists():
        return np.asarray(Image.open(sample.gt_path).convert("L"), dtype=np.uint8)
    return np.zeros(rgb_shape, dtype=np.uint8)


def build_loaded_from_arrays(
    sample: Sample,
    rgb: np.ndarray,
    xyz: np.ndarray,
    patch_gt: np.ndarray,
    args: argparse.Namespace,
    rgb_extractor: Any,
    defect_type: str,
    image_label: int,
) -> LoadedSample:
    if args.rgb_feature == "handcrafted":
        rgb_feat = extract_rgb_features(rgb, args.grid)
    elif args.rgb_feature in {"dinov2", "dinov3"}:
        if rgb_extractor is None:
            raise ValueError(f"rgb_extractor is required for {args.rgb_feature}")
        rgb_feat = rgb_extractor(rgb, args.grid)
    else:
        raise ValueError(f"Unsupported rgb_feature={args.rgb_feature}")
    if args.use_rgb_texture_adapter:
        rgb_feat = np.concatenate([rgb_feat.astype(np.float32), extract_rgb_texture_adapter_features(rgb, args.grid)], axis=1)
    geo_base = extract_xyz_features(xyz, args.grid)
    geo_feat = apply_geo_adapter_features(geo_base.astype(np.float32), xyz, args)
    states = {**texture_complexity_from_rgb(rgb, args.grid), **surface_state_from_xyz(xyz, args.grid)}
    return LoadedSample(
        category=sample.category,
        split=sample.split,
        defect_type=defect_type,
        sample_id=sample.sample_id,
        image_label=image_label,
        rgb_feat=rgb_feat.astype(np.float32),
        geo_feat=geo_feat.astype(np.float32),
        patch_gt=patch_gt.astype(np.uint8),
        valid_mask=valid_patch_mask_from_xyz(xyz, args.grid, args.min_valid_patch_ratio).astype(bool),
        states=states,
        rgb_image=rgb.astype(np.uint8),
        xyz_vis=xyz_depth_visualization(xyz),
    )


def load_config_args(input_dir: Path) -> argparse.Namespace:
    config_path = input_dir / "run_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing run_config.json: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    args = parse_residual_args([])
    for key, value in config.items():
        if hasattr(args, key):
            setattr(args, key, value)
    args.data_root = Path(args.data_root)
    args.output_dir = Path(config.get("output_dir", input_dir))
    args.cache_dir = input_dir / "feature_cache"
    return args


def choose_good_queries(data_root: Path, category: str, count: int) -> list[Sample]:
    samples = [s for s in list_samples(data_root, category, "test") if s.defect_type == "good"]
    return samples[:count]


def score_maps(residuals: dict[str, np.ndarray], valid_masks: list[np.ndarray], topk_ratio: float) -> dict[tuple[int, str], float]:
    scores: dict[tuple[int, str], float] = {}
    for idx, valid in enumerate(valid_masks):
        for branch, key in (("rgb", "R_rgb"), ("geo", "R_geo"), ("cross", "R_cross")):
            scores[(idx, branch)] = image_score_from_map(residuals[key][idx], valid.reshape(-1), topk_ratio)
    return scores


def map_scale(residuals: dict[str, np.ndarray], idx: int, branch: str, valid: np.ndarray) -> float:
    vals = residuals[f"R_{branch}"][idx][valid.reshape(-1)]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    return float(max(vals.std(), 1e-6))



def shift_geo_features(geo_feat: np.ndarray, grid: int, shift: int) -> tuple[np.ndarray, np.ndarray]:
    arr = geo_feat.reshape(grid, grid, -1)
    shifted = np.roll(arr, shift=shift, axis=1).reshape(grid * grid, -1)
    return shifted.astype(np.float32), np.ones(grid * grid, dtype=np.uint8)


def block_shuffle_geo_features(geo_feat: np.ndarray, grid: int, rng: np.random.Generator, block_side: int = 4) -> tuple[np.ndarray, np.ndarray]:
    arr = geo_feat.reshape(grid, grid, -1).copy()
    block_side = max(1, min(block_side, grid))
    ys = list(range(0, grid, block_side))
    xs = list(range(0, grid, block_side))
    blocks = [(y, x, arr[y : min(y + block_side, grid), x : min(x + block_side, grid)].copy()) for y in ys for x in xs]
    payloads = [b[2] for b in blocks]
    rng.shuffle(payloads)
    out = arr.copy()
    for (y, x, _), payload in zip(blocks, payloads):
        out[y : y + payload.shape[0], x : x + payload.shape[1]] = payload
    return out.reshape(grid * grid, -1).astype(np.float32), np.ones(grid * grid, dtype=np.uint8)


def feature_cross_geo_variant(
    base_geo: np.ndarray,
    replacement_geo: np.ndarray,
    kind: str,
    grid: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if kind == "cross_feature_shift_1":
        return shift_geo_features(base_geo, grid, 1)
    if kind == "cross_feature_shift_2":
        return shift_geo_features(base_geo, grid, 2)
    if kind == "cross_feature_shift_4":
        return shift_geo_features(base_geo, grid, 4)
    if kind == "cross_feature_block_shuffle":
        return block_shuffle_geo_features(base_geo, grid, rng)
    if kind == "cross_feature_same_category_swap":
        return replacement_geo.astype(np.float32, copy=True), np.ones(grid * grid, dtype=np.uint8)
    raise ValueError(f"Unknown cross-only perturbation: {kind}")


def save_gray(values: np.ndarray, path: Path, size: int = 160) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(normalize_to_uint8(values), mode="L").resize((size, size), Image.Resampling.NEAREST).save(path)


def save_cross_only_heatmaps(
    out_dir: Path,
    base_residuals: dict[str, np.ndarray],
    pert_residuals: dict[str, np.ndarray],
    mismatch_mask: np.ndarray,
    grid: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for branch in BRANCHES:
        arrays[f"original_R_{branch}"] = base_residuals[f"R_{branch}"][0].reshape(grid, grid).astype(np.float32)
        arrays[f"perturbed_R_{branch}"] = pert_residuals[f"R_{branch}"][0].reshape(grid, grid).astype(np.float32)
    arrays["delta_R_cross"] = arrays["perturbed_R_cross"] - arrays["original_R_cross"]
    arrays["mismatch_region_mask"] = mismatch_mask.reshape(grid, grid).astype(np.uint8)
    np.savez_compressed(out_dir / "cross_only_maps.npz", **arrays)
    for name, arr in arrays.items():
        save_gray(arr.astype(np.float32), out_dir / f"{name}.png")


def summarize_cross_only_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["perturbation_type"])].append(row)
    out: list[dict[str, Any]] = []
    for ptype, parts in sorted(groups.items()):
        dominance = [safe_float(p.get("cross_dominates"), 0.0) for p in parts]
        out.append(
            {
                "scope": "type",
                "perturbation_type": ptype,
                "n": len(parts),
                "delta_rgb_mean": finite_mean([safe_float(p.get("delta_rgb")) for p in parts]),
                "delta_geo_mean": finite_mean([safe_float(p.get("delta_geo")) for p in parts]),
                "delta_cross_mean": finite_mean([safe_float(p.get("delta_cross")) for p in parts]),
                "z_rgb_mean": finite_mean([safe_float(p.get("z_rgb")) for p in parts]),
                "z_geo_mean": finite_mean([safe_float(p.get("z_geo")) for p in parts]),
                "z_cross_mean": finite_mean([safe_float(p.get("z_cross")) for p in parts]),
                "cross_dominance_rate": finite_mean(dominance),
                "cross_geo_response_ratio_mean": finite_mean([safe_float(p.get("cross_geo_response_ratio")) for p in parts]),
            }
        )
    if rows:
        out.append(
            {
                "scope": "overall",
                "perturbation_type": "ALL_CROSS_ONLY",
                "n": len(rows),
                "delta_rgb_mean": finite_mean([safe_float(p.get("delta_rgb")) for p in rows]),
                "delta_geo_mean": finite_mean([safe_float(p.get("delta_geo")) for p in rows]),
                "delta_cross_mean": finite_mean([safe_float(p.get("delta_cross")) for p in rows]),
                "z_rgb_mean": finite_mean([safe_float(p.get("z_rgb")) for p in rows]),
                "z_geo_mean": finite_mean([safe_float(p.get("z_geo")) for p in rows]),
                "z_cross_mean": finite_mean([safe_float(p.get("z_cross")) for p in rows]),
                "cross_dominance_rate": finite_mean([safe_float(p.get("cross_dominates"), 0.0) for p in rows]),
                "cross_geo_response_ratio_mean": finite_mean([safe_float(p.get("cross_geo_response_ratio")) for p in rows]),
            }
        )
    return out
def summarize_perturbation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["perturbation_family"]), str(row["perturbation_type"]), str(row["branch"]))].append(row)
    out: list[dict[str, Any]] = []
    for (family, ptype, branch), parts in sorted(groups.items()):
        out.append(
            {
                "scope": "type_branch",
                "perturbation_family": family,
                "perturbation_type": ptype,
                "branch": branch,
                "expected_branch": parts[0].get("expected_branch", ""),
                "n": len(parts),
                "score_increase_mean": finite_mean([safe_float(p.get("score_increase")) for p in parts]),
                "score_increase_std": finite_std([safe_float(p.get("score_increase")) for p in parts]),
                "z_score_increase_mean": finite_mean([safe_float(p.get("z_score_increase")) for p in parts]),
                "z_score_increase_std": finite_std([safe_float(p.get("z_score_increase")) for p in parts]),
            }
        )
    family_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in out:
        if row["scope"] == "type_branch":
            family_groups[str(row["perturbation_family"])].append(row)
    for family, parts in sorted(family_groups.items()):
        branch_means: dict[str, list[float]] = defaultdict(list)
        expected = ""
        for part in parts:
            branch_means[str(part["branch"])].append(safe_float(part.get("z_score_increase_mean")))
            expected = str(part.get("expected_branch", expected))
        branch_score = {branch: finite_mean(vals) for branch, vals in branch_means.items()}
        winning = max(branch_score, key=lambda b: branch_score[b]) if branch_score else ""
        out.append(
            {
                "scope": "family",
                "perturbation_family": family,
                "expected_branch": expected,
                "winning_branch": winning,
                "rgb_z_score_increase_mean": branch_score.get("rgb", float("nan")),
                "geo_z_score_increase_mean": branch_score.get("geo", float("nan")),
                "cross_z_score_increase_mean": branch_score.get("cross", float("nan")),
                "matches_expected": int(winning == expected),
            }
        )
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled residual perturbation probe.")
    parser.add_argument("--input_dir", "--input-dir", dest="input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--max_categories", "--max-categories", dest="max_categories", type=int, default=None)
    parser.add_argument("--k_shots", "--k-shots", dest="k_shots", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--samples_per_category", "--samples-per-category", dest="samples_per_category", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patch_ratio", "--patch-ratio", dest="patch_ratio", type=float, default=0.25)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    probe_args = parse_args(argv)
    input_dir = probe_args.input_dir.resolve()
    output_dir = probe_args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    args = load_config_args(input_dir)
    args.k_shots = probe_args.k_shots
    args.repeats = probe_args.repeats
    args.seed = probe_args.seed
    args.output_dir = input_dir

    if args.rgb_feature == "dinov2":
        print(f"[setup] loading {args.dinov2_model} on device={args.device}")
        rgb_extractor = DINOv2RGBExtractor(args.dinov2_model, args.dinov2_image_size, args.device)
    elif args.rgb_feature == "dinov3":
        print(f"[setup] loading {args.dinov3_model} on device={args.device}")
        rgb_extractor = DINOv3RGBExtractor(args.dinov3_model, args.dinov3_image_size, args.device)
    else:
        rgb_extractor = None

    categories = probe_args.categories or discover_mvtec3d_categories(args.data_root)
    if probe_args.max_categories is not None:
        categories = categories[: probe_args.max_categories]

    payload_cache: dict[str, dict[str, np.ndarray]] = {}
    state_cache: dict[str, dict[str, np.ndarray]] = {}
    all_rows: list[dict[str, Any]] = []
    cross_only_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(probe_args.seed)
    for category in categories:
        loaded_category, train_good, _ = load_real_category(args, category, args.cache_dir, rgb_extractor, payload_cache, state_cache)
        raw_queries = choose_good_queries(args.data_root, category, probe_args.samples_per_category)
        replacement_pool = [s for s in list_samples(args.data_root, category, "test") if s.defect_type == "good"]
        print(f"[probe] category={loaded_category} normal_queries={len(raw_queries)} k={args.k_shots}")
        for k_shot in args.k_shots:
            for repeat_idx in range(args.repeats):
                run_seed = args.seed + repeat_idx
                support = select_support(train_good, k_shot, run_seed)
                for raw_sample in raw_queries:
                    rgb = np.asarray(Image.open(raw_sample.rgb_path).convert("RGB"), dtype=np.uint8)
                    xyz = read_xyz_tiff(raw_sample.xyz_path)
                    box = local_box(rgb.shape[0], rgb.shape[1], probe_args.patch_ratio)
                    base_patch_gt = np.zeros(args.grid * args.grid, dtype=np.uint8)
                    perturb_patch_gt = patch_mask_from_box(rgb.shape[:2], args.grid, box)
                    variants: list[tuple[str, str, str, LoadedSample]] = []
                    variants.append(
                        (
                            "original",
                            "baseline",
                            "none",
                            build_loaded_from_arrays(raw_sample, rgb, xyz, base_patch_gt, args, rgb_extractor, "good", 0),
                        )
                    )
                    repl = replacement_pool[1] if len(replacement_pool) > 1 and replacement_pool[0].sample_id == raw_sample.sample_id else replacement_pool[0]
                    replacement_xyz = read_xyz_tiff(repl.xyz_path)
                    for ptype, family, expected in PERTURBATIONS:
                        if family == "rgb_only":
                            prgb = apply_rgb_perturbation(rgb, ptype, box, rng)
                            pxyz = xyz
                        else:
                            prgb = rgb
                            pxyz = apply_geo_perturbation(xyz, ptype, box, rng, replacement_xyz)
                        variants.append(
                            (
                                ptype,
                                family,
                                expected,
                                build_loaded_from_arrays(raw_sample, prgb, pxyz, perturb_patch_gt, args, rgb_extractor, ptype, 1),
                            )
                        )
                    residuals = compute_branch_residuals(support=support, queries=[v[3] for v in variants], args=args)
                    valid_masks = [v[3].valid_mask for v in variants]
                    scores = score_maps(residuals, valid_masks, args.image_topk_ratio)
                    base_idx = 0
                    for idx, (ptype, family, expected, _) in enumerate(variants[1:], start=1):
                        for branch in BRANCHES:
                            base_score = scores[(base_idx, branch)]
                            pert_score = scores[(idx, branch)]
                            scale = map_scale(residuals, base_idx, branch, valid_masks[base_idx])
                            all_rows.append(
                                {
                                    "category": loaded_category,
                                    "k_shot": k_shot,
                                    "repeat_idx": repeat_idx,
                                    "seed": run_seed,
                                    "sample_id": raw_sample.sample_id,
                                    "perturbation_type": ptype,
                                    "perturbation_family": family,
                                    "expected_branch": expected,
                                    "branch": branch,
                                    "base_score": base_score,
                                    "perturbed_score": pert_score,
                                    "score_increase": pert_score - base_score,
                                    "z_score_increase": (pert_score - base_score) / scale,
                                }
                            )

                    base_query = variants[0][3]
                    replacement_rgb = np.asarray(Image.open(repl.rgb_path).convert("RGB"), dtype=np.uint8)
                    replacement_loaded = build_loaded_from_arrays(
                        repl,
                        replacement_rgb,
                        replacement_xyz,
                        base_patch_gt,
                        args,
                        rgb_extractor,
                        "good",
                        0,
                    )
                    base_residuals = compute_branch_residuals(support=support, queries=[base_query], args=args)
                    base_scores = score_maps(base_residuals, [base_query.valid_mask], args.image_topk_ratio)
                    base_scales = {branch: map_scale(base_residuals, 0, branch, base_query.valid_mask) for branch in BRANCHES}
                    for ptype in FEATURE_CROSS_ONLY_PERTURBATIONS:
                        geo_cross, mismatch_mask = feature_cross_geo_variant(
                            base_query.geo_feat,
                            replacement_loaded.geo_feat,
                            ptype,
                            args.grid,
                            rng,
                        )
                        cross_residuals = compute_branch_residuals(
                            support=support,
                            queries=[base_query],
                            args=args,
                            query_geo_for_cross=geo_cross,
                        )
                        cross_scores = score_maps(cross_residuals, [base_query.valid_mask], args.image_topk_ratio)
                        delta = {branch: cross_scores[(0, branch)] - base_scores[(0, branch)] for branch in BRANCHES}
                        z_delta = {branch: delta[branch] / base_scales[branch] for branch in BRANCHES}
                        cross_geo_ratio = delta["cross"] / max(abs(delta["geo"]), 1e-6)
                        dominates = int(delta["cross"] > delta["rgb"] and delta["cross"] > delta["geo"])
                        heat_dir = (
                            output_dir
                            / "feature_cross_heatmaps"
                            / loaded_category
                            / f"k{k_shot}"
                            / f"repeat_{repeat_idx:02d}_seed_{run_seed}"
                            / raw_sample.sample_id
                            / ptype
                        )
                        save_cross_only_heatmaps(heat_dir, base_residuals, cross_residuals, mismatch_mask, args.grid)
                        cross_only_rows.append(
                            {
                                "category": loaded_category,
                                "k_shot": k_shot,
                                "repeat_idx": repeat_idx,
                                "seed": run_seed,
                                "sample_id": raw_sample.sample_id,
                                "perturbation_type": ptype,
                                "perturbation_family": "feature_cross_only",
                                "expected_branch": "cross",
                                "delta_rgb": delta["rgb"],
                                "delta_geo": delta["geo"],
                                "delta_cross": delta["cross"],
                                "z_rgb": z_delta["rgb"],
                                "z_geo": z_delta["geo"],
                                "z_cross": z_delta["cross"],
                                "cross_dominates": dominates,
                                "cross_geo_response_ratio": cross_geo_ratio,
                                "heatmap_dir": str(heat_dir),
                            }
                        )

    summary_rows = summarize_perturbation_rows(all_rows)
    cross_only_summary = summarize_cross_only_rows(cross_only_rows)
    write_csv(output_dir / "perturbation_response_per_sample.csv", all_rows)
    write_csv(output_dir / "perturbation_response_summary.csv", summary_rows)
    write_csv(output_dir / "feature_cross_only_response.csv", cross_only_rows)
    write_csv(output_dir / "feature_cross_only_summary.csv", cross_only_summary)
    print(f"[done] wrote {output_dir / 'perturbation_response_per_sample.csv'}")
    print(f"[done] wrote {output_dir / 'perturbation_response_summary.csv'}")
    print(f"[done] wrote {output_dir / 'feature_cross_only_response.csv'}")
    print(f"[done] wrote {output_dir / 'feature_cross_only_summary.csv'}")


if __name__ == "__main__":
    main()



