from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from region_residual_probe import (  # noqa: E402
    DINOv2RGBExtractor,
    NearestMemory,
    cache_path,
    fit_region_memory,
    list_samples,
    load_or_extract,
    patch_positions,
    query_global,
    query_region,
    read_xyz_tiff,
    standardize,
    standardize_fit,
)


DEFAULT_CATEGORIES = [
    "bagel",
    "cable_gland",
    "carrot",
    "cookie",
    "dowel",
    "foam",
    "peach",
    "potato",
    "rope",
    "tire",
]

APPEARANCE_WORDS = {
    "color",
    "contamination",
    "discoloration",
    "glue",
    "scratch",
    "spot",
    "stain",
    "texture",
}
GEOMETRY_WORDS = {
    "bent",
    "broken",
    "bump",
    "crack",
    "deformation",
    "dent",
    "missing",
    "rough",
    "thread",
}
MIXED_WORDS = {
    "combined",
    "cut",
    "fold",
    "hole",
    "tear",
}


def mask_to_bbox(mask: np.ndarray) -> list[int]:
    """Return [x1, y1, x2, y2] for a binary anomaly mask."""
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def mask_to_patch_tokens(mask: np.ndarray, grid: int, min_ratio: float) -> list[list[int]]:
    """Convert a pixel mask to anomalous patch coordinates on a grid."""
    h, w = mask.shape[:2]
    tokens: list[list[int]] = []
    for r in range(grid):
        y0 = int(round(r * h / grid))
        y1 = int(round((r + 1) * h / grid))
        for c in range(grid):
            x0 = int(round(c * w / grid))
            x1 = int(round((c + 1) * w / grid))
            patch = mask[y0:y1, x0:x1]
            if patch.size and float((patch > 0).mean()) >= min_ratio:
                tokens.append([r, c])
    return tokens


def robust_effect_score(scores: np.ndarray, patch_gt: np.ndarray) -> float:
    """Measure foreground-vs-background residual separation for one image."""
    fg = scores[patch_gt > 0]
    bg = scores[patch_gt == 0]
    if fg.size == 0 or bg.size == 0:
        return 0.0
    iqr = np.percentile(bg, 75) - np.percentile(bg, 25)
    effect = (np.median(fg) - np.median(bg)) / max(float(iqr), 1e-6)
    return float(max(0.0, effect))


def safe_patch_auroc(patch_gt: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(patch_gt)) < 2:
        return float("nan")
    return float(roc_auc_score(patch_gt.astype(np.uint8), scores.astype(np.float32)))


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, num=scores.size, dtype=np.float32)
    return ranks


def modality_label(rgb_score: float, depth_score: float, threshold: float, margin: float) -> str:
    if max(rgb_score, depth_score) < threshold:
        return "uncertain"
    if rgb_score >= threshold and depth_score >= threshold and abs(rgb_score - depth_score) <= margin:
        return "both"
    if rgb_score >= depth_score + margin:
        return "rgb_dominant"
    if depth_score >= rgb_score + margin:
        return "depth_dominant"
    if rgb_score >= threshold and depth_score >= threshold:
        return "both"
    return "rgb_dominant" if rgb_score >= depth_score else "depth_dominant"


def map_defect_type(defect_label: str, label: str) -> str:
    defect = defect_label.lower()
    if any(word in defect for word in MIXED_WORDS):
        return "mixed"
    if any(word in defect for word in GEOMETRY_WORDS):
        return "geometry"
    if any(word in defect for word in APPEARANCE_WORDS):
        return "appearance"
    if label == "rgb_dominant":
        return "appearance"
    if label == "depth_dominant":
        return "geometry"
    if label == "both":
        return "mixed"
    return "unknown"


def contrast_caption(label: str, semantic_type: str) -> str:
    if label == "rgb_dominant":
        return "Compared with the normal reference, the query shows stronger appearance evidence in the masked region."
    if label == "depth_dominant":
        return "Compared with the normal reference, the query shows stronger geometric evidence in the masked region."
    if label == "both":
        return "Compared with the normal reference, the masked region differs in both appearance and geometry."
    if semantic_type == "geometry":
        return "The masked region is anomalous, but the current modality evidence is weak or ambiguous."
    return "The masked region is annotated as anomalous, but the modality evidence is uncertain."


def qa_pairs(label: str, semantic_type: str, caption: str, rgb_score: float, depth_score: float) -> list[dict[str, str]]:
    modality_answer = {
        "rgb_dominant": "RGB provides stronger evidence.",
        "depth_dominant": "Depth provides stronger evidence.",
        "both": "Both RGB and depth provide clear evidence.",
        "uncertain": "The modality evidence is uncertain.",
    }[label]
    type_answer = {
        "appearance": "It is mainly an appearance defect.",
        "geometry": "It is mainly a geometry defect.",
        "mixed": "It is a mixed appearance-and-geometry defect.",
        "unknown": "The defect type is uncertain.",
    }[semantic_type]
    rationale = (
        f"The RGB residual evidence score is {rgb_score:.3f}, "
        f"and the depth residual evidence score is {depth_score:.3f}."
    )
    return [
        {
            "question": "Which region is anomalous?",
            "answer": "The anomalous region corresponds to the provided mask and patch tokens.",
            "rationale": "The mask is provided by the RGB-D anomaly detection benchmark.",
        },
        {
            "question": "Compared with the normal reference, what changed in the query sample?",
            "answer": caption,
            "rationale": rationale,
        },
        {
            "question": "Which modality provides stronger evidence for the anomaly?",
            "answer": modality_answer,
            "rationale": rationale,
        },
        {
            "question": "Is the anomaly mainly appearance-based, geometry-based, or mixed?",
            "answer": type_answer,
            "rationale": "The semantic type is inferred from the defect label and residual-based modality evidence.",
        },
    ]


def load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    if path.exists():
        return np.array(Image.open(path).convert("L")) > 0
    return np.zeros(shape, dtype=bool)


def select_reference_samples(train_good: list, shot: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    if len(train_good) < shot:
        raise ValueError(f"Only {len(train_good)} normal samples are available for shot={shot}")
    return [train_good[i] for i in rng.choice(len(train_good), size=shot, replace=False)]


def nearest_reference(query_feat: np.ndarray, ref_payloads: list[dict[str, np.ndarray]], ref_samples: list) -> object:
    q = query_feat.mean(axis=0)
    best_idx = 0
    best_dist = float("inf")
    for idx, payload in enumerate(ref_payloads):
        r = payload["rgb_feat"].mean(axis=0)
        dist = float(np.linalg.norm(q - r))
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return ref_samples[best_idx]


def image_to_thumb(path: Path, size: tuple[int, int] = (256, 256)) -> Image.Image:
    return Image.open(path).convert("RGB").resize(size, Image.Resampling.BICUBIC)


def depth_to_thumb(path: Path, size: tuple[int, int] = (256, 256)) -> Image.Image:
    xyz = read_xyz_tiff(path)
    z = xyz[..., 2]
    valid = np.isfinite(z) & (z != 0)
    if valid.any():
        lo, hi = np.percentile(z[valid], [2, 98])
        z = np.clip((z - lo) / max(float(hi - lo), 1e-6), 0, 1)
    else:
        z = np.zeros_like(z)
    arr = (np.nan_to_num(z) * 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB").resize(size, Image.Resampling.BICUBIC)


def overlay_mask(rgb: Image.Image, mask_path: Path, color: tuple[int, int, int] = (255, 0, 0)) -> Image.Image:
    out = rgb.copy().convert("RGBA")
    mask = Image.open(mask_path).convert("L").resize(rgb.size, Image.Resampling.NEAREST) if mask_path.exists() else Image.new("L", rgb.size, 0)
    alpha = mask.point(lambda p: 90 if p > 0 else 0)
    overlay = Image.new("RGBA", rgb.size, color + (0,))
    overlay.putalpha(alpha)
    return Image.alpha_composite(out, overlay).convert("RGB")


def overlay_patch_grid(rgb: Image.Image, tokens: list[list[int]], grid: int) -> Image.Image:
    out = rgb.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for r in range(1, grid):
        y = round(r * h / grid)
        draw.line([(0, y), (w, y)], fill=(255, 255, 255), width=1)
    for c in range(1, grid):
        x = round(c * w / grid)
        draw.line([(x, 0), (x, h)], fill=(255, 255, 255), width=1)
    for r, c in tokens:
        x0 = round(c * w / grid)
        x1 = round((c + 1) * w / grid)
        y0 = round(r * h / grid)
        y1 = round((r + 1) * h / grid)
        draw.rectangle([x0, y0, x1, y1], outline=(255, 230, 0), width=3)
    return out


def visualize_pair(row: dict, out_path: Path, grid: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    query = image_to_thumb(Path(row["query_rgb"]))
    normal = image_to_thumb(Path(row["normal_rgb"]))
    q_depth = depth_to_thumb(Path(row["query_depth"]))
    n_depth = depth_to_thumb(Path(row["normal_depth"]))
    masked = overlay_mask(query, Path(row["mask"]))
    patch = overlay_patch_grid(query, row["patch_tokens"], grid)
    title = (
        f"{row['object_class']} / {row['defect_label']} / {row['modality_label']}\n"
        f"rgb={row['rgb_score']:.2f}, depth={row['depth_score']:.2f}, "
        f"RGB-AUC={row['rgb_patch_auroc']:.2f}, D-AUC={row['depth_patch_auroc']:.2f}"
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.5))
    panels = [
        ("query RGB", query),
        ("normal RGB", normal),
        ("query depth", q_depth),
        ("normal depth", n_depth),
        ("mask overlay", masked),
        ("patch tokens", patch),
    ]
    for ax, (name, image) in zip(axes.flat, panels):
        ax.imshow(image)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.92], h_pad=2.2, w_pad=1.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_category_pairs(args: argparse.Namespace, category: str, payload_cache: dict, extractor: object | None) -> list[dict]:
    train_good = [s for s in list_samples(args.data_root, category, "train") if s.defect_type == "good"]
    ref_samples = select_reference_samples(train_good, args.shot, args.seed)
    test_samples = [s for s in list_samples(args.data_root, category, "test") if s.defect_type != "good"]
    if args.max_anomalies_per_category:
        test_samples = test_samples[: args.max_anomalies_per_category]

    ref_payloads = [
        load_or_extract(
            sample,
            args.grid,
            args.cache_dir,
            "dinov2",
            extractor,
            args.dinov2_model,
            args.dinov2_image_size,
            payload_cache,
        )
        for sample in ref_samples
    ]
    ref_rgb = np.concatenate([p["rgb_feat"] for p in ref_payloads], axis=0)
    ref_geo = np.concatenate([p["geo_feat"] for p in ref_payloads], axis=0)
    pos = np.tile(patch_positions(args.grid), (len(ref_samples), 1))
    rgb_mean, rgb_std = standardize_fit(ref_rgb)
    geo_mean, geo_std = standardize_fit(ref_geo)
    ref_rgb_z = standardize(ref_rgb, rgb_mean, rgb_std)
    ref_geo_z = standardize(ref_geo, geo_mean, geo_std)

    global_rgb = NearestMemory(ref_rgb_z, args.distance_device, args.distance_batch_size)
    global_geo = NearestMemory(ref_geo_z, args.distance_device, args.distance_batch_size)
    n_regions = min(args.k_regions, max(2, ref_geo_z.shape[0] // 8))
    geo_source = np.concatenate([ref_geo_z, pos * 2.0], axis=1)
    geo_kmeans = KMeans(n_clusters=n_regions, random_state=args.seed, n_init=10)
    ref_geo_assign = geo_kmeans.fit_predict(geo_source)
    geo_memory = fit_region_memory(
        ref_rgb_z,
        ref_geo_z,
        ref_geo_assign,
        n_regions,
        False,
        1.0,
        1.0,
        args.distance_device,
        args.distance_batch_size,
    )

    rows = []
    patch_pos = patch_positions(args.grid)
    for sample in test_samples:
        payload = load_or_extract(
            sample,
            args.grid,
            args.cache_dir,
            "dinov2",
            extractor,
            args.dinov2_model,
            args.dinov2_image_size,
            payload_cache,
        )
        rgb_z = standardize(payload["rgb_feat"], rgb_mean, rgb_std)
        geo_z = standardize(payload["geo_feat"], geo_mean, geo_std)
        rgb_scores = query_global(global_rgb, rgb_z)
        geo_dist = geo_kmeans.transform(np.concatenate([geo_z, patch_pos * 2.0], axis=1))
        geo_assign = np.argsort(geo_dist, axis=1)[:, : max(1, min(args.top_regions, n_regions))]
        depth_scores = query_region(geo_memory["geo_nns"], geo_assign, geo_z, global_geo)
        fusion_scores = 0.5 * (rank_normalize(rgb_scores) + rank_normalize(depth_scores))

        patch_gt = payload["patch_gt"].astype(np.uint8)
        if patch_gt.max() == 0:
            continue
        mask = load_mask(sample.gt_path, np.array(Image.open(sample.rgb_path).convert("RGB")).shape[:2])
        tokens = mask_to_patch_tokens(mask, args.grid, args.min_mask_ratio_per_patch)
        bbox = mask_to_bbox(mask)
        rgb_score = robust_effect_score(rgb_scores, patch_gt)
        depth_score = robust_effect_score(depth_scores, patch_gt)
        label = modality_label(rgb_score, depth_score, args.score_threshold, args.dominance_margin)
        semantic_type = map_defect_type(sample.defect_type, label)
        caption = contrast_caption(label, semantic_type)
        normal = nearest_reference(payload["rgb_feat"], ref_payloads, ref_samples)
        row = {
            "sample_id": f"mvtec3d_{category}_{sample.defect_type}_{sample.sample_id}_seed{args.seed}_shot{args.shot}",
            "dataset": "mvtec_3d",
            "object_class": category,
            "defect_label": sample.defect_type,
            "query_rgb": str(sample.rgb_path),
            "query_depth": str(sample.xyz_path),
            "normal_rgb": str(normal.rgb_path),
            "normal_depth": str(normal.xyz_path),
            "mask": str(sample.gt_path),
            "bbox": bbox,
            "patch_tokens": tokens,
            "rgb_score": rgb_score,
            "depth_score": depth_score,
            "modality_label": label,
            "defect_semantic_type": semantic_type,
            "contrast_caption": caption,
            "qa_pairs": qa_pairs(label, semantic_type, caption, rgb_score, depth_score),
            "rgb_patch_auroc": safe_patch_auroc(patch_gt, rgb_scores),
            "depth_patch_auroc": safe_patch_auroc(patch_gt, depth_scores),
            "fusion_patch_auroc": safe_patch_auroc(patch_gt, fusion_scores),
            "patch_token_count": len(tokens),
            "bbox_area": int(max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])),
        }
        rows.append(row)
    return rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_stats(rows: list[dict], path: Path, args: argparse.Namespace) -> None:
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["modality_label"]].append(row)

    lines = [
        "# Semantic Pair Minimal Validation",
        "",
        f"Rows: {len(rows)}",
        f"Categories: {', '.join(args.categories)}",
        f"Shot/seed: {args.shot}-shot, seed={args.seed}",
        f"Label rule: threshold={args.score_threshold}, dominance_margin={args.dominance_margin}",
        "",
        "## Distributions",
        "",
    ]
    for name, counter in [
        ("object_class", Counter(r["object_class"] for r in rows)),
        ("defect_label", Counter(r["defect_label"] for r in rows)),
        ("modality_label", Counter(r["modality_label"] for r in rows)),
        ("defect_semantic_type", Counter(r["defect_semantic_type"] for r in rows)),
    ]:
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| Value | Count |")
        lines.append("|---|---:|")
        for key, val in sorted(counter.items()):
            lines.append(f"| {key} | {val} |")
        lines.append("")

    avg_tokens = sum(r["patch_token_count"] for r in rows) / max(len(rows), 1)
    avg_bbox = sum(r["bbox_area"] for r in rows) / max(len(rows), 1)
    lines += [
        "## Mask Statistics",
        "",
        f"- Average patch token count: {avg_tokens:.2f}",
        f"- Average bbox area: {avg_bbox:.1f}",
        "",
        "## Label-Guided Selection Check",
        "",
    ]
    guided = []
    for row in rows:
        if row["modality_label"] == "rgb_dominant":
            guided.append(row["rgb_patch_auroc"])
        elif row["modality_label"] == "depth_dominant":
            guided.append(row["depth_patch_auroc"])
        else:
            guided.append(row["fusion_patch_auroc"])
    lines += [
        "| Strategy | Mean per-image P-AUROC |",
        "|---|---:|",
        f"| RGB only | {np.nanmean([r['rgb_patch_auroc'] for r in rows]):.4f} |",
        f"| Depth only | {np.nanmean([r['depth_patch_auroc'] for r in rows]):.4f} |",
        f"| Rank fusion | {np.nanmean([r['fusion_patch_auroc'] for r in rows]):.4f} |",
        f"| Label-guided selection | {np.nanmean(guided):.4f} |",
        "",
        "## Grouped Patch Localization",
        "",
        "| Label | N | RGB P-AUROC | Depth P-AUROC | Fusion P-AUROC | RGB>Depth | Depth>RGB | Fusion Best |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ["rgb_dominant", "depth_dominant", "both", "uncertain"]:
        group = by_label.get(label, [])
        if not group:
            lines.append(f"| {label} | 0 | nan | nan | nan | 0/0 | 0/0 | 0/0 |")
            continue
        rgb = np.array([r["rgb_patch_auroc"] for r in group], dtype=np.float32)
        depth = np.array([r["depth_patch_auroc"] for r in group], dtype=np.float32)
        fusion = np.array([r["fusion_patch_auroc"] for r in group], dtype=np.float32)
        n = len(group)
        fusion_best = int(np.sum((fusion >= rgb) & (fusion >= depth)))
        lines.append(
            f"| {label} | {n} | {np.nanmean(rgb):.4f} | {np.nanmean(depth):.4f} | "
            f"{np.nanmean(fusion):.4f} | {int(np.sum(rgb > depth))}/{n} | "
            f"{int(np.sum(depth > rgb))}/{n} | {fusion_best}/{n} |"
        )

    lines += [
        "",
        "## Minimal Pass Criteria",
        "",
        "- JSONL generation succeeds with complete fields.",
        "- Visualization samples can be opened for manual inspection.",
        "- Grouped statistics show whether residual-derived modality labels align with RGB/depth localization quality.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\LAAAAAB\LAB-Paper\Paper-2\data\mvtec_3d\mvtec_3d_anomaly_detection"))
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    parser.add_argument("--shot", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--k-regions", type=int, default=16)
    parser.add_argument("--top-regions", type=int, default=2)
    parser.add_argument("--min-mask-ratio-per-patch", type=float, default=0.05)
    parser.add_argument("--score-threshold", type=float, default=1.0)
    parser.add_argument("--dominance-margin", type=float, default=0.75)
    parser.add_argument("--dinov2-model", default="facebook/dinov2-small")
    parser.add_argument("--dinov2-image-size", type=int, default=224)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--distance-device", default="auto", choices=["auto", "cuda", "cpu", "numpy"])
    parser.add_argument("--distance-batch-size", type=int, default=4096)
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/dinov2_region_controls_10cat_1_2_4_8shot_5seed_raw/feature_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/semantic_pair_minival"))
    parser.add_argument("--num-vis", type=int, default=50)
    parser.add_argument("--max-anomalies-per-category", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload_cache: dict[str, dict[str, np.ndarray]] = {}
    required = []
    for category in args.categories:
        train_good = [s for s in list_samples(args.data_root, category, "train") if s.defect_type == "good"]
        required.extend(select_reference_samples(train_good, args.shot, args.seed))
        anomaly = [s for s in list_samples(args.data_root, category, "test") if s.defect_type != "good"]
        if args.max_anomalies_per_category:
            anomaly = anomaly[: args.max_anomalies_per_category]
        required.extend(anomaly)

    missing = [
        s
        for s in required
        if not cache_path(args.cache_dir, s, args.grid, "dinov2", args.dinov2_model, args.dinov2_image_size).exists()
    ]
    extractor = None
    print(f"[setup] required={len(required)} missing_cache={len(missing)}")
    if missing:
        print(f"[setup] loading {args.dinov2_model} on device={args.device}")
        extractor = DINOv2RGBExtractor(args.dinov2_model, args.dinov2_image_size, args.device)
    else:
        print(f"[setup] using cached DINOv2 features from {args.cache_dir}")

    rows: list[dict] = []
    for category in args.categories:
        print(f"[build] {category}")
        rows.extend(build_category_pairs(args, category, payload_cache, extractor))

    jsonl_path = args.out_dir / "semantic_pairs.jsonl"
    stats_path = args.out_dir / "semantic_pair_minival_report.md"
    write_jsonl(rows, jsonl_path)
    write_stats(rows, stats_path, args)

    vis_dir = args.out_dir / "vis"
    for row in rows[: args.num_vis]:
        visualize_pair(row, vis_dir / f"{row['sample_id']}.png", args.grid)

    with (args.out_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args) | {"rows": len(rows)}, f, ensure_ascii=False, indent=2, default=str)

    print(f"[done] wrote {jsonl_path}")
    print(f"[done] wrote {stats_path}")
    print(f"[done] wrote {min(args.num_vis, len(rows))} visualizations to {vis_dir}")


if __name__ == "__main__":
    main()
