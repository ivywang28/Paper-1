from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from self_built_dataset_schema import (
    DATASET_NAME,
    contrast_caption,
    modality_answer,
    normalize_bool,
    parse_bbox,
    semantic_answer,
)
from validate_self_built_dataset import validate_dataset


def rel(root: Path, value: str) -> Path | None:
    text = str(value).strip()
    if not text:
        return None
    path = Path(text)
    return path if path.is_absolute() else root / path


def read_rows(metadata_path: Path) -> list[dict[str, str]]:
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mask_to_bbox(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def bbox_to_mask(shape: tuple[int, int], bbox: list[int]) -> np.ndarray:
    h, w = shape
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(w, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h, y1))
    y2 = max(0, min(h, y2))
    mask = np.zeros((h, w), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 255
    return mask


def load_or_build_mask(row: dict[str, str], root: Path) -> tuple[np.ndarray, list[int], str]:
    rgb_path = rel(root, row["rgb_path"])
    if rgb_path is None:
        raise ValueError(f"{row['sample_id']}: rgb_path is required")
    with Image.open(rgb_path) as img:
        w, h = img.size

    mask_path = rel(root, row.get("mask_path", ""))
    if mask_path is not None and mask_path.exists():
        mask = np.array(Image.open(mask_path).convert("L")) > 0
        bbox = mask_to_bbox(mask)
        return mask.astype(np.uint8), bbox, mask_path.as_posix()

    bbox = parse_bbox(row.get("bbox_xyxy", "")) if row.get("bbox_xyxy", "").strip() else [0, 0, 0, 0]
    mask = bbox_to_mask((h, w), bbox)
    return mask, bbox, ""


def mask_to_patch_tokens(mask: np.ndarray, grid: int, min_ratio: float) -> list[list[int]]:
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


def qa_pairs(row: dict[str, str], caption: str) -> list[dict[str, str]]:
    feature_type = row["feature_type"].replace("_", " ")
    defect_type = row["defect_type"].replace("_", " ")
    return [
        {
            "question": "Which part feature is being inspected?",
            "answer": f"The inspected region is a {feature_type} feature.",
            "rationale": "The feature type is provided by the self-built manufacturing feature metadata.",
        },
        {
            "question": "Compared with the normal reference, what changed in the query sample?",
            "answer": caption,
            "rationale": f"The anomaly is annotated as {defect_type} on feature_id={row['feature_id']}.",
        },
        {
            "question": "Which modality provides the primary anomaly evidence?",
            "answer": modality_answer(row["main_modality"]),
            "rationale": "The main evidence modality is assigned from the defect semantic label and capture metadata.",
        },
        {
            "question": "Is the anomaly mainly appearance-based, geometry-based, or mixed?",
            "answer": semantic_answer(row["defect_semantic"]),
            "rationale": "The semantic type is assigned by the controlled defect design and feature annotation.",
        },
    ]


def build_pair(row: dict[str, str], normal: dict[str, str], root: Path, grid: int, min_ratio: float) -> dict:
    mask, bbox, resolved_mask_path = load_or_build_mask(row, root)
    tokens = mask_to_patch_tokens(mask, grid=grid, min_ratio=min_ratio)
    caption = contrast_caption(
        row["defect_semantic"],
        row["main_modality"],
        row["feature_type"],
        row["defect_type"],
    )
    query_rgb = rel(root, row["rgb_path"])
    query_structure = rel(root, row.get("structure_path", ""))
    normal_rgb = rel(root, normal["rgb_path"])
    normal_structure = rel(root, normal.get("structure_path", ""))
    return {
        "pair_id": f"{normal['sample_id']}__to__{row['sample_id']}",
        "sample_id": row["sample_id"],
        "normal_reference_id": normal["sample_id"],
        "dataset": DATASET_NAME,
        "split": row["split"],
        "part_id": row["part_id"],
        "part_type": row["part_type"],
        "feature_id": row["feature_id"],
        "feature_type": row["feature_type"],
        "process_prior": row["process_prior"],
        "defect_type": row["defect_type"],
        "defect_semantic_type": row["defect_semantic"],
        "modality_label": row["main_modality"],
        "view_id": row["view_id"],
        "lighting": row["lighting"],
        "severity": row["severity"],
        "query_rgb": query_rgb.as_posix() if query_rgb else "",
        "query_structure": query_structure.as_posix() if query_structure else "",
        "normal_rgb": normal_rgb.as_posix() if normal_rgb else "",
        "normal_structure": normal_structure.as_posix() if normal_structure else "",
        "mask": resolved_mask_path,
        "bbox": bbox,
        "patch_grid": grid,
        "patch_tokens": tokens,
        "contrast_caption": caption,
        "qa_pairs": qa_pairs(row, caption),
        "notes": row.get("notes", ""),
    }


def write_report(pairs: list[dict], path: Path) -> None:
    lines = [
        "# Self-built Semantic Pair Report",
        "",
        f"Pairs: {len(pairs)}",
        "",
        "## Distributions",
        "",
    ]
    for key in ["part_id", "feature_type", "defect_type", "defect_semantic_type", "modality_label", "view_id"]:
        counter = Counter(pair[key] for pair in pairs)
        lines.extend([f"### {key}", "", "| Value | Count |", "|---|---:|"])
        for value, count in sorted(counter.items()):
            lines.append(f"| {value} | {count} |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build semantic pairs from the self-built phone part dataset.")
    parser.add_argument("--root", type=Path, default=Path("data/self_built_phone_dataset"))
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/self_built_semantic_pairs/semantic_pairs.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("outputs/self_built_semantic_pairs/report.md"))
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--min-ratio", type=float, default=0.05)
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    metadata_path = args.metadata or args.root / "metadata" / "samples.csv"
    if not args.skip_validation:
        result = validate_dataset(args.root, metadata_path)
        if not result.ok:
            for err in result.errors[:20]:
                print(f"ERROR: {err}")
            raise SystemExit(1)

    rows = read_rows(metadata_path)
    by_id = {row["sample_id"]: row for row in rows}
    pairs: list[dict] = []
    for row in rows:
        if normalize_bool(row.get("is_anomaly", "")) is not True:
            continue
        ref_id = row["normal_reference_id"].strip()
        if ref_id not in by_id:
            raise ValueError(f"{row['sample_id']}: normal_reference_id not found: {ref_id}")
        pairs.append(build_pair(row, by_id[ref_id], args.root, args.grid, args.min_ratio))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    write_report(pairs, args.report)

    print(f"Pairs: {len(pairs)}")
    print(f"JSONL: {args.out.resolve()}")
    print(f"Report: {args.report.resolve()}")


if __name__ == "__main__":
    main()
