from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

from self_built_dataset_schema import (
    DATASET_NAME,
    DEFECT_SEMANTICS,
    DEFECT_TO_SEMANTIC,
    DEFECT_TYPES,
    FEATURE_TO_PROCESS_PRIOR,
    FEATURE_TYPES,
    LIGHTING,
    MAIN_MODALITIES,
    PROCESS_PRIORS,
    REQUIRED_COLUMNS,
    SEMANTIC_TO_MAIN_MODALITY,
    SEVERITY,
    SPLITS,
    VIEW_IDS,
    dataset_dirs,
    relpath,
)


def write_text_if_needed(path: Path, text: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json_if_needed(path: Path, payload: object, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def demo_rgb(path: Path, anomaly: bool = False) -> None:
    img = Image.new("RGB", (256, 256), (235, 238, 240))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((50, 56, 206, 200), radius=24, fill=(120, 160, 210), outline=(40, 70, 120), width=4)
    draw.ellipse((94, 88, 162, 156), fill=(225, 230, 235), outline=(40, 70, 120), width=4)
    if anomaly:
        draw.rectangle((116, 108, 146, 138), fill=(35, 35, 35))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def demo_structure(path: Path, anomaly: bool = False) -> None:
    img = Image.new("L", (256, 256), 32)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((50, 56, 206, 200), radius=24, fill=145, outline=180, width=4)
    draw.ellipse((94, 88, 162, 156), fill=55, outline=190, width=4)
    if anomaly:
        draw.rectangle((116, 108, 146, 138), fill=205)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def demo_mask(path: Path) -> None:
    img = Image.new("L", (256, 256), 0)
    draw = ImageDraw.Draw(img)
    draw.rectangle((116, 108, 146, 138), fill=255)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def template_rows(root: Path, with_demo: bool) -> list[dict[str, str]]:
    if not with_demo:
        return []

    normal_rgb = root / "images" / "rgb" / "part_flange_01__normal__view_top__light_uniform__rep01.jpg"
    normal_structure = root / "images" / "structure" / "part_flange_01__normal__view_top__light_uniform__rep01.png"
    anomaly_rgb = root / "images" / "rgb" / "part_flange_01__abn_centerhole_blocked__view_top__light_uniform__rep01.jpg"
    anomaly_structure = root / "images" / "structure" / "part_flange_01__abn_centerhole_blocked__view_top__light_uniform__rep01.png"
    anomaly_mask = root / "masks" / "part_flange_01__abn_centerhole_blocked__view_top__light_uniform__rep01.png"

    demo_rgb(normal_rgb, anomaly=False)
    demo_structure(normal_structure, anomaly=False)
    demo_rgb(anomaly_rgb, anomaly=True)
    demo_structure(anomaly_structure, anomaly=True)
    demo_mask(anomaly_mask)

    return [
        {
            "sample_id": "flange01_normal_top_uniform_001",
            "split": "train",
            "is_anomaly": "0",
            "part_id": "flange_01",
            "part_type": "flange",
            "feature_id": "center_hole",
            "feature_type": "hole",
            "process_prior": "drilling_like",
            "defect_type": "good",
            "defect_semantic": "normal",
            "main_modality": "none",
            "view_id": "top",
            "lighting": "uniform",
            "severity": "none",
            "normal_reference_id": "",
            "rgb_path": relpath(normal_rgb, root),
            "structure_path": relpath(normal_structure, root),
            "mask_path": "",
            "bbox_xyxy": "",
            "capture_date": "2026-05-29",
            "notes": "Demo normal reference.",
        },
        {
            "sample_id": "flange01_centerhole_blocked_top_uniform_001",
            "split": "test",
            "is_anomaly": "1",
            "part_id": "flange_01",
            "part_type": "flange",
            "feature_id": "center_hole",
            "feature_type": "hole",
            "process_prior": "drilling_like",
            "defect_type": "blocked_hole",
            "defect_semantic": "geometry",
            "main_modality": "structure",
            "view_id": "top",
            "lighting": "uniform",
            "severity": "mild",
            "normal_reference_id": "flange01_normal_top_uniform_001",
            "rgb_path": relpath(anomaly_rgb, root),
            "structure_path": relpath(anomaly_structure, root),
            "mask_path": relpath(anomaly_mask, root),
            "bbox_xyxy": "116,108,147,139",
            "capture_date": "2026-05-29",
            "notes": "Demo blocked center hole.",
        },
    ]


def write_metadata(root: Path, rows: list[dict[str, str]], overwrite: bool) -> None:
    path = root / "metadata" / "samples.csv"
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def build_template(root: Path, overwrite: bool, with_demo: bool) -> None:
    for directory in dataset_dirs(root):
        directory.mkdir(parents=True, exist_ok=True)
        keep = directory / ".gitkeep"
        if not keep.exists():
            keep.write_text("", encoding="utf-8")

    write_json_if_needed(
        root / "schema" / "capture_schema.json",
        {
            "dataset_name": DATASET_NAME,
            "required_columns": REQUIRED_COLUMNS,
            "allowed_values": {
                "split": sorted(SPLITS),
                "feature_type": sorted(FEATURE_TYPES),
                "process_prior": sorted(PROCESS_PRIORS),
                "defect_type": sorted(DEFECT_TYPES),
                "defect_semantic": sorted(DEFECT_SEMANTICS),
                "main_modality": sorted(MAIN_MODALITIES),
                "view_id": sorted(VIEW_IDS),
                "lighting": sorted(LIGHTING),
                "severity": sorted(SEVERITY),
            },
        },
        overwrite,
    )
    write_json_if_needed(root / "schema" / "feature_schema.json", FEATURE_TO_PROCESS_PRIOR, overwrite)
    write_json_if_needed(
        root / "schema" / "defect_schema.json",
        {
            "defect_to_semantic": DEFECT_TO_SEMANTIC,
            "semantic_to_main_modality": SEMANTIC_TO_MAIN_MODALITY,
        },
        overwrite,
    )
    write_text_if_needed(
        root / "README.md",
        """# Self-built phone part anomaly dataset

This folder stores the small closed-loop dataset for part-feature-aware
multimodal industrial anomaly detection.

Minimum capture rule:

1. Keep phone, lights, background, and part pose fixed.
2. Capture the normal reference before each controlled anomaly.
3. Change one defect factor at a time.
4. Fill `metadata/samples.csv` on the same day.
5. Run `validate_self_built_dataset.py` before using the data.

Recommended modalities:

- `images/rgb`: original phone RGB images.
- `images/structure`: depth, point cloud projection, CAD-rendered depth, or CAD-rendered normal map.
- `masks`: binary anomaly masks. If a mask is not ready, fill `bbox_xyxy`.
""",
        overwrite,
    )
    write_text_if_needed(
        root / "docs" / "annotation_guide.md",
        """# Annotation guide

- `feature_type`: hole, slot, step, plane, cylinder, edge, thread, boss, chamfer, or other.
- `defect_semantic`: normal, appearance, geometry, mixed, or unknown.
- `main_modality`: none, rgb, structure, rgb_structure, or uncertain.
- For anomaly rows, `normal_reference_id` should point to a normal row with the same part, view, and lighting when possible.
- Use `process_prior` as a machining-like structural prior, not as a claim that the 3D printed part was actually machined.
""",
        overwrite,
    )
    write_metadata(root, template_rows(root, with_demo), overwrite)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the self-built phone part dataset template.")
    parser.add_argument("--root", type=Path, default=Path("data/self_built_phone_dataset"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--with-demo", action="store_true", help="Create two tiny demo samples and masks.")
    args = parser.parse_args()

    build_template(args.root, overwrite=args.overwrite, with_demo=args.with_demo)
    print(f"Created template at {args.root.resolve()}")
    print(f"Metadata: {(args.root / 'metadata' / 'samples.csv').resolve()}")


if __name__ == "__main__":
    main()
