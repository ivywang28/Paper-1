from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from self_built_dataset_schema import (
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
    normalize_bool,
    parse_bbox,
)


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rows: list[dict[str, str]] = field(default_factory=list)
    counters: dict[str, Counter] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def read_rows(metadata_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or [], list(reader)


def rel(root: Path, value: str) -> Path | None:
    text = str(value).strip()
    if not text:
        return None
    path = Path(text)
    return path if path.is_absolute() else root / path


def image_size(path: Path) -> tuple[int, int] | None:
    with Image.open(path) as img:
        return img.size


def validate_row_values(row: dict[str, str], idx: int, errors: list[str], warnings: list[str]) -> None:
    prefix = f"row {idx} ({row.get('sample_id', '<missing>')})"
    checks = [
        ("split", SPLITS),
        ("feature_type", FEATURE_TYPES),
        ("process_prior", PROCESS_PRIORS),
        ("defect_type", DEFECT_TYPES),
        ("defect_semantic", DEFECT_SEMANTICS),
        ("main_modality", MAIN_MODALITIES),
        ("view_id", VIEW_IDS),
        ("lighting", LIGHTING),
        ("severity", SEVERITY),
    ]
    for column, allowed in checks:
        value = row.get(column, "").strip()
        if value not in allowed:
            errors.append(f"{prefix}: invalid {column}='{value}'. Allowed: {sorted(allowed)}")

    is_anomaly = normalize_bool(row.get("is_anomaly", ""))
    if is_anomaly is None:
        errors.append(f"{prefix}: is_anomaly must be 0/1, true/false, yes/no, normal/anomaly")
        return

    defect_type = row.get("defect_type", "").strip()
    defect_semantic = row.get("defect_semantic", "").strip()
    main_modality = row.get("main_modality", "").strip()
    feature_type = row.get("feature_type", "").strip()
    process_prior = row.get("process_prior", "").strip()

    if is_anomaly:
        if defect_type == "good":
            errors.append(f"{prefix}: anomaly rows cannot use defect_type='good'")
        if defect_semantic == "normal":
            errors.append(f"{prefix}: anomaly rows cannot use defect_semantic='normal'")
        if main_modality == "none":
            errors.append(f"{prefix}: anomaly rows cannot use main_modality='none'")
        if not row.get("normal_reference_id", "").strip():
            errors.append(f"{prefix}: anomaly rows require normal_reference_id")
        if not row.get("mask_path", "").strip() and not row.get("bbox_xyxy", "").strip():
            errors.append(f"{prefix}: anomaly rows require mask_path or bbox_xyxy")
    else:
        if defect_type != "good":
            warnings.append(f"{prefix}: normal rows usually use defect_type='good'")
        if defect_semantic != "normal":
            warnings.append(f"{prefix}: normal rows usually use defect_semantic='normal'")
        if main_modality != "none":
            warnings.append(f"{prefix}: normal rows usually use main_modality='none'")

    expected_semantic = DEFECT_TO_SEMANTIC.get(defect_type)
    if expected_semantic and expected_semantic != "unknown" and defect_semantic != expected_semantic:
        warnings.append(
            f"{prefix}: defect_type='{defect_type}' usually maps to defect_semantic='{expected_semantic}'"
        )

    expected_modality = SEMANTIC_TO_MAIN_MODALITY.get(defect_semantic)
    if expected_modality and expected_modality != "uncertain" and main_modality != expected_modality:
        warnings.append(
            f"{prefix}: defect_semantic='{defect_semantic}' usually maps to main_modality='{expected_modality}'"
        )

    expected_process = FEATURE_TO_PROCESS_PRIOR.get(feature_type)
    if expected_process and process_prior not in {expected_process, "printing_like", "inspection_only", "other"}:
        warnings.append(
            f"{prefix}: feature_type='{feature_type}' usually maps to process_prior='{expected_process}'"
        )

    if row.get("bbox_xyxy", "").strip():
        try:
            parse_bbox(row["bbox_xyxy"])
        except ValueError as exc:
            errors.append(f"{prefix}: {exc}")


def validate_paths(root: Path, row: dict[str, str], idx: int, errors: list[str], warnings: list[str]) -> None:
    prefix = f"row {idx} ({row.get('sample_id', '<missing>')})"
    rgb_path = rel(root, row.get("rgb_path", ""))
    structure_path = rel(root, row.get("structure_path", ""))
    mask_path = rel(root, row.get("mask_path", ""))

    sizes: dict[str, tuple[int, int]] = {}
    for label, path, required in [
        ("rgb_path", rgb_path, True),
        ("structure_path", structure_path, False),
        ("mask_path", mask_path, False),
    ]:
        if path is None:
            if required:
                errors.append(f"{prefix}: missing required {label}")
            continue
        if not path.exists():
            errors.append(f"{prefix}: {label} does not exist: {path}")
            continue
        try:
            sizes[label] = image_size(path)
        except Exception as exc:
            errors.append(f"{prefix}: failed to read {label}: {path} ({exc})")

    if "rgb_path" in sizes and "mask_path" in sizes and sizes["rgb_path"] != sizes["mask_path"]:
        warnings.append(f"{prefix}: mask size {sizes['mask_path']} differs from RGB size {sizes['rgb_path']}")
    if "rgb_path" in sizes and "structure_path" in sizes and sizes["rgb_path"] != sizes["structure_path"]:
        warnings.append(
            f"{prefix}: structure size {sizes['structure_path']} differs from RGB size {sizes['rgb_path']}"
        )


def validate_dataset(root: Path, metadata_path: Path) -> ValidationResult:
    result = ValidationResult()
    if not metadata_path.exists():
        result.errors.append(f"Metadata file not found: {metadata_path}")
        return result

    fieldnames, rows = read_rows(metadata_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
    extra = [column for column in fieldnames if column not in REQUIRED_COLUMNS]
    if missing:
        result.errors.append(f"Missing required columns: {missing}")
    if extra:
        result.warnings.append(f"Extra columns will be ignored by current scripts: {extra}")
    if not rows:
        result.warnings.append("Metadata has no rows yet.")

    ids: dict[str, int] = {}
    normal_ids: set[str] = set()
    refs_by_row: list[tuple[int, str, str]] = []
    for idx, row in enumerate(rows, start=2):
        sample_id = row.get("sample_id", "").strip()
        if not sample_id:
            result.errors.append(f"row {idx}: sample_id is required")
        elif sample_id in ids:
            result.errors.append(f"row {idx}: duplicate sample_id='{sample_id}', first seen at row {ids[sample_id]}")
        else:
            ids[sample_id] = idx

        is_anomaly = normalize_bool(row.get("is_anomaly", ""))
        if is_anomaly is False and sample_id:
            normal_ids.add(sample_id)
        if is_anomaly is True:
            refs_by_row.append((idx, sample_id, row.get("normal_reference_id", "").strip()))

        validate_row_values(row, idx, result.errors, result.warnings)
        validate_paths(root, row, idx, result.errors, result.warnings)

    for idx, sample_id, ref_id in refs_by_row:
        if ref_id and ref_id not in ids:
            result.errors.append(f"row {idx} ({sample_id}): normal_reference_id not found: {ref_id}")
        elif ref_id and ref_id not in normal_ids:
            result.errors.append(f"row {idx} ({sample_id}): normal_reference_id does not point to a normal sample")

    result.rows = rows
    for column in [
        "split",
        "part_id",
        "part_type",
        "feature_type",
        "defect_type",
        "defect_semantic",
        "main_modality",
        "view_id",
        "lighting",
    ]:
        result.counters[column] = Counter(row.get(column, "").strip() for row in rows)
    result.counters["is_anomaly"] = Counter(str(normalize_bool(row.get("is_anomaly", ""))) for row in rows)
    return result


def write_report(result: ValidationResult, report_path: Path) -> None:
    lines = [
        "# Self-built Dataset Validation Report",
        "",
        f"Rows: {len(result.rows)}",
        f"Errors: {len(result.errors)}",
        f"Warnings: {len(result.warnings)}",
        "",
        "## Errors",
        "",
    ]
    lines.extend([f"- {err}" for err in result.errors] or ["- None"])
    lines.extend(["", "## Warnings", ""])
    lines.extend([f"- {warn}" for warn in result.warnings] or ["- None"])
    lines.extend(["", "## Distributions", ""])
    for column, counter in result.counters.items():
        lines.extend([f"### {column}", "", "| Value | Count |", "|---|---:|"])
        for key, count in sorted(counter.items()):
            lines.append(f"| {key or '<blank>'} | {count} |")
        lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the self-built phone part anomaly dataset.")
    parser.add_argument("--root", type=Path, default=Path("data/self_built_phone_dataset"))
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    metadata_path = args.metadata or args.root / "metadata" / "samples.csv"
    result = validate_dataset(args.root, metadata_path)

    print(f"Rows: {len(result.rows)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Warnings: {len(result.warnings)}")
    if result.errors:
        print("First errors:")
        for err in result.errors[:10]:
            print(f"  - {err}")
    if result.warnings:
        print("First warnings:")
        for warn in result.warnings[:10]:
            print(f"  - {warn}")

    if args.report:
        write_report(result, args.report)
        print(f"Report: {args.report.resolve()}")

    raise SystemExit(0 if result.ok else 1)


if __name__ == "__main__":
    main()
