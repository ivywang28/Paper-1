from __future__ import annotations

from pathlib import Path


DATASET_NAME = "self_built_phone_part_ad"

REQUIRED_COLUMNS = [
    "sample_id",
    "split",
    "is_anomaly",
    "part_id",
    "part_type",
    "feature_id",
    "feature_type",
    "process_prior",
    "defect_type",
    "defect_semantic",
    "main_modality",
    "view_id",
    "lighting",
    "severity",
    "normal_reference_id",
    "rgb_path",
    "structure_path",
    "mask_path",
    "bbox_xyxy",
    "capture_date",
    "notes",
]

FEATURE_TYPES = {
    "hole",
    "slot",
    "step",
    "plane",
    "cylinder",
    "edge",
    "thread",
    "boss",
    "chamfer",
    "other",
}

PROCESS_PRIORS = {
    "none",
    "drilling_like",
    "milling_like",
    "turning_like",
    "grinding_like",
    "printing_like",
    "inspection_only",
    "other",
}

DEFECT_TYPES = {
    "good",
    "scratch",
    "contamination",
    "color_shift",
    "blocked_hole",
    "burr",
    "bump",
    "dent",
    "missing_material",
    "edge_damage",
    "slot_foreign_body",
    "overcut",
    "undercut",
    "deformation",
    "mixed_defect",
    "other",
}

DEFECT_SEMANTICS = {"normal", "appearance", "geometry", "mixed", "unknown"}
MAIN_MODALITIES = {"none", "rgb", "structure", "rgb_structure", "uncertain"}
SPLITS = {"train", "val", "test"}

VIEW_IDS = {
    "front",
    "top",
    "left45",
    "right45",
    "side",
    "end",
    "local_hole",
    "local_slot",
    "local_step",
    "other",
}

LIGHTING = {"uniform", "oblique_left", "oblique_right", "ambient", "other"}
SEVERITY = {"none", "mild", "medium", "severe", "unknown"}

FEATURE_TO_PROCESS_PRIOR = {
    "hole": "drilling_like",
    "slot": "milling_like",
    "step": "milling_like",
    "plane": "milling_like",
    "cylinder": "turning_like",
    "edge": "milling_like",
    "thread": "turning_like",
    "boss": "milling_like",
    "chamfer": "milling_like",
    "other": "other",
}

DEFECT_TO_SEMANTIC = {
    "good": "normal",
    "scratch": "appearance",
    "contamination": "appearance",
    "color_shift": "appearance",
    "blocked_hole": "geometry",
    "burr": "mixed",
    "bump": "geometry",
    "dent": "geometry",
    "missing_material": "geometry",
    "edge_damage": "mixed",
    "slot_foreign_body": "mixed",
    "overcut": "geometry",
    "undercut": "geometry",
    "deformation": "geometry",
    "mixed_defect": "mixed",
    "other": "unknown",
}

SEMANTIC_TO_MAIN_MODALITY = {
    "normal": "none",
    "appearance": "rgb",
    "geometry": "structure",
    "mixed": "rgb_structure",
    "unknown": "uncertain",
}


def normalize_bool(value: str) -> bool | None:
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "anomaly", "abnormal"}:
        return True
    if text in {"0", "false", "no", "n", "normal", "good"}:
        return False
    return None


def parse_bbox(value: str) -> list[int] | None:
    text = str(value).strip()
    if not text:
        return None
    parts = [part.strip() for part in text.replace(";", ",").split(",")]
    if len(parts) != 4:
        raise ValueError("bbox_xyxy must have four comma-separated integers")
    bbox = [int(float(part)) for part in parts]
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_xyxy must satisfy x2>x1 and y2>y1")
    return bbox


def dataset_dirs(root: Path) -> list[Path]:
    return [
        root / "images" / "rgb",
        root / "images" / "structure",
        root / "masks",
        root / "metadata",
        root / "schema",
        root / "calibration",
        root / "docs",
    ]


def relpath(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def contrast_caption(defect_semantic: str, main_modality: str, feature_type: str, defect_type: str) -> str:
    feature = feature_type.replace("_", " ")
    defect = defect_type.replace("_", " ")
    if defect_semantic == "appearance" or main_modality == "rgb":
        return f"Compared with the normal reference, the {feature} region shows appearance evidence of {defect}."
    if defect_semantic == "geometry" or main_modality == "structure":
        return f"Compared with the normal reference, the {feature} region shows structural evidence of {defect}."
    if defect_semantic == "mixed" or main_modality == "rgb_structure":
        return f"Compared with the normal reference, the {feature} region differs in both appearance and structure."
    return f"The {feature} region is annotated as anomalous, but the modality evidence is uncertain."


def modality_answer(main_modality: str) -> str:
    return {
        "none": "No anomaly-specific modality is expected for a normal sample.",
        "rgb": "RGB provides the primary evidence.",
        "structure": "The structure modality provides the primary evidence.",
        "rgb_structure": "RGB and structure both provide useful evidence.",
        "uncertain": "The primary evidence modality is uncertain.",
    }[main_modality]


def semantic_answer(defect_semantic: str) -> str:
    return {
        "normal": "It is a normal sample.",
        "appearance": "It is mainly an appearance defect.",
        "geometry": "It is mainly a geometry defect.",
        "mixed": "It is a mixed appearance-and-geometry defect.",
        "unknown": "The defect type is uncertain.",
    }[defect_semantic]
