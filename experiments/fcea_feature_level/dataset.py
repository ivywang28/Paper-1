from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


ROUTES = ["rgb", "geometry", "shared"]
ROUTE_TO_ID = {route: idx for idx, route in enumerate(ROUTES)}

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
    "freeform",
    "other",
}

STRUCTURE_SENSITIVE_FEATURES = {
    "hole",
    "slot",
    "step",
    "edge",
    "thread",
    "boss",
    "chamfer",
    "cylinder",
}

DEFECT_TO_FEATURE_HINTS = {
    "hole": "hole",
    "thread": "thread",
    "cut": "edge",
    "tear": "edge",
    "broken": "edge",
    "crack": "edge",
    "bent": "step",
    "dent": "plane",
    "bump": "plane",
    "missing": "edge",
    "rough": "plane",
}

# MVTec 3D-AD categories are not machining features. These weak labels only make
# the public-data smoke path runnable until real feature annotations are present.
OBJECT_TO_WEAK_FEATURE = {
    "bagel": "hole",
    "cable_gland": "thread",
    "carrot": "cylinder",
    "cookie": "plane",
    "dowel": "cylinder",
    "foam": "plane",
    "peach": "cylinder",
    "potato": "freeform",
    "rope": "cylinder",
    "tire": "edge",
}


@dataclass(frozen=True)
class FeatureRecord:
    row: dict
    sample_id: str
    object_class: str
    defect_label: str
    defect_semantic: str
    feature_type: str
    feature_source: str
    oracle_route: str
    evidence_scores: tuple[float, float, float]
    quality_scores: tuple[float, float, float]
    structure_sensitive: bool


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL row") from exc
    return rows


def safe_float(row: dict, key: str) -> float | None:
    value = row.get(key)
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def normalize_feature(value: object) -> str | None:
    text = str(value or "").strip().lower().replace("-", "_")
    if text in {"", "unknown", "nan", "none"}:
        return None
    if text in FEATURE_TYPES:
        return text
    return "other"


def infer_feature(row: dict) -> tuple[str, str]:
    for key in ("manufacturing_feature_type", "feature_type", "part_feature"):
        feature = normalize_feature(row.get(key))
        if feature:
            return feature, "provided"

    defect = str(row.get("defect_label", row.get("defect_type", ""))).lower()
    for word, feature in DEFECT_TO_FEATURE_HINTS.items():
        if word in defect:
            return feature, "defect_heuristic"

    obj = str(row.get("object_class", row.get("part_type", ""))).strip().lower()
    if obj in OBJECT_TO_WEAK_FEATURE:
        return OBJECT_TO_WEAK_FEATURE[obj], "object_heuristic"
    return "other", "fallback"


def infer_semantic(row: dict) -> str:
    return str(row.get("defect_semantic_type") or row.get("defect_semantic") or "unknown").strip().lower()


def route_from_semantic(semantic: str) -> str:
    if semantic == "appearance":
        return "rgb"
    if semantic == "geometry":
        return "geometry"
    if semantic == "mixed":
        return "shared"
    return "shared"


def route_from_scores(rgb_score: float, depth_score: float, margin: float = 0.25) -> str:
    if rgb_score >= depth_score + margin:
        return "rgb"
    if depth_score >= rgb_score + margin:
        return "geometry"
    return "shared"


def oracle_route(row: dict) -> str:
    values = [
        float(row["rgb_patch_auroc"]),
        float(row["depth_patch_auroc"]),
        float(row["fusion_patch_auroc"]),
    ]
    return ROUTES[int(np.argmax(values))]


def evidence_scores(row: dict) -> tuple[float, float, float]:
    rgb = float(row["rgb_score"])
    geometry = float(row["depth_score"])
    shared = (rgb + geometry) / 2.0
    return rgb, geometry, shared


def quality_scores(row: dict) -> tuple[float, float, float]:
    return (
        float(row["rgb_patch_auroc"]),
        float(row["depth_patch_auroc"]),
        float(row["fusion_patch_auroc"]),
    )


def build_records(rows: Iterable[dict]) -> list[FeatureRecord]:
    needed = [
        "rgb_score",
        "depth_score",
        "rgb_patch_auroc",
        "depth_patch_auroc",
        "fusion_patch_auroc",
    ]
    records: list[FeatureRecord] = []
    for idx, row in enumerate(rows):
        if any(safe_float(row, key) is None for key in needed):
            continue
        feature_type, feature_source = infer_feature(row)
        semantic = infer_semantic(row)
        records.append(
            FeatureRecord(
                row=row,
                sample_id=str(row.get("sample_id", f"row_{idx}")),
                object_class=str(row.get("object_class", row.get("part_id", ""))),
                defect_label=str(row.get("defect_label", row.get("defect_type", ""))),
                defect_semantic=semantic,
                feature_type=feature_type,
                feature_source=feature_source,
                oracle_route=oracle_route(row),
                evidence_scores=evidence_scores(row),
                quality_scores=quality_scores(row),
                structure_sensitive=feature_type in STRUCTURE_SENSITIVE_FEATURES,
            )
        )
    return records


def split_records(
    records: list[FeatureRecord],
    split_mode: str,
    train_ratio: float,
    holdout_categories: list[str],
    holdout_features: list[str],
    seed: int,
) -> tuple[list[FeatureRecord], list[FeatureRecord]]:
    if split_mode == "category_holdout":
        holdout = set(holdout_categories)
        if not holdout:
            cats = sorted({record.object_class for record in records})
            holdout = set(cats[-max(1, len(cats) // 5):])
        return (
            [record for record in records if record.object_class not in holdout],
            [record for record in records if record.object_class in holdout],
        )

    if split_mode == "feature_holdout":
        holdout = set(holdout_features)
        if not holdout:
            features = sorted({record.feature_type for record in records})
            holdout = set(features[-max(1, len(features) // 5):])
        return (
            [record for record in records if record.feature_type not in holdout],
            [record for record in records if record.feature_type in holdout],
        )

    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    cut = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * train_ratio))))
    return shuffled[:cut], shuffled[cut:]


def route_counts(records: Iterable[FeatureRecord]) -> dict[str, int]:
    return dict(Counter(record.oracle_route for record in records))


def feature_source_counts(records: Iterable[FeatureRecord]) -> dict[str, int]:
    return dict(Counter(record.feature_source for record in records))
