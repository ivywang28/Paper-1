from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
FCEA_DIR = ROOT / "experiments" / "fcea_feature_level"
BASE_EXP_DIR = ROOT / "experiments"
for import_path in (str(FCEA_DIR), str(BASE_EXP_DIR)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

from dataset import (  # type: ignore  # noqa: E402
    ROUTES,
    build_records as build_feature_records,
    route_from_scores,
    route_from_semantic,
)
from evaluate import grouped_metrics, route_metrics, write_csv  # type: ignore  # noqa: E402
from reliability import FeatureReliabilityArbitrator  # type: ignore  # noqa: E402
from region_residual_probe import read_xyz_tiff  # type: ignore  # noqa: E402


ROUTE_TO_ID = {route: idx for idx, route in enumerate(ROUTES)}


@dataclass(frozen=True)
class RegionDescriptor:
    sample_id: str
    object_class: str
    defect_label: str
    defect_semantic: str
    row: dict
    feature_record: object
    token_frac: float
    bbox_frac: float
    aspect_ratio: float
    compactness: float
    normal_z_std: float
    normal_grad_mean: float
    normal_grad_p95: float
    normal_z_range: float
    query_normal_z_absdiff: float
    query_normal_xyz_l2: float
    valid_ratio: float

    @property
    def oracle_route(self) -> str:
        values = [
            float(self.row["rgb_patch_auroc"]),
            float(self.row["depth_patch_auroc"]),
            float(self.row["fusion_patch_auroc"]),
        ]
        return ROUTES[int(np.argmax(values))]

    @property
    def evidence_scores(self) -> tuple[float, float, float]:
        rgb = float(self.row["rgb_score"])
        geometry = float(self.row["depth_score"])
        return rgb, geometry, (rgb + geometry) / 2.0

    @property
    def quality_scores(self) -> tuple[float, float, float]:
        return (
            float(self.row["rgb_patch_auroc"]),
            float(self.row["depth_patch_auroc"]),
            float(self.row["fusion_patch_auroc"]),
        )


@dataclass
class RegionLabel:
    surface_bin: str
    size_bin: str
    shape_bin: str

    @property
    def signature(self) -> str:
        return f"{self.surface_bin}_{self.size_bin}_{self.shape_bin}"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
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


def write_dict_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=8)
def cached_xyz(path: str) -> np.ndarray:
    return read_xyz_tiff(Path(path))


def load_mask(path: str, shape: tuple[int, int]) -> np.ndarray:
    mask = Image.open(path).convert("L")
    if mask.size != (shape[1], shape[0]):
        mask = mask.resize((shape[1], shape[0]), Image.Resampling.NEAREST)
    return np.asarray(mask) > 0


def safe_percentile(values: np.ndarray, q: float, default: float = 0.0) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return default
    return float(np.percentile(values, q))


def finite_mean(values: np.ndarray, default: float = 0.0) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return default
    return float(values.mean())


def finite_std(values: np.ndarray, default: float = 0.0) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return default
    return float(values.std())


def depth_gradient(z: np.ndarray) -> np.ndarray:
    zy, zx = np.gradient(z.astype(np.float32, copy=False))
    return np.sqrt(zx * zx + zy * zy)


def descriptor_from_row(row: dict, feature_record: object, grid: int) -> RegionDescriptor:
    normal_xyz = cached_xyz(str(row["normal_depth"]))
    query_xyz = cached_xyz(str(row["query_depth"]))
    if normal_xyz.shape != query_xyz.shape:
        raise ValueError(f"Depth shape mismatch for {row.get('sample_id')}")
    h, w = normal_xyz.shape[:2]
    mask = load_mask(str(row["mask"]), (h, w))
    valid = np.isfinite(normal_xyz).all(axis=2) & np.isfinite(query_xyz).all(axis=2)
    selected = mask & valid
    if not selected.any():
        bbox = row.get("bbox") or [0, 0, w, h]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        selected = np.zeros((h, w), dtype=bool)
        selected[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
        selected &= valid

    bbox = row.get("bbox") or [0, 0, w, h]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    bbox_frac = min(1.0, (bw * bh) / float(max(1, h * w)))
    aspect_ratio = bw / bh
    patch_tokens = row.get("patch_tokens") or []
    token_frac = len(patch_tokens) / float(max(1, grid * grid))
    compactness = len(patch_tokens) / float(max(1.0, bbox_frac * grid * grid))

    nz = normal_xyz[..., 2]
    qz = query_xyz[..., 2]
    grad = depth_gradient(nz)
    z_absdiff = np.abs(qz - nz)
    xyz_l2 = np.linalg.norm(query_xyz - normal_xyz, axis=2)

    return RegionDescriptor(
        sample_id=str(row.get("sample_id")),
        object_class=str(row.get("object_class", "")),
        defect_label=str(row.get("defect_label", row.get("defect_type", ""))),
        defect_semantic=str(row.get("defect_semantic_type", row.get("defect_semantic", "unknown"))).lower(),
        row=row,
        feature_record=feature_record,
        token_frac=float(token_frac),
        bbox_frac=float(bbox_frac),
        aspect_ratio=float(aspect_ratio),
        compactness=float(compactness),
        normal_z_std=finite_std(nz[selected]),
        normal_grad_mean=finite_mean(grad[selected]),
        normal_grad_p95=safe_percentile(grad[selected], 95.0),
        normal_z_range=safe_percentile(nz[selected], 95.0) - safe_percentile(nz[selected], 5.0),
        query_normal_z_absdiff=finite_mean(z_absdiff[selected]),
        query_normal_xyz_l2=finite_mean(xyz_l2[selected]),
        valid_ratio=float(selected.sum() / max(1, mask.sum())),
    )


class RegionLabeler:
    def __init__(self) -> None:
        self.rough_q = (0.0, 0.0)
        self.size_q = (0.0, 0.0)
        self.compact_q = (0.0, 0.0)

    def fit(self, records: list[RegionDescriptor]) -> "RegionLabeler":
        if not records:
            raise ValueError("RegionLabeler.fit received no records")
        rough = np.asarray([r.normal_grad_p95 for r in records], dtype=np.float32)
        size = np.asarray([r.token_frac for r in records], dtype=np.float32)
        compact = np.asarray([r.compactness for r in records], dtype=np.float32)
        self.rough_q = (float(np.quantile(rough, 0.33)), float(np.quantile(rough, 0.66)))
        self.size_q = (float(np.quantile(size, 0.33)), float(np.quantile(size, 0.66)))
        self.compact_q = (float(np.quantile(compact, 0.33)), float(np.quantile(compact, 0.66)))
        return self

    @staticmethod
    def ternary(value: float, q1: float, q2: float, low: str, mid: str, high: str) -> str:
        if value <= q1:
            return low
        if value <= q2:
            return mid
        return high

    def label(self, record: RegionDescriptor) -> RegionLabel:
        surface = self.ternary(record.normal_grad_p95, *self.rough_q, "smooth", "structured", "rough")
        size = self.ternary(record.token_frac, *self.size_q, "small", "medium", "large")
        compact_base = self.ternary(record.compactness, *self.compact_q, "sparse", "balanced", "compact")
        aspect = max(record.aspect_ratio, 1.0 / max(record.aspect_ratio, 1e-6))
        shape = "elongated" if aspect >= 2.5 else compact_base
        return RegionLabel(surface_bin=surface, size_bin=size, shape_bin=shape)


class RegionStructureArbitrator:
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.labeler = RegionLabeler()
        self.evidence_mean = np.zeros(3, dtype=np.float32)
        self.evidence_std = np.ones(3, dtype=np.float32)
        self.rough_mean = 0.0
        self.rough_std = 1.0
        self.evidence_weight = 1.0
        self.gate_weight = 0.0
        self.safety_uncertainty_threshold = 0.0
        self.safety_geometry_prior_threshold = 0.4
        self.global_counts: Counter[str] = Counter()
        self.semantic_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.surface_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.signature_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.surface_semantic_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.signature_semantic_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    def fit(self, records: list[RegionDescriptor]) -> "RegionStructureArbitrator":
        if not records:
            raise ValueError("RegionStructureArbitrator.fit received no records")
        self.labeler.fit(records)
        evidence = np.asarray([r.evidence_scores for r in records], dtype=np.float32)
        self.evidence_mean = evidence.mean(axis=0)
        self.evidence_std = evidence.std(axis=0)
        self.evidence_std[self.evidence_std < 1e-6] = 1.0
        rough = np.asarray([r.normal_grad_p95 for r in records], dtype=np.float32)
        self.rough_mean = float(rough.mean())
        self.rough_std = float(max(rough.std(), 1e-6))

        for record in records:
            label = self.labeler.label(record)
            route = record.oracle_route
            semantic = record.defect_semantic
            self.global_counts[route] += 1
            self.semantic_counts[semantic][route] += 1
            self.surface_counts[label.surface_bin][route] += 1
            self.signature_counts[label.signature][route] += 1
            self.surface_semantic_counts[(label.surface_bin, semantic)][route] += 1
            self.signature_semantic_counts[(label.signature, semantic)][route] += 1

        best_score = -float("inf")
        for evidence_weight in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            for gate_weight in (0.0, 0.25, 0.5, 0.75, 1.0):
                pred = [
                    self.predict(record, evidence_weight=evidence_weight, gate_weight=gate_weight)
                    for record in records
                ]
                score = mean_selected_quality(records, pred) - mean_regret(records, pred)
                if score > best_score:
                    best_score = score
                    self.evidence_weight = evidence_weight
                    self.gate_weight = gate_weight
        best_safety_score = -float("inf")
        for uncertainty_threshold in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
            for prior_threshold in (0.25, 0.33, 0.4, 0.5, 0.67):
                pred = [
                    self.predict_safety_gate(
                        record,
                        uncertainty_threshold=uncertainty_threshold,
                        geometry_prior_threshold=prior_threshold,
                    )
                    for record in records
                ]
                score = mean_selected_quality(records, pred) - mean_regret(records, pred)
                if score > best_safety_score:
                    best_safety_score = score
                    self.safety_uncertainty_threshold = uncertainty_threshold
                    self.safety_geometry_prior_threshold = prior_threshold
        return self

    def counts_for(self, record: RegionDescriptor) -> tuple[Counter[str], str, int]:
        label = self.labeler.label(record)
        semantic = record.defect_semantic
        chain = [
            (self.signature_semantic_counts[(label.signature, semantic)], "signature_semantic"),
            (self.signature_counts[label.signature], "signature"),
            (self.surface_semantic_counts[(label.surface_bin, semantic)], "surface_semantic"),
            (self.surface_counts[label.surface_bin], "surface"),
            (self.semantic_counts[semantic], "semantic"),
            (self.global_counts, "global"),
        ]
        for counts, source in chain:
            total = sum(counts.values())
            if total > 0:
                return counts, source, total
        return Counter(), "empty", 0

    def route_prior(self, record: RegionDescriptor) -> tuple[np.ndarray, str, int]:
        counts, source, total = self.counts_for(record)
        probs = np.asarray(
            [(counts[route] + self.alpha) / (total + self.alpha * len(ROUTES)) for route in ROUTES],
            dtype=np.float32,
        )
        return probs, source, total

    def evidence_logits(self, record: RegionDescriptor) -> np.ndarray:
        evidence = np.asarray(record.evidence_scores, dtype=np.float32)
        return (evidence - self.evidence_mean) / self.evidence_std

    def geometry_uncertainty(self, record: RegionDescriptor) -> float:
        return float(np.clip((record.normal_grad_p95 - self.rough_mean) / self.rough_std, -2.0, 2.0))

    def predict_prior(self, record: RegionDescriptor) -> str:
        prior, _source, _n = self.route_prior(record)
        return ROUTES[int(np.argmax(prior))]

    def predict(
        self,
        record: RegionDescriptor,
        evidence_weight: float | None = None,
        gate_weight: float | None = None,
    ) -> str:
        prior, _source, _n = self.route_prior(record)
        ew = self.evidence_weight if evidence_weight is None else evidence_weight
        gw = self.gate_weight if gate_weight is None else gate_weight
        logits = np.log(prior.clip(min=1e-6)) + ew * self.evidence_logits(record)
        uncertainty = self.geometry_uncertainty(record)
        logits[ROUTE_TO_ID["geometry"]] -= gw * max(0.0, uncertainty)
        logits[ROUTE_TO_ID["shared"]] -= 0.5 * gw * max(0.0, uncertainty)
        return ROUTES[int(np.argmax(logits))]

    def predict_safety_gate(
        self,
        record: RegionDescriptor,
        uncertainty_threshold: float | None = None,
        geometry_prior_threshold: float | None = None,
    ) -> str:
        base = route_from_scores(record.evidence_scores[0], record.evidence_scores[1])
        if base != "geometry":
            return base
        prior, _source, _n = self.route_prior(record)
        prior_route = ROUTES[int(np.argmax(prior))]
        uncertainty = self.geometry_uncertainty(record)
        u_th = self.safety_uncertainty_threshold if uncertainty_threshold is None else uncertainty_threshold
        p_th = self.safety_geometry_prior_threshold if geometry_prior_threshold is None else geometry_prior_threshold
        if uncertainty >= u_th and prior[ROUTE_TO_ID["geometry"]] <= p_th:
            return prior_route if prior_route != "geometry" else "shared"
        return base

    def detail(self, record: RegionDescriptor) -> dict:
        label = self.labeler.label(record)
        prior, source, prior_n = self.route_prior(record)
        evidence = self.evidence_logits(record)
        uncertainty = self.geometry_uncertainty(record)
        return {
            "region_signature": label.signature,
            "surface_bin": label.surface_bin,
            "size_bin": label.size_bin,
            "shape_bin": label.shape_bin,
            "prior_rgb": float(prior[0]),
            "prior_geometry": float(prior[1]),
            "prior_shared": float(prior[2]),
            "prior_source": source,
            "prior_n": int(prior_n),
            "evidence_weight": float(self.evidence_weight),
            "gate_weight": float(self.gate_weight),
            "safety_uncertainty_threshold": float(self.safety_uncertainty_threshold),
            "safety_geometry_prior_threshold": float(self.safety_geometry_prior_threshold),
            "geometry_uncertainty": float(uncertainty),
            "evidence_rgb_z": float(evidence[0]),
            "evidence_geometry_z": float(evidence[1]),
            "evidence_shared_z": float(evidence[2]),
        }


def mean_selected_quality(records: list[RegionDescriptor], pred_routes: list[str]) -> float:
    selected = []
    for record, route in zip(records, pred_routes):
        selected.append(record.quality_scores[ROUTES.index(route)])
    return float(np.mean(selected)) if selected else float("nan")


def mean_regret(records: list[RegionDescriptor], pred_routes: list[str]) -> float:
    regrets = []
    for record, route in zip(records, pred_routes):
        selected = record.quality_scores[ROUTES.index(route)]
        regrets.append(max(record.quality_scores) - selected)
    return float(np.mean(regrets)) if regrets else float("nan")


def split_records(
    records: list[RegionDescriptor],
    split_mode: str,
    train_ratio: float,
    holdout_categories: list[str],
    holdout_regions: list[str],
    seed: int,
) -> tuple[list[RegionDescriptor], list[RegionDescriptor], RegionLabeler | None]:
    if split_mode == "category_holdout":
        holdout = set(holdout_categories)
        if not holdout:
            cats = sorted({record.object_class for record in records})
            holdout = set(cats[-max(1, len(cats) // 5) :])
        return (
            [record for record in records if record.object_class not in holdout],
            [record for record in records if record.object_class in holdout],
            None,
        )

    if split_mode == "region_holdout":
        split_labeler = RegionLabeler().fit(records)
        region_for = {record.sample_id: split_labeler.label(record).surface_bin for record in records}
        holdout = set(holdout_regions or ["rough"])
        return (
            [record for record in records if region_for[record.sample_id] not in holdout],
            [record for record in records if region_for[record.sample_id] in holdout],
            split_labeler,
        )

    rng = np.random.default_rng(seed)
    indices = np.arange(len(records))
    rng.shuffle(indices)
    cut = max(1, min(len(records) - 1, int(round(len(records) * train_ratio))))
    train_idx = set(indices[:cut].tolist())
    return (
        [record for idx, record in enumerate(records) if idx in train_idx],
        [record for idx, record in enumerate(records) if idx not in train_idx],
        None,
    )


def fixed_route(records: list[RegionDescriptor], route: str) -> list[str]:
    return [route for _ in records]


def semantic_prior(records: list[RegionDescriptor]) -> list[str]:
    return [route_from_semantic(record.defect_semantic) for record in records]


def evidence_dominant(records: list[RegionDescriptor]) -> list[str]:
    return [route_from_scores(record.evidence_scores[0], record.evidence_scores[1]) for record in records]


def feature_records(records: list[RegionDescriptor]) -> list:
    return [record.feature_record for record in records]


def ml_feature_names() -> list[str]:
    return [
        "rgb_score",
        "depth_score",
        "shared_score",
        "rgb_minus_depth",
        "abs_rgb_depth_gap",
        "token_frac",
        "bbox_frac",
        "log_aspect_ratio",
        "compactness",
        "normal_z_std",
        "normal_grad_mean",
        "normal_grad_p95",
        "normal_z_range",
        "query_normal_z_absdiff",
        "query_normal_xyz_l2",
        "valid_ratio",
        "semantic_appearance",
        "semantic_geometry",
        "semantic_mixed",
    ]


def ml_features(records: list[RegionDescriptor]) -> np.ndarray:
    rows = []
    for record in records:
        rgb, depth, shared = record.evidence_scores
        semantic = record.defect_semantic
        rows.append(
            [
                rgb,
                depth,
                shared,
                rgb - depth,
                abs(rgb - depth),
                record.token_frac,
                record.bbox_frac,
                math.log(max(record.aspect_ratio, 1.0 / max(record.aspect_ratio, 1e-6))),
                record.compactness,
                record.normal_z_std,
                record.normal_grad_mean,
                record.normal_grad_p95,
                record.normal_z_range,
                record.query_normal_z_absdiff,
                record.query_normal_xyz_l2,
                record.valid_ratio,
                1.0 if semantic == "appearance" else 0.0,
                1.0 if semantic == "geometry" else 0.0,
                1.0 if semantic == "mixed" else 0.0,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


class RegionMLRouter:
    def __init__(self, kind: str, seed: int) -> None:
        self.kind = kind
        self.scaler = StandardScaler()
        if kind == "logreg":
            self.model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        elif kind == "forest":
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=4,
                min_samples_leaf=8,
                class_weight="balanced",
                random_state=seed,
            )
        else:
            raise ValueError(f"Unknown router kind: {kind}")

    def fit(self, records: list[RegionDescriptor]) -> "RegionMLRouter":
        x = ml_features(records)
        y = np.asarray([ROUTE_TO_ID[record.oracle_route] for record in records], dtype=np.int64)
        x = self.scaler.fit_transform(x)
        self.model.fit(x, y)
        return self

    def predict(self, records: list[RegionDescriptor]) -> list[str]:
        x = self.scaler.transform(ml_features(records))
        y = self.model.predict(x)
        return [ROUTES[int(idx)] for idx in y]

    def route_probabilities(self, records: list[RegionDescriptor]) -> np.ndarray:
        x = self.scaler.transform(ml_features(records))
        probs = np.zeros((len(records), len(ROUTES)), dtype=np.float32)
        if len(records) == 0:
            return probs
        raw = self.model.predict_proba(x)
        for col, cls in enumerate(self.model.classes_):
            probs[:, int(cls)] = raw[:, col]
        return probs


def split_calibration_records(
    records: list[RegionDescriptor],
    val_ratio: float,
    seed: int,
) -> tuple[list[RegionDescriptor], list[RegionDescriptor]]:
    rng = np.random.default_rng(seed)
    train: list[RegionDescriptor] = []
    val: list[RegionDescriptor] = []
    by_route: dict[str, list[RegionDescriptor]] = defaultdict(list)
    for record in records:
        by_route[record.oracle_route].append(record)
    for route_records in by_route.values():
        shuffled = route_records[:]
        rng.shuffle(shuffled)
        if len(shuffled) <= 2:
            train.extend(shuffled)
            continue
        n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_ratio))))
        val.extend(shuffled[:n_val])
        train.extend(shuffled[n_val:])
    if not train or not val:
        indices = np.arange(len(records))
        rng.shuffle(indices)
        cut = max(1, min(len(records) - 1, int(round(len(records) * (1.0 - val_ratio)))))
        train_idx = set(indices[:cut].tolist())
        return (
            [record for idx, record in enumerate(records) if idx in train_idx],
            [record for idx, record in enumerate(records) if idx not in train_idx],
        )
    return train, val


def do_no_harm_predictions(
    router: RegionMLRouter,
    records: list[RegionDescriptor],
    threshold: float,
) -> tuple[list[str], list[float], list[str]]:
    base = evidence_dominant(records)
    router_routes = router.predict(records)
    probs = router.route_probabilities(records)
    confidence = probs.max(axis=1) if len(records) else np.asarray([], dtype=np.float32)
    pred: list[str] = []
    actions: list[str] = []
    for base_route, router_route, conf in zip(base, router_routes, confidence):
        if router_route != base_route and float(conf) >= threshold:
            pred.append(router_route)
            actions.append("override")
        else:
            pred.append(base_route)
            actions.append("base")
    return pred, [float(v) for v in confidence], actions


def calibrate_do_no_harm_router(
    router: RegionMLRouter,
    val_records: list[RegionDescriptor],
) -> dict:
    base = evidence_dominant(val_records)
    base_metrics = route_metrics(feature_records(val_records), base)
    best_threshold = 1.1
    best_metrics = base_metrics
    best_pred = base
    candidates = [0.34, 0.4, 0.45, 0.5, 0.55, 0.6, 0.67, 0.75, 0.85, 0.95]
    for threshold in candidates:
        pred, _confidence, _actions = do_no_harm_predictions(router, val_records, threshold)
        metrics = route_metrics(feature_records(val_records), pred)
        better_quality = metrics["mean_selected_pauroc"] > best_metrics["mean_selected_pauroc"] + 1e-9
        same_quality = abs(metrics["mean_selected_pauroc"] - best_metrics["mean_selected_pauroc"]) <= 1e-9
        better_overtrust = metrics["structure_overtrust_rate"] < best_metrics["structure_overtrust_rate"]
        if better_quality or (same_quality and better_overtrust):
            best_threshold = threshold
            best_metrics = metrics
            best_pred = pred

    if best_metrics["mean_selected_pauroc"] < base_metrics["mean_selected_pauroc"]:
        best_threshold = 1.1
        best_metrics = base_metrics
        best_pred = base
    overrides = sum(1 for before, after in zip(base, best_pred) if before != after)
    return {
        "threshold": float(best_threshold),
        "val_rows": len(val_records),
        "base_metrics": base_metrics,
        "selected_metrics": best_metrics,
        "override_rate": overrides / max(1, len(val_records)),
    }


def write_report(
    path: Path,
    config: dict,
    train_records: list[RegionDescriptor],
    test_records: list[RegionDescriptor],
    methods: dict[str, dict],
    model: RegionStructureArbitrator,
    split_labeler: RegionLabeler | None,
) -> None:
    train_labels = [model.labeler.label(record) for record in train_records]
    test_labels = [model.labeler.label(record) for record in test_records]
    lines = [
        "# Region-Structure FCEA Probe",
        "",
        "This experiment tests whether public RGB-D geometry around semantic-pair regions can support evidence arbitration without object-class routing.",
        "",
        "## Data",
        "",
        f"- Train rows: {len(train_records)}",
        f"- Test rows: {len(test_records)}",
        f"- Split mode: {config['split_mode']}",
        f"- Holdout categories: {', '.join(config['holdout_categories']) if config['holdout_categories'] else '(auto/none)'}",
        f"- Holdout regions: {', '.join(config['holdout_regions']) if config['holdout_regions'] else '(auto/none)'}",
        f"- Calibration train rows: {config.get('calibration_train_rows', '(not used)')}",
        f"- Calibration validation rows: {config.get('calibration_val_rows', '(not used)')}",
        f"- Do-no-harm confidence threshold: {config.get('do_no_harm_threshold', '(not used)')}",
        f"- Tuned evidence weight: {model.evidence_weight:.3f}",
        f"- Tuned geometry gate weight: {model.gate_weight:.3f}",
        f"- Tuned safety uncertainty threshold: {model.safety_uncertainty_threshold:.3f}",
        f"- Tuned safety geometry-prior threshold: {model.safety_geometry_prior_threshold:.3f}",
        "",
        "## Region Labels",
        "",
        "The optimized method uses only mask/patch shape, normal-reference local depth roughness, and RGB-D evidence scores. It does not use object class names.",
        "",
        "| Split | smooth | structured | rough |",
        "|---|---:|---:|---:|",
    ]
    for split_name, labels in (("train", train_labels), ("test", test_labels)):
        counts = Counter(label.surface_bin for label in labels)
        lines.append(
            f"| {split_name} | {counts.get('smooth', 0)} | {counts.get('structured', 0)} | {counts.get('rough', 0)} |"
        )
    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "| Method | Route Acc | Bal Acc | Selected P-AUROC | Oracle P-AUROC | Regret | Structure Overtrust | Structure Regret |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, vals in methods.items():
        lines.append(
            f"| {name} | {vals['route_accuracy']:.4f} | {vals['route_balanced_accuracy']:.4f} | "
            f"{vals['mean_selected_pauroc']:.4f} | {vals['mean_oracle_pauroc']:.4f} | "
            f"{vals['mean_regret']:.4f} | {vals['structure_overtrust_rate']:.4f} | "
            f"{vals['structure_subset_regret']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If `region_structure_arbitration` beats `current_weak_feature_fcea`, public-data geometry descriptors are a stronger route than object/defect weak feature labels.",
            "- If it also beats `evidence_dominant`, the method has a stronger claim than simple per-sample evidence picking.",
            "- `validated_do_no_harm_forest` uses an internal validation split to decide when the region router may override `evidence_dominant`.",
            "- If it only reduces structure overtrust but loses selected P-AUROC, the honest claim should be robustness/diagnosis rather than main-score superiority.",
            "",
            "## Caveats",
            "",
            "- The semantic-pair route target still uses patch AUROC as diagnostic supervision.",
            "- Region descriptors are extracted from benchmark masks, so this remains a bridge toward a deployable pixel-level method.",
            "- Region-holdout uses unsupervised descriptor families and no route labels, but it still depends on the current semantic-pair set.",
        ]
    )
    if split_labeler is not None:
        lines.extend(
            [
                "",
                "## Region-Holdout Note",
                "",
                "The region split was created from unsupervised surface roughness bins, not object class names or route labels.",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run region-structure evidence arbitration diagnostics.")
    parser.add_argument("--semantic-pairs", type=Path, default=Path("outputs/semantic_pair_minival/semantic_pairs.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/region_structure_fcea_category_holdout"))
    parser.add_argument("--split-mode", choices=["random", "category_holdout", "region_holdout"], default="category_holdout")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--holdout-categories", nargs="*", default=["rope", "tire"])
    parser.add_argument("--holdout-regions", nargs="*", default=[])
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.25)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(args.semantic_pairs)
    f_records = build_feature_records(rows)
    feature_by_id = {record.sample_id: record for record in f_records}
    records: list[RegionDescriptor] = []
    for row in rows:
        sample_id = str(row.get("sample_id"))
        if sample_id not in feature_by_id:
            continue
        records.append(descriptor_from_row(row, feature_by_id[sample_id], args.grid))
    if len(records) < 4:
        raise ValueError("Need at least 4 region descriptors.")

    train_records, test_records, split_labeler = split_records(
        records,
        split_mode=args.split_mode,
        train_ratio=args.train_ratio,
        holdout_categories=args.holdout_categories,
        holdout_regions=args.holdout_regions,
        seed=args.seed,
    )
    if not train_records or not test_records:
        raise ValueError("Train/test split produced an empty split.")

    region_model = RegionStructureArbitrator(alpha=args.alpha).fit(train_records)
    weak_model = FeatureReliabilityArbitrator(alpha=args.alpha).fit(feature_records(train_records))
    logreg_router = RegionMLRouter("logreg", seed=args.seed).fit(train_records)
    forest_router = RegionMLRouter("forest", seed=args.seed).fit(train_records)
    calibration_train, calibration_val = split_calibration_records(
        train_records,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    calibrated_forest = RegionMLRouter("forest", seed=args.seed).fit(calibration_train)
    calibration = calibrate_do_no_harm_router(calibrated_forest, calibration_val)
    validated_do_no_harm, validated_confidence, validated_actions = do_no_harm_predictions(
        calibrated_forest,
        test_records,
        threshold=float(calibration["threshold"]),
    )

    region_prior_pred = [region_model.predict_prior(record) for record in test_records]
    region_pred = [region_model.predict(record) for record in test_records]
    predictions = {
        "rgb_only": fixed_route(test_records, "rgb"),
        "geometry_only": fixed_route(test_records, "geometry"),
        "shared_fusion_only": fixed_route(test_records, "shared"),
        "semantic_prior": semantic_prior(test_records),
        "evidence_dominant": evidence_dominant(test_records),
        "current_weak_feature_fcea": [
            weak_model.predict_arbitrated(record.feature_record) for record in test_records
        ],
        "region_structure_prior": region_prior_pred,
        "region_structure_arbitration": region_pred,
        "region_safety_gate": [region_model.predict_safety_gate(record) for record in test_records],
        "region_logreg_router": logreg_router.predict(test_records),
        "region_forest_router": forest_router.predict(test_records),
        "validated_do_no_harm_forest": validated_do_no_harm,
    }
    methods = {
        name: route_metrics(feature_records(test_records), pred_routes)
        for name, pred_routes in predictions.items()
    }

    prediction_rows = []
    for idx, record in enumerate(test_records):
        detail = region_model.detail(record)
        prediction_rows.append(
            {
                "sample_id": record.sample_id,
                "object_class": record.object_class,
                "defect_label": record.defect_label,
                "defect_semantic": record.defect_semantic,
                "oracle_route": record.oracle_route,
                "rgb_patch_auroc": f"{record.quality_scores[0]:.6f}",
                "depth_patch_auroc": f"{record.quality_scores[1]:.6f}",
                "fusion_patch_auroc": f"{record.quality_scores[2]:.6f}",
                "rgb_score": f"{record.evidence_scores[0]:.6f}",
                "depth_score": f"{record.evidence_scores[1]:.6f}",
                "token_frac": f"{record.token_frac:.6f}",
                "bbox_frac": f"{record.bbox_frac:.6f}",
                "aspect_ratio": f"{record.aspect_ratio:.6f}",
                "compactness": f"{record.compactness:.6f}",
                "normal_z_std": f"{record.normal_z_std:.6f}",
                "normal_grad_mean": f"{record.normal_grad_mean:.6f}",
                "normal_grad_p95": f"{record.normal_grad_p95:.6f}",
                "normal_z_range": f"{record.normal_z_range:.6f}",
                "query_normal_z_absdiff": f"{record.query_normal_z_absdiff:.6f}",
                "query_normal_xyz_l2": f"{record.query_normal_xyz_l2:.6f}",
                "valid_ratio": f"{record.valid_ratio:.6f}",
                "validated_confidence": f"{validated_confidence[idx]:.6f}",
                "validated_action": validated_actions[idx],
                **{f"pred_{name}": routes[idx] for name, routes in predictions.items()},
                **detail,
            }
        )

    metric_rows = [{"method": name, **vals} for name, vals in methods.items()]
    write_csv(args.out_dir / "metrics_table.csv", metric_rows)
    write_dict_csv(args.out_dir / "predictions.csv", prediction_rows)
    write_dict_csv(
        args.out_dir / "region_group_metrics.csv",
        grouped_metrics(feature_records(test_records), region_pred, "defect_semantic"),
    )
    region_groups = defaultdict(list)
    for idx, record in enumerate(test_records):
        region_groups[region_model.labeler.label(record).signature].append(idx)
    region_metric_rows = []
    test_f_records = feature_records(test_records)
    for signature, indices in sorted(region_groups.items()):
        sub_records = [test_f_records[idx] for idx in indices]
        sub_pred = [region_pred[idx] for idx in indices]
        region_metric_rows.append({"region_signature": signature, "n": len(indices), **route_metrics(sub_records, sub_pred)})
    write_dict_csv(args.out_dir / "signature_group_metrics.csv", region_metric_rows)

    config = {
        "semantic_pairs": str(args.semantic_pairs),
        "out_dir": str(args.out_dir),
        "split_mode": args.split_mode,
        "train_ratio": args.train_ratio,
        "holdout_categories": list(args.holdout_categories),
        "holdout_regions": list(args.holdout_regions),
        "grid": args.grid,
        "seed": args.seed,
        "alpha": args.alpha,
        "val_ratio": args.val_ratio,
        "calibration_train_rows": len(calibration_train),
        "calibration_val_rows": len(calibration_val),
        "do_no_harm_threshold": calibration["threshold"],
    }
    summary = {
        "config": config,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "train_rows": len(train_records),
        "test_rows": len(test_records),
        "route_counts_train": dict(Counter(record.oracle_route for record in train_records)),
        "route_counts_test": dict(Counter(record.oracle_route for record in test_records)),
        "surface_counts_train": dict(Counter(region_model.labeler.label(record).surface_bin for record in train_records)),
        "surface_counts_test": dict(Counter(region_model.labeler.label(record).surface_bin for record in test_records)),
        "signature_counts_train": dict(Counter(region_model.labeler.label(record).signature for record in train_records)),
        "signature_counts_test": dict(Counter(region_model.labeler.label(record).signature for record in test_records)),
        "tuned_evidence_weight": region_model.evidence_weight,
        "tuned_gate_weight": region_model.gate_weight,
        "tuned_safety_uncertainty_threshold": region_model.safety_uncertainty_threshold,
        "tuned_safety_geometry_prior_threshold": region_model.safety_geometry_prior_threshold,
        "weak_feature_tuned_evidence_weight": weak_model.evidence_weight,
        "calibration": calibration,
        "validated_override_rate_test": sum(1 for action in validated_actions if action == "override") / max(1, len(validated_actions)),
        "forest_feature_importance": dict(
            sorted(
                zip(ml_feature_names(), [float(v) for v in forest_router.model.feature_importances_]),
                key=lambda item: item[1],
                reverse=True,
            )
        ),
        "methods": methods,
    }
    (args.out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(
        args.out_dir / "report.md",
        config=config,
        train_records=train_records,
        test_records=test_records,
        methods=methods,
        model=region_model,
        split_labeler=split_labeler,
    )

    print(f"Train rows: {len(train_records)}")
    print(f"Test rows: {len(test_records)}")
    print(f"Report: {(args.out_dir / 'report.md').resolve()}")


if __name__ == "__main__":
    main()
