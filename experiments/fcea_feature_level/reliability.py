from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from dataset import FeatureRecord, ROUTES, route_from_scores, route_from_semantic


class FeatureReliabilityArbitrator:
    """Feature-level route prior plus evidence-score arbitration.

    The model deliberately avoids object-class inputs. It learns route priors
    from manufacturing feature type and defect semantics, then combines that
    prior with per-sample RGB/geometry evidence scores.
    """

    def __init__(self, alpha: float = 1.0, evidence_weight_grid: tuple[float, ...] | None = None) -> None:
        self.alpha = alpha
        self.evidence_weight_grid = evidence_weight_grid or (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
        self.evidence_weight = 1.0
        self.global_counts: Counter[str] = Counter()
        self.semantic_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.feature_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.feature_semantic_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.evidence_mean = np.zeros(3, dtype=np.float32)
        self.evidence_std = np.ones(3, dtype=np.float32)

    def fit(self, records: list[FeatureRecord]) -> "FeatureReliabilityArbitrator":
        if not records:
            raise ValueError("FeatureReliabilityArbitrator.fit received no records")
        evidence = np.asarray([record.evidence_scores for record in records], dtype=np.float32)
        self.evidence_mean = evidence.mean(axis=0)
        self.evidence_std = evidence.std(axis=0)
        self.evidence_std[self.evidence_std < 1e-6] = 1.0

        for record in records:
            route = record.oracle_route
            self.global_counts[route] += 1
            self.semantic_counts[record.defect_semantic][route] += 1
            self.feature_counts[record.feature_type][route] += 1
            self.feature_semantic_counts[(record.feature_type, record.defect_semantic)][route] += 1

        best_weight = 0.0
        best_score = -float("inf")
        for weight in self.evidence_weight_grid:
            pred = [self.predict_arbitrated(record, evidence_weight=weight) for record in records]
            score = mean_selected_quality(records, pred) - mean_regret(records, pred)
            if score > best_score:
                best_score = score
                best_weight = weight
        self.evidence_weight = best_weight
        return self

    def route_prior(self, record: FeatureRecord) -> tuple[np.ndarray, str, int]:
        key = (record.feature_type, record.defect_semantic)
        if sum(self.feature_semantic_counts[key].values()) > 0:
            counts = self.feature_semantic_counts[key]
            source = "feature_semantic"
        elif sum(self.feature_counts[record.feature_type].values()) > 0:
            counts = self.feature_counts[record.feature_type]
            source = "feature"
        elif sum(self.semantic_counts[record.defect_semantic].values()) > 0:
            counts = self.semantic_counts[record.defect_semantic]
            source = "semantic"
        else:
            counts = self.global_counts
            source = "global"
        total = sum(counts.values())
        probs = np.asarray(
            [(counts[route] + self.alpha) / (total + self.alpha * len(ROUTES)) for route in ROUTES],
            dtype=np.float32,
        )
        return probs, source, total

    def predict_prior(self, record: FeatureRecord) -> str:
        prior, _source, _n = self.route_prior(record)
        return ROUTES[int(np.argmax(prior))]

    def evidence_logits(self, record: FeatureRecord) -> np.ndarray:
        evidence = np.asarray(record.evidence_scores, dtype=np.float32)
        return (evidence - self.evidence_mean) / self.evidence_std

    def predict_arbitrated(self, record: FeatureRecord, evidence_weight: float | None = None) -> str:
        prior, _source, _n = self.route_prior(record)
        weight = self.evidence_weight if evidence_weight is None else evidence_weight
        logits = np.log(prior.clip(min=1e-6)) + weight * self.evidence_logits(record)
        return ROUTES[int(np.argmax(logits))]

    def prediction_detail(self, record: FeatureRecord) -> dict:
        prior, source, prior_n = self.route_prior(record)
        evidence = self.evidence_logits(record)
        logits = np.log(prior.clip(min=1e-6)) + self.evidence_weight * evidence
        return {
            "prior_rgb": float(prior[0]),
            "prior_geometry": float(prior[1]),
            "prior_shared": float(prior[2]),
            "prior_source": source,
            "prior_n": prior_n,
            "evidence_weight": self.evidence_weight,
            "arbitration_rgb": float(logits[0]),
            "arbitration_geometry": float(logits[1]),
            "arbitration_shared": float(logits[2]),
        }


def semantic_prior_route(record: FeatureRecord) -> str:
    return route_from_semantic(record.defect_semantic)


def evidence_dominant_route(record: FeatureRecord) -> str:
    rgb, geometry, _shared = record.evidence_scores
    return route_from_scores(rgb, geometry)


def mean_selected_quality(records: list[FeatureRecord], pred_routes: list[str]) -> float:
    if not records:
        return float("nan")
    selected = []
    for record, route in zip(records, pred_routes):
        selected.append(record.quality_scores[ROUTES.index(route)])
    return float(np.mean(selected))


def mean_regret(records: list[FeatureRecord], pred_routes: list[str]) -> float:
    if not records:
        return float("nan")
    regrets = []
    for record, route in zip(records, pred_routes):
        selected = record.quality_scores[ROUTES.index(route)]
        regrets.append(max(record.quality_scores) - selected)
    return float(np.mean(regrets))
