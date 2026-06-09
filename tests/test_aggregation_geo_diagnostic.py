from __future__ import annotations

import argparse

import numpy as np

from experiments.analyze_aggregation_geo_diagnostic import (
    aggregate_image_score,
    compute_fusion_metrics,
    topk_ratio_from_name,
    topk_compactness,
)


def test_topk_aggregation_emphasizes_sparse_hotspot() -> None:
    values = np.zeros((10, 10), dtype=np.float32)
    values[4, 4] = 10.0
    valid = np.ones_like(values, dtype=bool)

    assert aggregate_image_score(values, valid, "top1") > aggregate_image_score(values, valid, "mean")
    assert aggregate_image_score(values, valid, "valid_top1") == aggregate_image_score(values, valid, "top1")
    assert topk_ratio_from_name("top10") > topk_ratio_from_name("top1")


def test_topk_compactness_is_higher_for_connected_region() -> None:
    connected = np.zeros((8, 8), dtype=np.float32)
    connected[2:4, 2:4] = 10.0
    scattered = np.zeros((8, 8), dtype=np.float32)
    scattered[0, 0] = 10.0
    scattered[0, 7] = 9.0
    scattered[7, 0] = 8.0
    scattered[7, 7] = 7.0
    valid = np.ones_like(connected, dtype=bool)

    assert topk_compactness(connected, valid, topk_ratio=4 / 64) > topk_compactness(scattered, valid, topk_ratio=4 / 64)


def test_reliability_gating_keeps_rgb_safe_when_geo_cross_unreliable() -> None:
    records = []
    for idx, label in enumerate([0, 0, 1, 1]):
        records.append(
            {
                "category": "toy",
                "k_shot": 1,
                "repeat_idx": 0,
                "defect_type": "good" if label == 0 else "defect",
                "sample_id": str(idx),
                "image_label": label,
                "npz_path": "",
                "valid_ratio": 1.0,
                "rgb_mean": float(idx),
                "geo_mean": float(10 - idx),
                "cross_mean": float(5 - idx),
                "rgb_valid_top5": float(idx),
                "geo_valid_top5": float(10 - idx),
                "cross_valid_top5": float(5 - idx),
                "rgb_top5_compactness": 1.0,
                "geo_top5_compactness": 0.01,
                "cross_top5_compactness": 0.01,
                "rgb_weight_mean": 1.0,
                "geo_weight_mean": 0.1,
                "cross_weight_mean": 0.1,
            }
        )
    args = argparse.Namespace(
        gate_min_valid_ratio=0.6,
        gate_min_branch_reliability=0.85,
        gate_min_compactness=0.2,
        gate_min_z=0.5,
        gate_max_normal_cv=2.5,
        gate_geo_weight=0.25,
        gate_cross_weight=0.35,
    )

    _, sample_rows = compute_fusion_metrics(records, args)

    for row in sample_rows:
        assert row["geo_gate"] == 0.0
        assert row["cross_gate"] == 0.0
        assert row["reliability_gated"] == row["rgb_only"]
