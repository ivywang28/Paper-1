from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics.patch_topk_precision import patch_topk_fixed, patch_topk_overlap_precision
from metrics.topk_precision import pixel_top5_by_strategy
from modules.heatmap_upsampling import upsample_heatmap
from modules.patch_to_pixel_mapper import (
    build_patch_mapping,
    build_spatial_transform_record,
    geo_observable_mask_from_mapping,
    gt_geo_observable_ratio,
)
from workflows.workflow4_1_alignment_audit import run_alignment_audit_synthetic_smoke


def test_patch_to_pixel_mapping_records_boxes_and_overlap() -> None:
    gt = np.zeros((8, 8), dtype=np.uint8)
    gt[4:, 4:] = 1
    valid = np.ones((8, 8), dtype=bool)
    rows = build_patch_mapping((2, 2), (8, 8), gt, valid)

    assert len(rows) == 4
    last = rows[-1]
    assert last.patch_i == 1
    assert last.patch_j == 1
    assert (last.x1, last.y1, last.x2, last.y2) == (4, 4, 8, 8)
    assert last.center_inside_box
    assert last.gt_any_overlap
    assert last.gt_overlap_ratio == 1.0
    assert not rows[0].gt_any_overlap


def test_spatial_transform_and_geo_observable_mask_do_not_raw_mask_gt() -> None:
    gt = np.zeros((8, 8), dtype=np.uint8)
    gt[5:7, 5:7] = 1
    raw_valid = np.ones((8, 8), dtype=bool)
    raw_valid[5:7, 5:7] = False
    transform = build_spatial_transform_record(
        rgb_shape=(8, 8),
        xyz_shape=(8, 8),
        gt_shape=gt.shape,
        valid_shape=raw_valid.shape,
        model_input_shape=(8, 8),
        patch_grid=(2, 2),
        align_corners=False,
    )
    rows = build_patch_mapping((2, 2), (8, 8), gt, raw_valid, transform=transform)
    geo_mask = geo_observable_mask_from_mapping(rows, (8, 8), min_valid_ratio=0.0)

    assert transform.patch_grid_h == 2
    assert transform.scale_x == 4.0
    assert raw_valid[gt > 0].mean() == 0.0
    assert gt_geo_observable_ratio(gt, geo_mask) == 1.0
    assert geo_mask[gt > 0].all()


def test_heatmap_upsampling_strategies_share_same_patch_scores() -> None:
    scores = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    mapping = build_patch_mapping((2, 2), (4, 4))

    nearest = upsample_heatmap(scores, (4, 4), method="nearest", mapping=mapping)
    bilinear = upsample_heatmap(scores, (4, 4), method="bilinear", mapping=mapping)
    fill_mean = upsample_heatmap(scores, (4, 4), method="region_fill_mean", mapping=mapping)
    fill_max = upsample_heatmap(scores, (4, 4), method="region_fill_max", mapping=mapping)

    assert nearest.shape == (4, 4)
    assert bilinear.shape == (4, 4)
    assert np.allclose(nearest, fill_mean)
    assert np.allclose(fill_mean, fill_max)
    assert float(nearest[-1, -1]) == 4.0


def test_patch_topk_overlap_precision_uses_receptive_field_gt() -> None:
    scores = np.array([[0.1, 0.2], [0.3, 10.0]], dtype=np.float32)
    gt = np.zeros((8, 8), dtype=np.uint8)
    gt[5:7, 5:7] = 1
    rows = build_patch_mapping((2, 2), (8, 8), gt)

    assert patch_topk_overlap_precision(scores, rows, ratio=0.25, rule="any_overlap") == 1.0
    assert patch_topk_overlap_precision(scores, rows, ratio=0.25, rule="overlap_ratio_5") == 1.0
    assert patch_topk_fixed(scores, rows, k=1, rule="any_overlap") == 1.0


def test_pixel_top5_by_strategy_reports_geo_observable_region_fill() -> None:
    scores = np.array([[0.1, 0.2], [0.3, 10.0]], dtype=np.float32)
    gt = np.zeros((8, 8), dtype=np.uint8)
    gt[5:7, 5:7] = 1
    raw_valid = np.ones((8, 8), dtype=bool)
    raw_valid[5:7, 5:7] = False
    rows = build_patch_mapping((2, 2), (8, 8), gt, raw_valid)
    geo_mask = geo_observable_mask_from_mapping(rows, (8, 8), min_valid_ratio=0.0)

    metrics = pixel_top5_by_strategy(scores, gt, raw_valid, rows, ratio=0.25, geo_observable_mask=geo_mask)

    assert "pixel_top5_geo_observable_region_fill_max" in metrics
    assert metrics["pixel_top5_valid_masked_region_fill_max"] == 0.0
    assert metrics["pixel_top5_geo_observable_region_fill_max"] > 0.0


def test_alignment_audit_synthetic_smoke_writes_expected_outputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "alignment_audit"
    run_alignment_audit_synthetic_smoke(out_dir, grid=4)

    expected = [
        "workflow4_1_alignment_audit_summary.csv",
        "workflow4_1_alignment_audit_category_metrics.csv",
        "workflow4_1_alignment_audit_sample_metrics.csv",
        "workflow4_1_alignment_audit_patch_mapping.csv",
        "workflow4_1_alignment_audit_topk_comparison.csv",
        "workflow4_1_alignment_audit_discrepancy_cases.csv",
        "workflow4_1_alignment_audit_visualizations.csv",
    ]
    for name in expected:
        path = out_dir / name
        assert path.exists(), name
        rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
        assert rows, name
    topk = list(csv.DictReader((out_dir / "workflow4_1_alignment_audit_topk_comparison.csv").open(newline="", encoding="utf-8")))
    assert "pixel_top5_geo_observable_region_fill_max" in topk[0]
    assert "GT_geo_observable_ratio" in topk[0]
    assert (out_dir / "workflow4_1_alignment_audit_report.md").exists()
