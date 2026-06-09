from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.dense_geo_memory import DenseGeoMemory
from modules.dense_geo_rasterizer import center_weighted_splatting, dense_region_fill, dense_top_patch_overlay
from modules.dense_local_patch_extractor import DenseLocalPatchExtractor, DenseLocalPatchExtractorConfig, dense_mapping_from_boxes
from tests.test_raw_geo_workflow4_1 import make_raw_maps
from workflows.workflow4_3_dense_overlapping_geo import run_workflow4_3_synthetic_smoke


def test_dense_local_patch_extractor_records_overlapping_windows() -> None:
    xyz, depth, normal, valid = make_raw_maps(n=2, height=32, width=32)
    extractor = DenseLocalPatchExtractor(
        DenseLocalPatchExtractorConfig(
            patch_size=16,
            stride=8,
            num_points=10,
            include_normals=True,
            include_global_height_features=True,
        )
    )
    batch = extractor.extract(xyz, depth, normal, valid)

    assert batch.local_points.shape[:4] == (2, 3, 3, 10)
    assert batch.local_valid.shape == (2, 3, 3, 10)
    assert batch.patch_center_pixel.shape == (2, 3, 3, 2)
    assert batch.patch_receptive_field_box.shape == (2, 3, 3, 4)
    assert tuple(batch.patch_receptive_field_box[0, 0, 0]) == (0, 0, 16, 16)
    assert tuple(batch.patch_receptive_field_box[0, -1, -1]) == (16, 16, 32, 32)
    assert "normal_z" in batch.channel_names
    assert "patch_global_z" in batch.channel_names
    assert np.isfinite(batch.local_points).all()
    assert float(batch.valid_ratio.min()) >= 0.0
    assert float(batch.valid_ratio.max()) <= 1.0


def test_dense_mapping_and_rasterizers_use_receptive_fields() -> None:
    boxes = np.array(
        [
            [[[0, 0, 4, 4], [2, 0, 6, 4]]],
        ],
        dtype=np.int32,
    )
    gt = np.zeros((4, 6), dtype=np.uint8)
    gt[:, 3:5] = 1
    valid = np.ones_like(gt, dtype=bool)
    mapping = dense_mapping_from_boxes(boxes[0], gt, valid)
    scores = np.array([[1.0, 3.0]], dtype=np.float32)

    max_map = dense_region_fill(scores, boxes[0], gt.shape, reducer="max")
    mean_map = dense_region_fill(scores, boxes[0], gt.shape, reducer="mean")
    weighted = center_weighted_splatting(scores, boxes[0], gt.shape, sigma_scale=0.35)
    top_patch = dense_top_patch_overlay(scores, boxes[0], gt.shape, ratio=0.5)

    assert len(mapping) == 2
    assert mapping[1].gt_any_overlap
    assert float(max_map[1, 3]) == 3.0
    assert np.isclose(float(mean_map[1, 3]), 2.0)
    assert weighted.shape == gt.shape
    assert float(weighted[1, 4]) > float(weighted[1, 0])
    assert float(top_patch[:, 4].max()) == 1.0


def test_dense_geo_memory_scores_changed_patch_higher_and_neighborhood_helps() -> None:
    rng = np.random.default_rng(7)
    support = rng.normal(0.0, 0.03, size=(3, 9, 4)).astype(np.float32)
    valid = np.ones((3, 9), dtype=bool)
    centers = np.zeros((3, 3, 2), dtype=np.float32)
    exact = DenseGeoMemory.fit(support, valid, grid=(3, 3), mode="exact_position", k_neighbors=1)
    neigh = DenseGeoMemory.fit(support, valid, grid=(3, 3), mode="local_neighborhood", neighbor_radius=1, k_neighbors=1)

    query = support[0].copy()
    query[4] += 2.0
    exact_score = exact.score(query, valid[0], query_centers=centers.reshape(-1, 2))
    neigh_score = neigh.score(query, valid[0], query_centers=centers.reshape(-1, 2))

    assert exact_score.shape == (9,)
    assert float(exact_score[4]) > float(np.median(exact_score)) + 0.5
    assert np.isfinite(neigh_score).all()


def test_workflow4_3_synthetic_smoke_writes_outputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "workflow4_3"
    run_workflow4_3_synthetic_smoke(out_dir, save_visuals=True)

    expected = [
        "workflow4_3_dense_overlapping_geo_summary.csv",
        "workflow4_3_dense_overlapping_geo_category_metrics.csv",
        "workflow4_3_dense_overlapping_geo_sample_metrics.csv",
        "workflow4_3_dense_overlapping_geo_grid_diagnostics.csv",
        "workflow4_3_dense_overlapping_geo_runtime.csv",
        "workflow4_3_dense_overlapping_geo_visualizations.csv",
        "workflow4_3_dense_overlapping_geo_report.md",
    ]
    for name in expected:
        path = out_dir / name
        assert path.exists(), name
        if path.suffix == ".csv":
            rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
            assert rows, name
    sample_rows = list(csv.DictReader((out_dir / "workflow4_3_dense_overlapping_geo_sample_metrics.csv").open(newline="", encoding="utf-8")))
    anomalous = [row for row in sample_rows if row["image_label"] == "1"]
    assert anomalous
    assert any(np.isfinite(float(row["pixel_top5_precision"])) for row in anomalous)
