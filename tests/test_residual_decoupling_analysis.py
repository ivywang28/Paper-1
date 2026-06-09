from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from experiments.analyze_residual_decoupling import (
    analyze_manifest_heatmaps,
    evaluate_complementary_candidates,
    linear_predict_r2,
    safe_corr,
    topk_overlap,
)
from experiments.run_residual_perturbation_probe import (
    apply_geo_perturbation,
    apply_rgb_perturbation,
    local_box,
    summarize_perturbation_rows,
)

def test_safe_corr_detects_related_and_constant_maps() -> None:
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = a * 2.0 + 1.0
    valid = np.ones_like(a, dtype=bool)

    assert safe_corr(a, b, valid) > 0.99
    assert np.isnan(safe_corr(a, np.ones_like(a), valid))


def test_topk_overlap_uses_high_response_regions() -> None:
    a = np.array([[0.1, 0.2], [0.9, 0.8]], dtype=np.float32)
    b = np.array([[0.0, 0.7], [1.0, 0.1]], dtype=np.float32)
    valid = np.ones_like(a, dtype=bool)

    assert topk_overlap(a, b, valid, topk_ratio=0.5) == 0.5


def test_linear_predict_r2_identifies_redundant_cross_residual() -> None:
    rgb = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    geo = np.array([[1.0, 0.0], [1.0, 2.0]], dtype=np.float32)
    cross = 2.0 * rgb + 3.0 * geo + 0.5
    valid = np.ones_like(rgb, dtype=bool)

    assert linear_predict_r2(cross, [rgb, geo], valid) > 0.99


def test_analyze_manifest_heatmaps_reads_minimal_npz(tmp_path: Path) -> None:
    npz_path = tmp_path / "sample.npz"
    rgb = np.array([[0.1, 0.2], [0.9, 0.8]], dtype=np.float32)
    geo = np.array([[0.2, 0.8], [0.1, 0.7]], dtype=np.float32)
    cross = np.array([[0.1, 0.9], [0.2, 0.8]], dtype=np.float32)
    gt = np.array([[0, 1], [0, 1]], dtype=np.uint8)
    valid = np.ones_like(gt, dtype=bool)
    np.savez_compressed(
        npz_path,
        R_rgb=rgb,
        R_geo=geo,
        R_cross=cross,
        gt_mask=gt,
        valid_mask=valid,
        rgb_image=np.zeros((4, 4, 3), dtype=np.uint8),
        xyz_vis=np.zeros((4, 4), dtype=np.uint8),
    )
    manifest = tmp_path / "residual_samples.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["dataset", "category", "k_shot", "repeat_idx", "seed", "defect_type", "sample_id", "image_label", "npz_path"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset": "toy",
                "category": "toy_cat",
                "k_shot": "1",
                "repeat_idx": "0",
                "seed": "0",
                "defect_type": "scratch",
                "sample_id": "000",
                "image_label": "1",
                "npz_path": str(npz_path),
            }
        )

    heatmap_rows, cross_rows = analyze_manifest_heatmaps(manifest, tmp_path, topk_ratio=0.5, max_samples=None)

    assert len(heatmap_rows) == 1
    assert len(cross_rows) == 1
    assert heatmap_rows[0]["rgb_geo_topk_overlap"] >= 0.0
    assert np.isfinite(cross_rows[0]["cross_linear_r2_from_rgb_geo"])



def test_rgb_and_geo_perturbations_modify_expected_modalities() -> None:
    rng = np.random.default_rng(0)
    rgb = np.zeros((16, 16, 3), dtype=np.uint8) + 100
    xyz = np.zeros((16, 16, 3), dtype=np.float32)
    xyz[..., 0] = np.arange(16)[None, :]
    xyz[..., 1] = np.arange(16)[:, None]
    xyz[..., 2] = 10.0
    box = local_box(16, 16, 0.25)

    rgb_changed = apply_rgb_perturbation(rgb, "rgb_color_shift", box, rng)
    geo_changed = apply_geo_perturbation(xyz, "geo_depth_bump", box, rng)

    assert not np.array_equal(rgb_changed, rgb)
    assert np.array_equal(xyz[..., :2], geo_changed[..., :2])
    assert not np.allclose(xyz[..., 2], geo_changed[..., 2])


def test_perturbation_summary_marks_expected_winner() -> None:
    rows = []
    for branch, inc in {"rgb": 3.0, "geo": 0.5, "cross": 1.0}.items():
        rows.append(
            {
                "perturbation_family": "rgb_only",
                "perturbation_type": "rgb_color_shift",
                "expected_branch": "rgb",
                "branch": branch,
                "score_increase": inc,
                "z_score_increase": inc,
            }
        )

    summary = summarize_perturbation_rows(rows)
    family = [row for row in summary if row["scope"] == "family"][0]

    assert family["winning_branch"] == "rgb"
    assert family["matches_expected"] == 1


def test_gt_aware_complementarity_accepts_cross_true_positive(tmp_path: Path) -> None:
    npz_path = tmp_path / "candidate.npz"
    rgb = np.array([[0.9, 0.8], [0.1, 0.0]], dtype=np.float32)
    geo = np.array([[0.1, 0.2], [0.1, 0.0]], dtype=np.float32)
    cross = np.array([[0.0, 0.1], [0.8, 0.9]], dtype=np.float32)
    gt = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    valid = np.ones_like(gt, dtype=bool)
    np.savez_compressed(npz_path, R_rgb=rgb, R_geo=geo, R_cross=cross, gt_mask=gt, valid_mask=valid)
    candidates = [
        {
            "case_type": "rgb_low_cross_high",
            "category": "toy",
            "k_shot": 1,
            "repeat_idx": 0,
            "defect_type": "scratch",
            "sample_id": "000",
            "margin": 1.0,
            "npz_path": str(npz_path),
        }
    ]

    rows, summary = evaluate_complementary_candidates(candidates, tmp_path, topk_ratio=0.5)

    assert rows[0]["target_branch"] == "cross"
    assert rows[0]["target_true_positive"] == 1
    assert any(row["category"] == "OVERALL" and row["target_branch"] == "cross" for row in summary)

