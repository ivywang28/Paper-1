from __future__ import annotations

import numpy as np

from experiments.run_targeted_geo_reconstruction import (
    bootstrap_stability,
    build_geo_variants,
    support_like_normalize,
)


def minimal_maps(depth: np.ndarray, geo: np.ndarray) -> dict[str, np.ndarray]:
    valid = np.ones(depth.shape, dtype=bool)
    return {
        "R_rgb": geo * 0.5,
        "R_geo": geo.astype(np.float32),
        "R_cross": geo * 0.25,
        "R_geo_raw": geo.astype(np.float32),
        "gt_mask": np.zeros(depth.shape, dtype=np.uint8),
        "valid_mask": valid,
        "rgb_image": np.zeros((*depth.shape, 3), dtype=np.uint8),
        "xyz_vis": depth.astype(np.float32),
        "W_geo": np.ones(depth.shape, dtype=np.float32),
        "W_cross": np.ones(depth.shape, dtype=np.float32),
        "curvature_map": np.zeros(depth.shape, dtype=np.float32),
        "boundary_distance_map": np.ones(depth.shape, dtype=np.float32),
        "point_sparsity_map": np.zeros(depth.shape, dtype=np.float32),
        "texture_complexity_map": np.zeros(depth.shape, dtype=np.float32),
    }


def test_multiscale_surface_geo_responds_to_depth_bump() -> None:
    depth = np.zeros((16, 16), dtype=np.float32)
    depth[7:10, 7:10] = 1.0
    geo = np.zeros_like(depth)
    maps = minimal_maps(depth, geo)

    variants = build_geo_variants(maps)

    assert variants["multiscale_surface_geo"][8, 8] > variants["multiscale_surface_geo"][0, 0]


def test_support_like_normalize_highlights_sparse_hotspot() -> None:
    values = np.ones((8, 8), dtype=np.float32)
    values[4, 4] = 8.0
    out = support_like_normalize(values, np.ones_like(values, dtype=bool))

    assert out[4, 4] > out.mean()
    assert out[0, 0] == 0.0


def test_bootstrap_stability_reports_positive_paired_delta() -> None:
    rows = []
    for idx in range(5):
        rows.append({"scope": "run", "category": "toy", "k_shot": 1, "repeat_idx": idx, "method": "rgb_only", "image_auroc": 0.5})
        rows.append(
            {
                "scope": "run",
                "category": "toy",
                "k_shot": 1,
                "repeat_idx": idx,
                "method": "baseline_geo_gating",
                "image_auroc": 0.6,
            }
        )

    out = bootstrap_stability(rows, bootstrap_iters=100, seed=0)

    assert out[0]["paired_delta_mean"] > 0
    assert out[0]["ci95_low"] > 0
