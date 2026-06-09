from __future__ import annotations

import numpy as np

from experiments.run_geo_regression_diagnostic import (
    GEO_VARIANTS,
    build_regression_variants,
    high_response_area,
    parse_args,
)


def minimal_maps() -> dict[str, np.ndarray]:
    shape = (8, 8)
    depth = np.zeros(shape, dtype=np.float32)
    depth[3:5, 3:5] = 1.0
    geo = np.zeros(shape, dtype=np.float32)
    geo[4, 4] = 5.0
    return {
        "R_rgb": geo,
        "R_geo": geo,
        "R_cross": geo,
        "R_geo_raw": geo,
        "gt_mask": np.zeros(shape, dtype=np.uint8),
        "valid_mask": np.ones(shape, dtype=bool),
        "rgb_image": np.zeros((*shape, 3), dtype=np.uint8),
        "xyz_vis": depth,
        "W_geo": np.ones(shape, dtype=np.float32),
        "W_cross": np.ones(shape, dtype=np.float32),
        "curvature_map": np.zeros(shape, dtype=np.float32),
        "boundary_distance_map": np.ones(shape, dtype=np.float32),
        "point_sparsity_map": np.zeros(shape, dtype=np.float32),
        "texture_complexity_map": np.zeros(shape, dtype=np.float32),
    }


def test_geo_regression_cli_parses_k_shots() -> None:
    args = parse_args(["--single_input_dir", "outputs/single", "--output_dir", "outputs/diag", "--k_shots", "1", "4"])

    assert args.k_shots == [1, 4]
    assert str(args.output_dir).endswith("diag")


def test_build_regression_variants_returns_requested_g0_to_g7() -> None:
    variants, notes = build_regression_variants(minimal_maps(), enhanced_geo=None, stability=None)

    assert tuple(variants) == GEO_VARIANTS
    assert variants["G0_baseline_geo"].shape == (8, 8)
    assert "G4_current_without_support_stability" in notes
    assert np.isfinite(np.stack(list(variants.values()))).all()


def test_high_response_area_detects_hotspot() -> None:
    values = np.zeros((8, 8), dtype=np.float32)
    values[4, 4] = 10.0
    valid = np.ones((8, 8), dtype=bool)

    area = high_response_area(values, valid, z_threshold=1.0)

    assert area > 0.0
