from __future__ import annotations

import numpy as np

from experiments.run_geo_targeted_reconstruction_workflow2 import (
    COMPONENTS,
    build_surface_components,
    local_plane_residual,
    parse_args,
    soft_valid_confidence,
)


def minimal_maps() -> dict[str, np.ndarray]:
    shape = (8, 8)
    depth = np.zeros(shape, dtype=np.float32)
    depth[3:5, 3:5] = 1.0
    geo = np.zeros(shape, dtype=np.float32)
    valid = np.ones(shape, dtype=bool)
    return {
        "R_geo": geo,
        "R_geo_raw": geo,
        "gt_mask": np.zeros(shape, dtype=np.uint8),
        "valid_mask": valid,
        "rgb_image": np.zeros((*shape, 3), dtype=np.uint8),
        "xyz_vis": depth,
        "curvature_map": np.zeros(shape, dtype=np.float32),
        "boundary_distance_map": np.ones(shape, dtype=np.float32),
        "point_sparsity_map": np.zeros(shape, dtype=np.float32),
    }


def test_workflow2_cli_parses_weight_caps() -> None:
    args = parse_args(["--output_dir", "outputs/w2", "--w_min", "0.2", "--w_max", "1.1", "--k_shots", "1", "4"])

    assert args.k_shots == [1, 4]
    assert args.w_min == 0.2
    assert args.w_max == 1.1


def test_local_plane_residual_responds_to_depth_bump() -> None:
    depth = np.zeros((8, 8), dtype=np.float32)
    depth[4, 4] = 1.0

    residual = local_plane_residual(depth, 3)

    assert residual[4, 4] > residual[0, 0]


def test_surface_components_include_requested_geo_terms() -> None:
    components = build_surface_components(minimal_maps())

    assert tuple(components) == COMPONENTS
    assert components["C2_local_plane_residual"][4, 4] > components["C2_local_plane_residual"][0, 0]
    assert np.isfinite(np.stack(list(components.values()))).all()


def test_soft_valid_confidence_is_bounded_and_penalizes_sparse_boundary() -> None:
    maps = minimal_maps()
    maps["boundary_distance_map"][0, 0] = 0.0
    maps["point_sparsity_map"][0, 0] = 1.0

    confidence = soft_valid_confidence(maps)

    assert confidence.min() >= 0.30
    assert confidence.max() <= 1.0
    assert confidence[0, 0] < confidence[4, 4]
