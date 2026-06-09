import numpy as np

from experiments.enhanced_decoupled_residual_evidence import (
    parse_args,
    parse_layer_input_dirs,
    patch_neighbors,
    position_memory_distance_radius,
    support_calibrate,
    weak_decorrelate_cross,
)


def test_enhanced_cli_parses_single_and_multi_dirs() -> None:
    args = parse_args(
        [
            "--single_input_dir",
            "outputs/single",
            "--multi_input_dir",
            "outputs/multi",
            "--output_dir",
            "outputs/enhanced",
            "--k_shots",
            "1",
            "4",
            "--position_radius",
            "2",
        ]
    )

    assert args.k_shots == [1, 4]
    assert args.position_radius == 2
    assert str(args.multi_input_dir).endswith("multi")


def test_patch_neighbors_keeps_center_window_inside_grid() -> None:
    neighbors = patch_neighbors(pos=5, grid=4, radius=1)

    assert set(neighbors) == {0, 1, 2, 4, 5, 6, 8, 9, 10}


def test_position_memory_distance_radius_uses_neighbor_window() -> None:
    support = np.array([[[0.0], [10.0], [20.0], [30.0]]], dtype=np.float32)
    query = np.array([[9.0], [9.0], [9.0], [9.0]], dtype=np.float32)

    same_position = position_memory_distance_radius(support, query, grid=2, radius=0, mode="memory", centroid_k=1)
    neighbor_window = position_memory_distance_radius(support, query, grid=2, radius=1, mode="memory", centroid_k=1)

    assert same_position.reshape(-1)[0] == 9.0
    assert neighbor_window.reshape(-1)[0] == 1.0


def test_support_calibrate_uses_support_tail_without_gt() -> None:
    support = np.array([0.0, 0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    values = np.array([0.1, 1.0], dtype=np.float32)

    calibrated = support_calibrate(values, support, mode="mad")

    assert calibrated[1] > calibrated[0]
    assert np.isfinite(calibrated).all()


def test_parse_layer_input_dirs_accepts_named_paths() -> None:
    parsed = parse_layer_input_dirs(["layer6=outputs/l6", "layer9=outputs/l9"])

    assert set(parsed) == {"layer6", "layer9"}
    assert str(parsed["layer6"]).endswith("l6")


def test_weak_decorrelate_cross_keeps_shape_and_finite_values() -> None:
    yy, xx = np.indices((4, 4))
    rgb = yy.astype(np.float32)
    geo = xx.astype(np.float32)
    cross = (rgb + geo + 0.1).astype(np.float32)
    valid = np.ones((4, 4), dtype=bool)

    out = weak_decorrelate_cross(cross, rgb, geo, valid, beta=0.1)

    assert out.shape == cross.shape
    assert np.isfinite(out).all()
