from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from experiments.run_residual_disentanglement import (
    assign_state_bins,
    compute_aupro,
    extract_enhanced_geometry_features,
    fit_cross_modal_projection,
    parse_args,
    query_grouped_memory,
    query_state_memory,
    state_normalize_residual,
    squash_distance,
    texture_complexity_from_rgb,
)
from experiments.analyze_residual_failure_modes import analyze_samples
from experiments.residual_adapters import (
    ResidualDeviationAdapter,
    dinov2_multilayer_cache_model_name,
    extract_surface_geometry_adapter_features,
    resolve_dino_hidden_state_layers,
    select_dino_patch_tokens,
)


def test_aupro_rewards_perfect_region_prediction() -> None:
    gt = np.zeros((1, 4, 4), dtype=np.uint8)
    gt[0, 1:3, 1:3] = 1
    perfect = gt.astype(np.float32)
    weak = np.zeros_like(perfect)
    valid = np.ones_like(gt, dtype=bool)

    assert compute_aupro(gt, perfect, valid) > compute_aupro(gt, weak, valid)


def test_state_memory_prefers_matching_bins() -> None:
    ref = np.array([[0.0], [10.0]], dtype=np.float32)
    query = np.array([[9.0]], dtype=np.float32)
    ref_bins = np.array([[0], [2]], dtype=np.int64)
    query_bins = np.array([[2]], dtype=np.int64)

    dist = query_state_memory(
        ref,
        query,
        ref_bins,
        query_bins,
        neighbor_radius=0,
        min_bin_patches=1,
        distance_device="numpy",
        distance_batch_size=16,
    )

    assert np.allclose(dist, np.array([1.0], dtype=np.float32))


def test_cross_projection_returns_one_residual_per_patch() -> None:
    rng = np.random.default_rng(0)
    ref_rgb = rng.normal(size=(8, 5)).astype(np.float32)
    ref_geo = rng.normal(size=(8, 3)).astype(np.float32)
    query_rgb = rng.normal(size=(4, 5)).astype(np.float32)
    query_geo = rng.normal(size=(4, 3)).astype(np.float32)

    projection = fit_cross_modal_projection(ref_rgb, ref_geo, output_dim=2)
    residual = projection.direct_residual(query_rgb, query_geo)

    assert residual.shape == (4,)
    assert np.isfinite(residual).all()


def test_assign_state_bins_marks_nonfinite_values() -> None:
    states = {
        "texture_complexity": np.array([0.2, 0.8, 0.3], dtype=np.float32),
        "curvature": np.array([0.1, 0.5, np.nan], dtype=np.float32),
        "boundary_distance": np.array([0.2, 0.6, 0.8], dtype=np.float32),
        "point_sparsity": np.array([0.0, 0.5, 1.0], dtype=np.float32),
    }

    bins, edges = assign_state_bins(states, num_bins=2)

    assert bins.shape == (3, 4)
    assert bins[2, 1] == -1
    assert set(edges) == {"texture_complexity", "curvature", "boundary_distance", "point_sparsity"}


def test_squash_distance_accepts_patchwise_scale() -> None:
    values = np.array([1.0, 2.0], dtype=np.float32)
    scale = np.array([1.0, 2.0], dtype=np.float32)

    out = squash_distance(values, scale)

    assert np.allclose(out, np.array([0.5, 0.5], dtype=np.float32))


def test_state_normalize_residual_uses_local_normal_variation() -> None:
    support_values = np.array([0.1, 0.2, 8.0, 12.0], dtype=np.float32)
    query_values = np.array([2.0, 10.0], dtype=np.float32)
    support_bins = np.array([[0], [0], [1], [1]], dtype=np.int64)
    query_bins = np.array([[0], [1]], dtype=np.int64)

    out = state_normalize_residual(
        query_values,
        support_values,
        support_bins,
        query_bins,
        neighbor_radius=0,
        min_bin_patches=2,
    )

    assert out[0] > out[1]


def test_grouped_memory_prefers_texture_prototype_group() -> None:
    ref = np.array([[0.0], [10.0]], dtype=np.float32)
    query = np.array([[9.0]], dtype=np.float32)
    dist = query_grouped_memory(
        ref,
        query,
        ref_groups=np.array([0, 1], dtype=np.int64),
        query_groups=np.array([1], dtype=np.int64),
        min_group_patches=1,
        distance_device="numpy",
        distance_batch_size=16,
    )

    assert np.allclose(dist, np.array([1.0], dtype=np.float32))


def test_texture_complexity_is_higher_for_checkerboard_than_flat() -> None:
    flat = np.zeros((8, 8, 3), dtype=np.uint8) + 128
    checker = np.indices((8, 8)).sum(axis=0) % 2
    checker = np.repeat((checker * 255).astype(np.uint8)[..., None], 3, axis=2)

    flat_state = texture_complexity_from_rgb(flat, grid=2)
    checker_state = texture_complexity_from_rgb(checker, grid=2)

    assert checker_state["texture_complexity"].mean() > flat_state["texture_complexity"].mean()


def test_enhanced_geometry_features_respond_to_nonplanar_patch() -> None:
    yy, xx = np.indices((8, 8))
    xyz = np.stack([xx, yy, np.zeros_like(xx)], axis=-1).astype(np.float32)
    planar = extract_enhanced_geometry_features(xyz, grid=2)
    bumped = xyz.copy()
    bumped[2:6, 2:6, 2] = 3.0
    nonplanar = extract_enhanced_geometry_features(bumped, grid=2)

    assert planar.shape == nonplanar.shape
    assert np.isfinite(nonplanar).all()
    assert nonplanar[:, -2].mean() > planar[:, -2].mean()


def test_surface_geometry_adapter_features_emphasize_bump() -> None:
    yy, xx = np.indices((12, 12))
    xyz = np.stack([xx, yy, np.zeros_like(xx)], axis=-1).astype(np.float32)
    planar = extract_surface_geometry_adapter_features(xyz, grid=3)
    bumped = xyz.copy()
    bumped[4:8, 4:8, 2] = 2.5
    nonplanar = extract_surface_geometry_adapter_features(bumped, grid=3)

    assert planar.shape == nonplanar.shape
    assert np.isfinite(nonplanar).all()
    assert nonplanar[:, -3].mean() > planar[:, -3].mean()


def test_residual_deviation_adapter_downweights_unstable_state() -> None:
    support_residuals = np.array([0.1, 0.12, 4.0, 10.0], dtype=np.float32)
    support_bins = np.array([[0], [0], [1], [1]], dtype=np.int64)
    query_residuals = np.array([1.0, 7.0], dtype=np.float32)
    query_bins = np.array([[0], [1]], dtype=np.int64)

    adapter = ResidualDeviationAdapter.fit(
        support_residuals,
        support_bins,
        neighbor_radius=0,
        min_bin_patches=2,
    )
    adjusted, reliability = adapter.transform(query_residuals, query_bins)

    assert adjusted.shape == query_residuals.shape
    assert reliability[1] < reliability[0]
    assert adjusted[0] > adjusted[1]


def test_dinov3_rgb_feature_args_parse_without_changing_default() -> None:
    default_args = parse_args([])
    dinov3_args = parse_args(["--rgb_feature", "dinov3", "--dinov3_model", "facebook/dinov3-vitb16-pretrain-lvd1689m"])

    assert default_args.rgb_feature == "handcrafted"
    assert dinov3_args.rgb_feature == "dinov3"
    assert "dinov3" in dinov3_args.dinov3_model


def test_dinov2_multilayer_args_parse_without_changing_default() -> None:
    default_args = parse_args([])
    multilayer_args = parse_args(
        [
            "--rgb_feature",
            "dinov2",
            "--dinov2_layers",
            "6",
            "9",
            "12",
            "--dinov2_layer_fusion",
            "concat",
        ]
    )

    assert default_args.dinov2_layers is None
    assert multilayer_args.rgb_feature == "dinov2"
    assert multilayer_args.dinov2_layers == [6, 9, 12]
    assert multilayer_args.dinov2_layer_fusion == "concat"


def test_dinov2_multilayer_layer_validation_and_cache_key() -> None:
    assert resolve_dino_hidden_state_layers([6, 9, 12], hidden_state_count=13) == [6, 9, 12]

    key = dinov2_multilayer_cache_model_name("facebook/dinov2-small", [6, 9, 12], "concat")

    assert "layers=6-9-12" in key
    assert "fusion=concat" in key


def test_dinov3_patch_token_selection_drops_register_tokens() -> None:
    sequence = np.arange(201 * 3, dtype=np.float32).reshape(1, 201, 3)

    patches = select_dino_patch_tokens(sequence, expected_patch_tokens=196)

    assert patches.shape == (1, 196, 3)
    assert np.allclose(patches[:, 0], sequence[:, 5])
    assert np.allclose(patches[:, -1], sequence[:, -1])


def test_analyze_samples_reads_residual_npz(tmp_path: Path) -> None:
    sample_path = tmp_path / "sample.npz"
    residual = np.array([[0.0, 0.4], [0.2, 0.6]], dtype=np.float32)
    gt = np.array([[0, 1], [0, 0]], dtype=np.uint8)
    valid = np.ones_like(gt, dtype=bool)
    np.savez_compressed(
        sample_path,
        R_rgb=residual,
        R_geo=residual + 0.1,
        R_cross=residual + 0.2,
        gt_mask=gt,
        valid_mask=valid,
        curvature_map=residual,
        boundary_distance_map=1.0 - residual,
        point_sparsity_map=residual * 0.5,
        texture_complexity_map=residual + 0.3,
    )
    manifest_path = tmp_path / "residual_samples.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["category", "k_shot", "repeat_idx", "seed", "defect_type", "image_label", "npz_path"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "category": "toy",
                "k_shot": "1",
                "repeat_idx": "0",
                "seed": "0",
                "defect_type": "scratch",
                "image_label": "1",
                "npz_path": str(sample_path),
            }
        )

    rows = analyze_samples([manifest_path])

    assert any(row["analysis_type"] == "residual_distribution" for row in rows)
    assert any(row["analysis_type"] == "defect_response" for row in rows)
    assert any(row["analysis_type"] == "state_relation" for row in rows)
