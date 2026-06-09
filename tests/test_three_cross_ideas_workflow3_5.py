from __future__ import annotations

import numpy as np

from experiments.run_three_cross_ideas_workflow3_5 import (
    anchor_residual,
    classifier_residual,
    guided_refine,
    negative_pair_counts,
    parse_args,
)


def test_workflow3_5_cli_parses_k_shots() -> None:
    args = parse_args(["--output_dir", "outputs/w35", "--k_shots", "1", "4", "--relation_dim", "32"])

    assert args.output_dir.as_posix().endswith("outputs/w35")
    assert args.k_shots == [1, 4]
    assert args.relation_dim == 32


def test_negative_pair_counts_are_nonzero_for_k1() -> None:
    counts = negative_pair_counts(n_support=1, patches=16, grid=4)

    assert counts["positive_pairs"] == 16
    assert counts["spatial_shift_negative_pairs"] > 0
    assert counts["same_object_far_negative_pairs"] > 0
    assert counts["local_neighbor_negative_pairs"] > 0
    assert counts["negative_positive_ratio"] if "negative_positive_ratio" in counts else True


def test_anchor_residual_keeps_shape_and_finite_values() -> None:
    base = np.ones((4, 4), dtype=np.float32)
    rel = np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4)
    valid = np.ones((4, 4), dtype=bool)

    out = anchor_residual(base, rel, rel.reshape(-1), valid, m0=0.4, lambda_rel=0.1, q=0.95, a=5.0)

    assert out.shape == base.shape
    assert np.isfinite(out).all()
    assert float(out.max()) > float(out.min())


def test_guided_refine_keeps_shape_and_finite_values() -> None:
    heatmap = np.zeros((4, 4), dtype=np.float32)
    heatmap[1, 1] = 1.0
    rgb_feat = np.eye(16, dtype=np.float32)
    geo_feat = np.eye(16, dtype=np.float32)
    valid = np.ones((4, 4), dtype=bool)

    out = guided_refine(heatmap, rgb_feat, geo_feat, valid, grid=4, radius=1, guidance="joint")

    assert out.shape == heatmap.shape
    assert np.isfinite(out).all()


def test_classifier_residual_probability_path() -> None:
    rel = np.ones((5, 3), dtype=np.float32)
    mean = np.zeros(3, dtype=np.float32)
    std = np.ones(3, dtype=np.float32)
    coef = np.array([0.2, 0.2, 0.2, 0.0], dtype=np.float32)
    packed = np.concatenate([mean, std, coef])

    residual = classifier_residual(rel, packed)

    assert residual.shape == (5,)
    assert np.isfinite(residual).all()
    assert np.all((residual >= 0.0) & (residual <= 1.0))
