from __future__ import annotations

import numpy as np

from experiments.run_cross_relation_decoupling_workflow3 import (
    cosine_to_position_mean,
    l2_to_position_mean,
    parse_args,
    relation_pool,
    soft_component_refine,
)


def test_workflow3_cli_parses_relation_dim() -> None:
    args = parse_args(["--output_dir", "outputs/w3", "--relation_dim", "16", "--k_shots", "1", "4"])

    assert args.relation_dim == 16
    assert args.k_shots == [1, 4]


def test_relation_pool_mean_uses_neighbors() -> None:
    features = np.arange(16, dtype=np.float32).reshape(4, 4)

    pooled = relation_pool(features, grid=2, radius=1, mode="mean")

    assert pooled.shape == features.shape
    assert np.allclose(pooled[0], features.mean(axis=0))


def test_relation_distances_are_zero_for_matching_position_mean() -> None:
    support = np.ones((2, 4, 3), dtype=np.float32)
    query = np.ones((4, 3), dtype=np.float32)

    assert np.allclose(l2_to_position_mean(support, query), 0.0)
    assert np.allclose(cosine_to_position_mean(support, query), 0.0, atol=1e-6)


def test_soft_component_refine_keeps_shape_and_finite_values() -> None:
    values = np.zeros((8, 8), dtype=np.float32)
    values[4, 4] = 10.0
    valid = np.ones((8, 8), dtype=bool)

    refined = soft_component_refine(values, valid)

    assert refined.shape == values.shape
    assert np.isfinite(refined).all()
