from __future__ import annotations

import numpy as np

from experiments.stronger_decoupled_residuals import (
    component_filter,
    linear_r2,
    relation_features,
    safe_corr,
    tiny_kcentroids,
)


def test_component_filter_suppresses_isolated_top_response() -> None:
    values = np.zeros((8, 8), dtype=np.float32)
    values[1, 1] = 10.0
    values[5, 5] = 9.0
    values[5, 6] = 8.0
    valid = np.ones_like(values, dtype=bool)

    out = component_filter(values, valid, topk_ratio=3 / 64, min_area=2)

    assert out[1, 1] < values[1, 1]
    assert out[5, 5] == values[5, 5]


def test_linear_r2_identifies_substitutable_cross_map() -> None:
    rgb = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    geo = np.array([[1.0, 0.0], [1.0, 2.0]], dtype=np.float32)
    cross = 2.0 * rgb - geo
    valid = np.ones_like(rgb, dtype=bool)

    assert linear_r2(cross, [rgb, geo], valid) > 0.99


def test_relation_features_include_difference_product_and_cosine() -> None:
    rgb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    geo = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    basis = np.eye(2, dtype=np.float32)
    stats = np.concatenate([np.zeros((1, 2), dtype=np.float32), np.ones((1, 2), dtype=np.float32)], axis=0)

    rel = relation_features(rgb, geo, basis, basis, stats, stats)

    assert rel.shape == (2, 5)
    assert rel[0, -1] > rel[1, -1]


def test_tiny_kcentroids_returns_requested_small_set() -> None:
    values = np.arange(12, dtype=np.float32).reshape(6, 2)

    centroids = tiny_kcentroids(values, k=3)

    assert centroids.shape == (3, 2)
    assert np.isfinite(centroids).all()


def test_safe_corr_supports_spearman() -> None:
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = a**2
    valid = np.ones_like(a, dtype=bool)

    assert safe_corr(a, b, valid, spearman=True) > 0.99
