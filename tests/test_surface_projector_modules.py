from __future__ import annotations

import numpy as np

from modules.correspondence_projector import CorrespondenceProjector, CorrespondenceProjectorConfig
from modules.cross_pair_sampler import sample_cross_pairs
from modules.cross_relation_memory import CrossRelationMemory
from modules.geo_surface_memory import GeoSurfaceMemory
from modules.local_surface_projector import LocalSurfaceProjector, LocalSurfaceProjectorConfig


def make_geo(n: int = 3, grid: int = 4, dim: int = 12) -> np.ndarray:
    rng = np.random.default_rng(7)
    geo = rng.normal(0, 0.1, size=(n, grid * grid, dim)).astype(np.float32)
    if dim > 8:
        geo[..., 8] = 0.1
    return geo


def test_local_surface_projector_outputs_tokens() -> None:
    geo = make_geo()
    valid = LocalSurfaceProjector.valid_from_geo_features(geo)
    model = LocalSurfaceProjector.fit(geo, valid, 4, LocalSurfaceProjectorConfig(token_dim=8, seed=3))
    z = model.transform(geo[0])
    assert z.shape == (16, 8)
    assert np.isfinite(z).all()
    assert "masked_reconstruction_mse" in model.diagnostics


def test_geo_surface_memory_scores_are_finite() -> None:
    geo = make_geo()
    valid = LocalSurfaceProjector.valid_from_geo_features(geo)
    model = LocalSurfaceProjector.fit(geo, valid, 4, LocalSurfaceProjectorConfig(token_dim=8, seed=3))
    support = model.transform(geo)
    memory = GeoSurfaceMemory.fit(support, valid, 4, mode="position", neighbor_radius=1)
    score = memory.score(support[0], valid[0])
    assert score.shape == (16,)
    assert np.isfinite(score).all()
    assert float(score.min()) >= 0.0


def test_cross_pair_sampler_has_positive_and_negative_pairs() -> None:
    rng = np.random.default_rng(5)
    rgb = rng.normal(size=(3, 16, 10)).astype(np.float32)
    geo = make_geo(n=3, grid=4, dim=8)
    valid = np.ones((3, 16), dtype=bool)
    pairs = sample_cross_pairs(rgb, geo, valid, 4, seed=0, max_pairs_per_type=50)
    assert pairs.rgb.shape[0] == pairs.geo.shape[0] == pairs.label.shape[0]
    assert pairs.counts.get("positive", 0) > 0
    assert int((pairs.label == 0).sum()) > 0


def test_correspondence_projector_and_memory_forward() -> None:
    rng = np.random.default_rng(9)
    rgb = rng.normal(size=(3, 16, 10)).astype(np.float32)
    geo = make_geo(n=3, grid=4, dim=8)
    valid = np.ones((3, 16), dtype=bool)
    pairs = sample_cross_pairs(rgb, geo, valid, 4, seed=0, max_pairs_per_type=80)
    projector = CorrespondenceProjector.fit(pairs, rgb, geo, 4, CorrespondenceProjectorConfig(relation_dim=6, seed=1))
    support_cross = np.stack([projector.transform(rgb[i], geo[i]) for i in range(3)])
    memory = CrossRelationMemory.fit(support_cross, valid, 4, neighbor_radius=1)
    score = memory.score(projector.transform(rgb[0], geo[0]), valid[0])
    assert score.shape == (16,)
    assert np.isfinite(score).all()
