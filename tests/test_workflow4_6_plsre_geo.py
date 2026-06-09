from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def make_surface_batch(n: int = 2, size: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, size), np.linspace(-1.0, 1.0, size), indexing="ij")
    xyz, depth, normal, valid = [], [], [], []
    for idx in range(n):
        z = 0.1 * xx + 0.05 * yy + idx * 0.01
        xyz.append(np.stack([xx, yy, z], axis=-1).astype(np.float32))
        depth.append(z[..., None].astype(np.float32))
        nrm = np.zeros((size, size, 3), dtype=np.float32)
        nrm[..., 2] = 1.0
        normal.append(nrm)
        valid.append(np.ones((size, size, 1), dtype=bool))
    return np.stack(xyz), np.stack(depth), np.stack(normal), np.stack(valid)


def test_raw_local_point_extractor_outputs_plsre_channels() -> None:
    from modules.raw_local_point_extractor import RawLocalPointExtractor, RawLocalPointExtractorConfig

    xyz, depth, normal, valid = make_surface_batch(n=1)
    extractor = RawLocalPointExtractor(
        RawLocalPointExtractorConfig(
            patch_grid=(4, 4),
            num_points=32,
            sampling="knn",
            include_normals=True,
            include_plane_residual=True,
            include_global_height_features=True,
            include_raw_relative_xyz=True,
        )
    )
    batch = extractor.extract(xyz, depth, normal, valid)

    assert batch.local_points.shape[:4] == (1, 4, 4, 32)
    assert batch.local_valid.shape == (1, 4, 4, 32)
    assert batch.patch_center_xyz.shape == (1, 4, 4, 3)
    assert batch.local_scale.shape == (1, 4, 4, 1)
    assert "raw_rel_x" in batch.channel_names
    assert "rel_x" in batch.channel_names
    assert "plane_residual" in batch.channel_names
    assert np.all(batch.valid_ratio <= 1.0)


def test_local_surface_encoder_variants_return_tokens_and_point_features() -> None:
    from modules.local_surface_encoder import LocalSurfaceEncoder, LocalSurfaceEncoderConfig
    from modules.raw_local_point_extractor import RawLocalPointExtractor, RawLocalPointExtractorConfig

    xyz, depth, normal, valid = make_surface_batch(n=3)
    batch = RawLocalPointExtractor(
        RawLocalPointExtractorConfig(patch_grid=(4, 4), num_points=16, include_normals=True, include_plane_residual=True)
    ).extract(xyz, depth, normal, valid)

    for arch in ("pointnet", "edgeconv", "tiny_point_transformer"):
        encoder = LocalSurfaceEncoder.fit(batch.local_points, batch.local_valid, LocalSurfaceEncoderConfig(architecture=arch, token_dim=8))
        encoded = encoder.transform(batch.local_points, batch.local_valid, return_point_features=True)
        assert encoded.z_geo.shape == (3, 4, 4, 8)
        assert encoded.point_features.shape[:4] == (3, 4, 4, 16)
        assert np.isfinite(encoded.z_geo).all()


def test_peak_aware_memory_and_redistribution_focus_pixel_peak() -> None:
    from modules.geo_peak_redistribution import peak_aware_redistribution
    from modules.peak_aware_geo_memory import PeakAwareGeoMemory

    support = np.zeros((3, 4, 4, 6), dtype=np.float32)
    support_valid = np.ones((3, 4, 4), dtype=bool)
    query = support[0].copy()
    query[2, 2] += 3.0
    memory = PeakAwareGeoMemory.fit(support, support_valid, memory_mode="position", k_neighbors=1)
    patch_score = memory.score(query, np.ones((4, 4), dtype=bool))

    local_points = np.zeros((4, 4, 8, 8), dtype=np.float32)
    local_valid = np.ones((4, 4, 8), dtype=bool)
    pixel_coords = np.zeros((4, 4, 8, 2), dtype=np.float32)
    for gy in range(4):
        for gx in range(4):
            for k in range(8):
                pixel_coords[gy, gx, k] = [gx * 4 + k % 4, gy * 4 + k // 4]
    local_points[2, 2, :, 2] = np.linspace(0.0, 2.0, 8)
    region, peak, weights = peak_aware_redistribution(patch_score, local_points, local_valid, pixel_coords, image_shape=(16, 16))

    assert patch_score[2, 2] > patch_score[0, 0]
    assert peak.max() >= region.max()
    assert weights[2, 2].max() > weights[2, 2].min()


def test_workflow4_6_synthetic_smoke_writes_required_outputs(tmp_path: Path) -> None:
    from workflows.workflow4_6_plsre_geo import run_workflow4_6_synthetic_smoke

    out_dir = tmp_path / "workflow4_6"
    run_workflow4_6_synthetic_smoke(out_dir, save_visuals=True)
    required = [
        "workflow4_6_plsre_summary.csv",
        "workflow4_6_plsre_category_metrics.csv",
        "workflow4_6_plsre_ablation.csv",
        "workflow4_6_plsre_region_vs_peak.csv",
        "workflow4_6_plsre_perturbation.csv",
        "workflow4_6_plsre_nonredundancy.csv",
        "workflow4_6_plsre_visualizations.csv",
        "workflow4_6_plsre_report.md",
    ]
    for name in required:
        assert (out_dir / name).exists(), name
    rows = list(csv.DictReader((out_dir / "workflow4_6_plsre_summary.csv").open(newline="", encoding="utf-8")))
    assert any(row["variant"] == "P-LSRE_PointNet_peak" for row in rows)
    assert any(row["variant"] == "P-LSRE_PointNet_region" for row in rows)
    assert "H_geo_peak" in (out_dir / "workflow4_6_plsre_report.md").read_text(encoding="utf-8")
