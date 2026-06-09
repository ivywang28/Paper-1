from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.raw_geo_memory import RawGeoMemory
from modules.raw_local_point_extractor import RawLocalPointExtractor, RawLocalPointExtractorConfig
from modules.raw_surface_encoder import RawSurfaceEncoder, RawSurfaceEncoderConfig
from workflows.workflow4_1_raw_local_surface_encoder import main, run_synthetic_smoke


def make_raw_maps(n: int = 2, height: int = 8, width: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, height), np.linspace(-1.0, 1.0, width), indexing="ij")
    xyz = np.stack([xx, yy, 0.2 * xx + 0.1 * yy], axis=-1).astype(np.float32)
    xyz = np.repeat(xyz[None, ...], n, axis=0)
    if n > 1:
        xyz[1, ..., 2] += 0.05
    depth = xyz[..., 2:3].copy()
    normal = np.zeros_like(xyz)
    normal[..., 2] = 1.0
    valid = np.ones((n, height, width, 1), dtype=bool)
    valid[:, :2, :2, 0] = False
    return xyz, depth, normal, valid


def test_raw_local_point_extractor_grid_and_knn_outputs() -> None:
    xyz, depth, normal, valid = make_raw_maps()
    grid_cfg = RawLocalPointExtractorConfig(
        patch_grid=(4, 4),
        num_points=8,
        sampling="grid",
        include_plane_residual=True,
        seed=4,
    )
    grid_batch = RawLocalPointExtractor(grid_cfg).extract(xyz, depth, normal, valid)
    assert grid_batch.local_points.shape == (2, 4, 4, 8, 7)
    assert grid_batch.local_valid.shape == (2, 4, 4, 8)
    assert grid_batch.patch_center_xyz.shape == (2, 4, 4, 3)
    assert grid_batch.valid_ratio.shape == (2, 4, 4)
    assert np.isfinite(grid_batch.local_points).all()
    assert float(grid_batch.valid_ratio.max()) <= 1.0
    assert float(grid_batch.valid_ratio.min()) >= 0.0
    assert "normal_x" not in grid_batch.channel_names
    invalid_corner_count = int(grid_batch.local_valid[0, 0, 0].sum())
    assert invalid_corner_count < grid_cfg.num_points

    knn_cfg = RawLocalPointExtractorConfig(
        patch_grid=(4, 4),
        num_points=5,
        sampling="knn",
        radius=0.35,
        include_plane_residual=False,
        seed=4,
    )
    knn_batch = RawLocalPointExtractor(knn_cfg).extract(xyz, depth, normal, valid)
    assert knn_batch.local_points.shape == (2, 4, 4, 5, 6)
    assert np.isfinite(knn_batch.local_points).all()
    assert np.any(knn_batch.local_valid)

    global_height_batch = RawLocalPointExtractor(
        RawLocalPointExtractorConfig(
            patch_grid=(4, 4),
            num_points=5,
            sampling="grid",
            include_global_height_features=True,
        )
    ).extract(xyz, depth, normal, valid)
    assert global_height_batch.local_points.shape[-1] == 9
    assert "patch_global_z" in global_height_batch.channel_names
    assert "point_global_z" in global_height_batch.channel_names
    assert "global_height_residual" in global_height_batch.channel_names
    assert np.isfinite(global_height_batch.local_points).all()

    normal_batch = RawLocalPointExtractor(
        RawLocalPointExtractorConfig(patch_grid=(4, 4), num_points=5, include_normals=True)
    ).extract(xyz, depth, -normal, valid)
    assert normal_batch.local_points.shape[-1] == 9
    nz = normal_batch.local_points[..., normal_batch.channel_names.index("normal_z")]
    assert float(nz[normal_batch.local_valid].min()) >= 0.0


def test_raw_surface_encoder_variants_return_finite_tokens() -> None:
    xyz, depth, normal, valid = make_raw_maps(n=3)
    batch = RawLocalPointExtractor(
        RawLocalPointExtractorConfig(patch_grid=(4, 4), num_points=12, sampling="grid", seed=0)
    ).extract(xyz, depth, normal, valid)

    for architecture in ("pointnet", "edgeconv", "transformer"):
        encoder = RawSurfaceEncoder.fit(
            batch.local_points,
            batch.local_valid,
            RawSurfaceEncoderConfig(architecture=architecture, token_dim=6, seed=1),
        )
        z_geo = encoder.transform(batch.local_points, batch.local_valid)
        assert z_geo.shape == (3, 16, 6)
        assert np.isfinite(z_geo).all()
        assert "masked_reconstruction_mse" in encoder.diagnostics


def test_raw_geo_memory_scores_changed_patch_higher() -> None:
    rng = np.random.default_rng(11)
    support = rng.normal(0.0, 0.05, size=(4, 16, 6)).astype(np.float32)
    valid = np.ones((4, 16), dtype=bool)
    memory = RawGeoMemory.fit(support, valid, grid=(4, 4), mode="position", distance="knn", k_neighbors=1)

    clean = support[0].copy()
    changed = clean.copy()
    changed[5] += 2.0

    clean_score = memory.score(clean, valid[0], calibration="none")
    changed_score = memory.score(changed, valid[0], calibration="none")
    assert changed_score.shape == (16,)
    assert np.isfinite(changed_score).all()
    assert float(changed_score[5]) > float(clean_score[5]) + 0.5


def test_raw_geo_memory_filters_low_valid_ratio_support() -> None:
    support = np.zeros((3, 4, 2), dtype=np.float32)
    support[0, 0] = 100.0
    valid = np.ones((3, 4), dtype=bool)
    ratios = np.ones((3, 4), dtype=np.float32)
    ratios[0, 0] = 0.01
    memory = RawGeoMemory.fit(
        support,
        valid,
        grid=(2, 2),
        support_valid_ratio=ratios,
        valid_ratio_filter_quantile=50.0,
        mode="position",
    )
    refs = memory.support_tokens[memory.support_valid[:, 0], 0]
    assert refs.shape[0] == 2
    assert np.all(np.abs(refs) < 1.0)


def test_workflow4_1_synthetic_smoke_writes_expected_outputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "workflow4_1"
    run_synthetic_smoke(
        out_dir,
        grid=4,
        seed=2,
        architectures=("pointnet", "edgeconv"),
        num_points=16,
        save_visuals=True,
    )

    expected = [
        "workflow4_1_raw_geo_summary.csv",
        "workflow4_1_raw_geo_category_metrics.csv",
        "workflow4_1_raw_geo_ablation.csv",
        "workflow4_1_raw_geo_failure_cases.csv",
        "workflow4_1_raw_geo_report.md",
    ]
    for name in expected:
        assert (out_dir / name).exists(), name

    with (out_dir / "workflow4_1_raw_geo_summary.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    variants = {row["variant"] for row in rows}
    assert "Raw_PointNet_position" in variants
    assert "Raw_DGCNN_position" in variants
    assert (out_dir / "heatmaps").exists()
    assert (out_dir / "local_point_patches").exists()
    assert (out_dir / "embedding_2d").exists()
    assert (out_dir / "nearest_neighbors").exists()


def test_workflow4_1_real_loader_runs_from_dataset_xyz(tmp_path: Path) -> None:
    input_dir = tmp_path / "residual_input"
    data_root = tmp_path / "mvtec3d_like"
    output_dir = tmp_path / "real_output"
    input_dir.mkdir()
    (input_dir / "maps").mkdir()

    train_xyz, _train_depth, _normal, _valid = make_raw_maps(n=1, height=16, width=16)
    query_xyz = train_xyz[0].copy()
    query_xyz[5:9, 5:9, 2] += 0.4
    train_path = data_root / "foam" / "train" / "good" / "xyz"
    test_path = data_root / "foam" / "test" / "bump" / "xyz"
    train_path.mkdir(parents=True)
    test_path.mkdir(parents=True)
    np.save(train_path / "000.npy", train_xyz[0])
    np.save(test_path / "001.npy", query_xyz)

    gt = np.zeros((4, 4), dtype=np.uint8)
    gt[1, 1] = 1
    valid = np.ones((4, 4), dtype=bool)
    np.savez_compressed(
        input_dir / "maps" / "foam_bump_001.npz",
        R_geo=np.zeros((4, 4), dtype=np.float32),
        gt_mask=gt,
        valid_mask=valid,
    )
    (input_dir / "run_config.json").write_text(
        '{"data_root": "' + str(data_root).replace("\\", "\\\\") + '"}',
        encoding="utf-8",
    )
    (input_dir / "residual_samples.csv").write_text(
        "category,k_shot,repeat_idx,seed,defect_type,sample_id,image_label,npz_path,support_samples\n"
        "foam,1,0,0,bump,001,1,maps/foam_bump_001.npz,000\n",
        encoding="utf-8",
    )

    main(
        [
            "--single_input_dir",
            str(input_dir),
            "--output_dir",
            str(output_dir),
            "--grid",
            "4",
            "--num_points",
            "8",
            "--token_dim",
            "6",
            "--max_samples",
            "1",
        ]
    )

    summary = output_dir / "workflow4_1_raw_geo_summary.csv"
    assert summary.exists()
    text = summary.read_text(encoding="utf-8")
    assert "Raw_PointNet_position" in text
    config = (output_dir / "workflow4_1_run_config.json").read_text(encoding="utf-8")
    assert '"run_mode": "real"' in config
    assert '"synthetic_smoke": false' in config
