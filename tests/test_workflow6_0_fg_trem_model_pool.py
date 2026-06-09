from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def make_rgbd_batch(n: int = 4, size: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, size), np.linspace(-1.0, 1.0, size), indexing="ij")
    rgb, xyz, depth, normal, valid = [], [], [], [], []
    for idx in range(n):
        z = 0.12 * xx + 0.06 * yy + idx * 0.01
        xyz.append(np.stack([xx, yy, z], axis=-1).astype(np.float32))
        depth.append(z[..., None].astype(np.float32))
        img = np.stack([(xx + 1.0) * 90.0, (yy + 1.0) * 80.0, (z + 1.0) * 110.0], axis=-1)
        rgb.append(np.clip(img, 0, 255).astype(np.uint8))
        nrm = np.zeros((size, size, 3), dtype=np.float32)
        nrm[..., 2] = 1.0
        normal.append(nrm)
        valid.append(np.ones((size, size, 1), dtype=bool))
    return np.stack(rgb), np.stack(xyz), np.stack(depth), np.stack(normal), np.stack(valid)


def test_fg_trem_token_bank_outputs_aligned_tokens() -> None:
    from modules.fg_trem_token_bank import FGTREMTokenBankBuilder, FGTREMTokenBankConfig

    rgb, xyz, depth, normal, valid = make_rgbd_batch(n=2)
    builder = FGTREMTokenBankBuilder(FGTREMTokenBankConfig(patch_grid=(4, 4), num_points=16, token_dim=8))
    bank = builder.build(rgb, xyz, depth, normal, valid, split="support", category_ids=np.array(["foam", "foam"]))

    assert bank.z_rgb.shape[:3] == (2, 4, 4)
    assert bank.z_geo.shape[:3] == (2, 4, 4)
    assert bank.z_cross.shape[:3] == (2, 4, 4)
    assert bank.valid_patch.shape == (2, 4, 4)
    assert bank.local_points.shape[:4] == (2, 4, 4, 16)
    assert "fused" not in bank.to_dict()


def test_tri_residual_heads_return_three_separate_maps() -> None:
    from modules.cross_correspondence_residual_head import CrossCorrespondenceResidualHead, CrossResidualHeadConfig
    from modules.fg_trem_token_bank import FGTREMTokenBankBuilder, FGTREMTokenBankConfig
    from modules.geo_surface_residual_head import GeoSurfaceResidualHead, GeoResidualHeadConfig
    from modules.rgb_foundation_residual_head import RGBFoundationResidualHead, RGBResidualHeadConfig

    rgb, xyz, depth, normal, valid = make_rgbd_batch(n=4)
    query_xyz = xyz[:1].copy()
    query_depth = depth[:1].copy()
    query_rgb = rgb[:1].copy()
    query_normal = normal[:1].copy()
    query_valid = valid[:1].copy()
    query_xyz[:, 8:12, 8:12, 2] += 0.25
    query_depth[:, 8:12, 8:12, 0] += 0.25

    builder = FGTREMTokenBankBuilder(FGTREMTokenBankConfig(patch_grid=(4, 4), num_points=16, token_dim=8))
    support = builder.build(rgb, xyz, depth, normal, valid, split="support")
    query = builder.build(query_rgb, query_xyz, query_depth, query_normal, query_valid, split="query")

    rgb_head = RGBFoundationResidualHead.fit(support.z_rgb, support.valid_patch, RGBResidualHeadConfig(k_neighbors=1))
    geo_head = GeoSurfaceResidualHead.fit(support.z_geo, support.valid_patch, support, GeoResidualHeadConfig(k_neighbors=1))
    cross_head = CrossCorrespondenceResidualHead.fit(
        support.z_rgb,
        support.z_geo,
        support.valid_patch,
        CrossResidualHeadConfig(candidate="relation_mlp", relation_dim=8, k_neighbors=1),
    )

    h_rgb = rgb_head.score(query.z_rgb, query.valid_patch)
    h_geo = geo_head.score(query.z_geo, query.valid_patch, query_bank=query)
    h_cross = cross_head.score(query.z_rgb, query.z_geo, query.valid_patch)

    assert h_rgb.shape == (1, 4, 4)
    assert h_geo.region.shape == (1, 4, 4)
    assert h_geo.peak.shape == query_xyz.shape[1:3]
    assert h_cross.shape == (1, 4, 4)
    assert not np.allclose(h_cross, h_rgb)


def test_model_selection_protocol_is_fixed_and_reports_failure() -> None:
    from modules.model_selection_protocol import select_geo_candidate

    rows = [
        {"variant": "D8_patch8_stride4_local_neighborhood_memory", "pixel_top5_precision": 0.12, "AUPRO": 0.7, "pixel_auroc": 0.82},
        {"variant": "G4_Raw_PointNet_MAE_peak", "pixel_top5_precision": 0.09, "AUPRO": 0.61, "pixel_auroc": 0.80},
    ]
    selected = select_geo_candidate(rows)

    assert selected["selected_variant"] == "D8_patch8_stride4_local_neighborhood_memory"
    assert selected["learned_candidate_passed"] == "False"
    assert "fixed" in selected["selection_rule"]


def test_workflow6_0_synthetic_smoke_writes_required_outputs(tmp_path: Path) -> None:
    from workflows.workflow6_0_fg_trem_model_pool import run_workflow6_0_synthetic_smoke

    out_dir = tmp_path / "workflow6_0"
    run_workflow6_0_synthetic_smoke(out_dir, save_visuals=True)
    required = [
        "workflow6_0_fg_trem_model_pool_summary.csv",
        "workflow6_0_fg_trem_model_pool_category_metrics.csv",
        "workflow6_0_fg_trem_rgb_metrics.csv",
        "workflow6_0_fg_trem_geo_metrics.csv",
        "workflow6_0_fg_trem_cross_metrics.csv",
        "workflow6_0_fg_trem_geo_model_ranking.csv",
        "workflow6_0_fg_trem_cross_model_ranking.csv",
        "workflow6_0_fg_trem_ablation_geo.csv",
        "workflow6_0_fg_trem_ablation_cross.csv",
        "workflow6_0_fg_trem_nonredundancy.csv",
        "workflow6_0_fg_trem_perturbation.csv",
        "workflow6_0_fg_trem_region_vs_peak.csv",
        "workflow6_0_fg_trem_final_selection.csv",
        "workflow6_0_fg_trem_visualizations.csv",
        "workflow6_0_fg_trem_report.md",
    ]
    for name in required:
        assert (out_dir / name).exists(), name
    rows = list(csv.DictReader((out_dir / "workflow6_0_fg_trem_model_pool_summary.csv").open(newline="", encoding="utf-8")))
    variants = {row["variant"] for row in rows}
    assert {"H_rgb_current", "G4_Raw_PointNet_MAE_peak", "C1_Relation_MLP_Memory"}.issubset(variants)
    report = (out_dir / "workflow6_0_fg_trem_report.md").read_text(encoding="utf-8")
    assert "no final fusion" in report
    assert "H_rgb" in report and "H_geo" in report and "H_cross" in report
