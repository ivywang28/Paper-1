from __future__ import annotations

import csv
from pathlib import Path


def test_workflow6_1_diagnostic_writes_required_reports(tmp_path: Path) -> None:
    from workflows.workflow6_0_fg_trem_model_pool import run_workflow6_0_synthetic_smoke
    from workflows.workflow6_1_fg_trem_diagnostic import run_diagnostic

    run_dir = tmp_path / "workflow6_0"
    out_dir = tmp_path / "workflow6_1"
    report_path = tmp_path / "reports" / "workflow6_1_fg_trem_diagnostic_report.md"
    run_workflow6_0_synthetic_smoke(run_dir, save_visuals=True)
    run_diagnostic(run_dir=run_dir, output_dir=out_dir, report_path=report_path)

    required = [
        "workflow6_1_rgb_diagnostic.csv",
        "H_rgb_old_vs_new_comparison.csv",
        "H_rgb_feature_source_check.txt",
        "H_rgb_patch_grid_check.txt",
        "H_rgb_metric_protocol_check.txt",
        "workflow6_1_geo_extraction_check.csv",
        "workflow6_1_geo_training_diagnostic.csv",
        "workflow6_1_geo_embedding_stats.csv",
        "workflow6_1_geo_memory_distance_stats.csv",
        "workflow6_1_geo_region_vs_peak.csv",
        "workflow6_1_geo_d8_vs_g4_category_comparison.csv",
        "workflow6_1_cross_pair_stats.csv",
        "workflow6_1_cross_training_diagnostic.csv",
        "workflow6_1_cross_positive_negative_separation.csv",
        "workflow6_1_cross_memory_distance_stats.csv",
        "workflow6_1_cross_r2_unique_leakage.csv",
        "workflow6_1_cross_geo_source_comparison.csv",
        "workflow6_1_tri_residual_strength.csv",
        "workflow6_1_tri_residual_nonredundancy.csv",
        "workflow6_1_tri_residual_perturbation.csv",
        "workflow6_1_tri_residual_failure_cases.csv",
    ]
    for name in required:
        assert (out_dir / name).exists(), name
    rows = list(csv.DictReader((out_dir / "workflow6_1_rgb_diagnostic.csv").open(newline="", encoding="utf-8")))
    assert rows and "feature_source_actual" in rows[0]
    report = report_path.read_text(encoding="utf-8")
    assert "Executive Summary" in report
    assert "H_rgb Diagnostic" in report
    assert "Do-not-do List" in report
    assert "final fusion" in report
