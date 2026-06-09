from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def test_workflow6_4_synthetic_smoke_writes_required_outputs(tmp_path: Path) -> None:
    from workflows.workflow6_4_support_normal_residual_evidence import MAP_NAMES, run_workflow6_4_synthetic_smoke

    out_dir = tmp_path / "workflow6_4"
    report_path = tmp_path / "reports" / "workflow6_4_support_normal_residual_evidence_report.md"
    run_workflow6_4_synthetic_smoke(out_dir, report_path)

    required = [
        "support_rgb_memory.npy",
        "support_geo_memory.npy",
        "support_cross_memory.npy",
        "memory_metadata.json",
        "support_normal_residual_evidence_maps.json",
        "support_normal_residual_evidence_maps.npz",
        "residual_evidence_field_diagnostic.json",
        "innovation_point1_residual_evidence_decomposition_table.json",
        "metadata.json",
    ]
    for name in required:
        assert (out_dir / name).exists(), name
    assert report_path.exists()

    maps_json = json.loads((out_dir / "support_normal_residual_evidence_maps.json").read_text(encoding="utf-8"))
    assert {row["map"] for row in maps_json["maps"]} == set(MAP_NAMES)
    assert all("normal_reference" in row for row in maps_json["maps"])
    assert all("residual_definition" in row for row in maps_json["maps"])

    diagnostics = json.loads((out_dir / "residual_evidence_field_diagnostic.json").read_text(encoding="utf-8"))
    assert diagnostics["no_REF_CFA_diffusion_module_names"] is True
    assert diagnostics["selection_policy"] == "fixed default variants are reported; labels are used only for evaluation, not tuning"
    sample = diagnostics["samples"][0]
    assert set(sample["branches"]) == {"rgb", "geo", "cross"}
    assert all(len(branch["variants"]) == 7 for branch in sample["branches"].values())

    table = json.loads((out_dir / "innovation_point1_residual_evidence_decomposition_table.json").read_text(encoding="utf-8"))
    assert table["cross_main_selection"]["default_H_cross_main"] == "C1_Relation_MLP_Memory"
    assert "support-normal H_cross variants provide diagnostic evidence" in table["cross_main_selection"]["decision"]
    assert len(table["rows"]) >= 13

    report = report_path.read_text(encoding="utf-8")
    assert "Unified Residual Evidence Definition" in report
    assert "H_cross is not H_rgb + H_geo" in report
    assert "Do-not-do list" in report


def test_workflow6_4_cross_memory_residual_is_not_rgb_geo_score_fusion(tmp_path: Path) -> None:
    from workflows.workflow6_4_support_normal_residual_evidence import run_workflow6_4_synthetic_smoke

    out_dir = tmp_path / "workflow6_4"
    run_workflow6_4_synthetic_smoke(out_dir, tmp_path / "report.md")

    with np.load(out_dir / "support_normal_residual_evidence_maps.npz") as data:
        h_rgb = data["H_rgb_sn_residual__normalized"][0]
        h_geo = data["H_geo_region_sn_residual__normalized"][0]
        h_cross = data["H_cross_sn_memory_residual__normalized"][0]
        h_cross_combined = data["H_cross_sn_combined_residual__normalized"][0]

    rgb_geo_sum = (h_rgb + h_geo) / 2.0
    assert not np.allclose(h_cross, rgb_geo_sum)
    assert not np.allclose(h_cross_combined, rgb_geo_sum)

    rgb_mem = np.load(out_dir / "support_rgb_memory.npy")
    geo_mem = np.load(out_dir / "support_geo_memory.npy")
    cross_mem = np.load(out_dir / "support_cross_memory.npy")
    assert rgb_mem.ndim == 2 and rgb_mem.shape[0] > 0
    assert geo_mem.ndim == 2 and geo_mem.shape[0] > 0
    assert cross_mem.ndim == 2 and cross_mem.shape[0] > 0


def test_workflow6_4_multisample_summary_writes_requested_outputs(tmp_path: Path) -> None:
    from workflows.workflow6_4_support_normal_residual_evidence import MAP_NAMES, Workflow64Rows, write_extended_outputs, write_multisample_outputs

    rows = Workflow64Rows()
    samples = [
        ("bagel", "bagel/test/combined/000", "bagel_k1_r0_000", 0),
        ("cable_gland", "cable_gland/test/combined/000", "cable_gland_k3_r0_000-001-002", 1),
    ]
    for category, sample_id, support_setting_id, artifact_index in samples:
        context = {
            "category": category,
            "sample_id": sample_id,
            "query_sample_id": sample_id,
            "query_defect_type": "combined",
            "support_setting_id": support_setting_id,
            "support_k_shot": 1 if "_k1_" in support_setting_id else 3,
            "support_repeat_idx": 0,
            "artifact_index": artifact_index,
        }
        gt = np.zeros((4, 4), dtype=np.float32)
        gt[1:3, 1:3] = 1
        valid = np.ones((4, 4), dtype=np.float32)
        h_rgb = np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4)
        h_geo = np.flipud(h_rgb)
        c1 = gt * 0.8 + h_rgb * 0.2
        cross = gt * 0.7 + h_geo * 0.3
        rows.sample_keys.append(sample_id)
        rows.raw_artifacts["pixel_gt"].append(gt)
        rows.raw_artifacts["pixel_valid"].append(valid)
        rows.raw_artifacts["Original_H_rgb__normalized"].append(h_rgb)
        rows.raw_artifacts["Original_H_geo_region__normalized"].append(h_geo)
        rows.raw_artifacts["C1_Relation_MLP_Memory__normalized"].append(c1.astype(np.float32))
        for name in MAP_NAMES:
            score = cross.astype(np.float32) if name.startswith("H_cross") else h_rgb.astype(np.float32)
            rows.raw_artifacts[f"{name}__normalized"].append(score)
            rows.map_records.append({**context, "map": name, "branch": "cross" if name.startswith("H_cross") else "rgb", "AUROC": 0.8, "AUPRO": 0.6, "Top5": 0.5})
        for evidence in ("C1_Relation_MLP_Memory", "H_rgb_sn_residual", "H_geo_region_sn_residual", "H_geo_field_default", "H_cross_sn_memory_residual", "H_cross_rgb_to_geo_residual", "H_cross_geo_to_rgb_residual", "H_cross_bidirectional_residual", "H_cross_sn_combined_residual", "H_cross_field_default"):
            branch = "cross" if "cross" in evidence or evidence == "C1_Relation_MLP_Memory" else "geo" if "geo" in evidence else "rgb"
            rows.decomposition_rows.append(
                {
                    **context,
                    "evidence": evidence,
                    "branch": branch,
                    "AUROC": 0.8,
                    "AUPRO": 0.6,
                    "Top5": 0.5,
                    "Pearson with H_rgb": 0.3,
                    "Pearson with H_geo": 0.2,
                    "Pearson with H_cross": 0.4 if evidence != "C1_Relation_MLP_Memory" else 1.0,
                    "linear R2 explained by other branches": 0.25,
                    "leakage": 0.25,
                    "unique hit": 0.35,
                    "top anomaly overlap": 0.2,
                }
            )
        rows.diagnostics.setdefault("samples", []).append(
            {
                **context,
                "branches": {
                    "geo": {
                        "variants": [
                            {"variant": "energy_plus_deviation", "AUROC": 0.82, "AUPRO": 0.62, "Top5": 0.51},
                            {"variant": "energy_plus_deviation_plus_consistency", "AUROC": 0.84, "AUPRO": 0.64, "Top5": 0.52},
                        ]
                    }
                },
            }
        )
        rows.diagnostics.setdefault("geo_quality", []).append({**context, "finite_xyz_ratio": 1.0, "valid_depth_ratio": 0.95, "missing_depth_ratio": 0.05, "query_patch_valid_ratio": 1.0, "support_patch_valid_ratio": 1.0, "query_geo_token_variance": 0.1})

    meta = {
        "categories": ["bagel", "cable_gland"],
        "support_shots": [1, 3],
        "support_repeats": 1,
        "max_samples": 1,
        "eval_max_side": 0,
        "random_seed": 0,
        "no_final_fusion": True,
        "no_router_or_gating": True,
        "no_text_anchor": True,
        "no_new_geo_backbone": True,
        "no_diffusion_REF_or_CFA": True,
        "no_test_set_tuning": True,
    }
    write_multisample_outputs(tmp_path, tmp_path / "workflow6_4_multisample_residual_evidence_validation_report.md", rows, meta, [])

    required = [
        "workflow6_4_multisample_validation.json",
        "h_cross_replacement_validation.json",
        "h_cross_rgb_dependency_diagnostic.json",
        "h_geo_failure_and_minimal_fix_diagnostic.json",
        "innovation_point1_multisample_evidence_table.json",
        "workflow6_4_multisample_residual_evidence_validation_report.md",
    ]
    for name in required:
        assert (tmp_path / name).exists(), name

    validation = json.loads((tmp_path / "workflow6_4_multisample_validation.json").read_text(encoding="utf-8"))
    assert validation["pass_fail_criteria"]["multi_category"] is True
    assert validation["pass_fail_criteria"]["multi_query"] is True
    assert validation["pass_fail_criteria"]["all_required_maps_present"] is True

    replacement = json.loads((tmp_path / "h_cross_replacement_validation.json").read_text(encoding="utf-8"))
    assert replacement["default_H_cross_main"] == "C1_Relation_MLP_Memory"
    assert replacement["candidate_summary"]

    dependency = json.loads((tmp_path / "h_cross_rgb_dependency_diagnostic.json").read_text(encoding="utf-8"))
    assert dependency["summary_by_candidate"]
    assert (tmp_path / "qualitative_dependency_maps").exists()

    meta.update(
        {
            "eval_max_sides": [192, 320],
            "extended_min_queries_per_category": 1,
            "total_query_evaluations": 2,
            "selected_query_rows": {},
        }
    )
    write_extended_outputs(tmp_path, tmp_path / "workflow6_4_extended_residual_evidence_validation_report.md", rows, meta, [])
    extended_required = [
        "workflow6_4_extended_multisample_validation.json",
        "h_cross_replacement_failure_breakdown.json",
        "h_cross_localization_vs_decomposition_analysis.json",
        "h_cross_appearance_dominance_calibration.json",
        "h_geo_raw_token_quality_audit.json",
        "h_geo_minimal_variant_breakdown.json",
        "innovation_point1_extended_evidence_table.json",
        "h_geo_category_failure_root_cause.json",
        "h_geo_stability_repair_ablation.json",
        "h_cross_crossonly_residual_ablation.json",
        "h_cross_mapping_localization_refinement.json",
        "h_cross_role_separation_report.json",
        "innovation_point1_repaired_evidence_table.json",
        "workflow6_4_extended_residual_evidence_validation_report.md",
        "workflow6_4_geo_cross_repair_report.md",
    ]
    for name in extended_required:
        assert (tmp_path / name).exists(), name
    extended = json.loads((tmp_path / "workflow6_4_extended_multisample_validation.json").read_text(encoding="utf-8"))
    assert "per_resolution_metrics" in extended
    failure = json.loads((tmp_path / "h_cross_replacement_failure_breakdown.json").read_text(encoding="utf-8"))
    assert "gate_failure_counts" in failure
    role = json.loads((tmp_path / "h_cross_role_separation_report.json").read_text(encoding="utf-8"))
    assert role["H_cross_main"]["branch"] == "C1_Relation_MLP_Memory"
    assert role["support_normal_H_cross_role"]["not_a_main_replacement"] is True
