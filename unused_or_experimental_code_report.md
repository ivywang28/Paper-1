# Workflow 6.4 Code Dependency and Archive Report

Generated for the Workflow 6.4 official repaired baseline freeze.

## required_for_workflow6_4

These files are part of the active Workflow 6.4 baseline or its direct support
chain and stay in the main path.

- `workflows/workflow6_4_support_normal_residual_evidence.py`
- `configs/workflow6_4_official.yaml`
- `configs/workflow6_4_support_normal_residual_evidence.yaml`
- `scripts/run_workflow6_4_single_category.sh`
- `scripts/run_workflow6_4_full_mvtec3d.sh`
- `scripts/eval_workflow6_4_outputs.py`
- `scripts/collect_workflow6_4_tables.py`
- `modules/rgb_foundation_residual_head.py`
- `modules/geo_surface_residual_head.py`
- `modules/cross_correspondence_residual_head.py`
- `modules/cross_relation_tokenizer_pool.py`
- `modules/fg_trem_token_bank.py`
- `modules/raw_geo_memory.py`
- `modules/tri_residual_metrics.py`
- `workflows/workflow4_1_raw_local_surface_encoder.py`
- `workflows/workflow6_0_fg_trem_model_pool.py`
- `workflows/workflow6_2_fg_trem_source_peak_fix.py`
- `metrics/aupro.py`
- `metrics/topk_precision.py`
- `metrics/patch_topk_precision.py`
- `tests/test_workflow6_4_support_normal_residual_evidence.py`

## required_for_ablation

These scripts were moved to `experiments_ablation/`.

- `experiments_ablation/analyze_residual_decoupling.py`
- `experiments_ablation/analyze_residual_state_variance.py`
- `experiments_ablation/run_residual_perturbation_probe.py`

## deprecated_but_kept_for_traceability

These files are not part of the official Workflow 6.4 baseline entry point, but
they are retained in place until the full benchmark is complete because they
carry development history, tests, or older reproduction paths.

- `workflows/workflow4_1_alignment_audit.py`
- `workflows/workflow4_1_top5_refine.py`
- `workflows/workflow4_2_fine_grained_geo.py`
- `workflows/workflow4_3_dense_overlapping_geo.py`
- `workflows/workflow4_4_geometry_detectability_audit.py`
- `workflows/workflow4_5_geo_region_validation.py`
- `workflows/workflow4_6_plsre_geo.py`
- `workflows/workflow4_geo_surface_projector.py`
- `workflows/workflow5_cross_correspondence_projector.py`
- `workflows/workflow6_1_fg_trem_diagnostic.py`
- `workflows/workflow6_3_fg_trem_consistency_cross_diagnostic.py`
- legacy wrapper scripts under `scripts/run_workflow4_*.py`
- legacy diagnostic wrappers under `scripts/diagnose_workflow6_*.py`

No Python source file was moved into `legacy_deprecated/` in this freeze because
Workflow 6.4 and the current tests still rely on several historical workflow
modules for data loading, support-set construction, and traceability.

## safe_to_remove_after_full_benchmark

Review these after the 10-category benchmark is complete.

- Old output directories under `outputs/workflow4_*`
- Old output directories under `outputs/workflow6_0_*`, `outputs/workflow6_1_*`, `outputs/workflow6_2_*`, and `outputs/workflow6_3_*`
- Intermediate reports under `reports/workflow4_*`, `reports/workflow6_0_*`, `reports/workflow6_1_*`, `reports/workflow6_2_*`, and `reports/workflow6_3_*`
- `legacy_deprecated/README.md` should be replaced by actual moved legacy files only after imports are audited.

## Import Safety Check

- Workflow 6.4 active imports remain in the main path.
- `experiments_ablation/` scripts are not imported by the official baseline.
- `legacy_deprecated/` is not imported by Workflow 6.4.
- No permanent deletion was performed.

## Future Cleanup Rule

After full MVTec 3D-AD benchmark completion, delete or archive old code only if:

1. Workflow 6.4 full benchmark can be rerun from `README_WORKFLOW6_4.md`.
2. All official outputs are traceable to `configs/workflow6_4_official.yaml`.
3. Old scripts are no longer needed for reviewer traceability.
4. A final dependency scan confirms no active imports from the target files.
