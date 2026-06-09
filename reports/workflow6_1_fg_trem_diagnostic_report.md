# Workflow 6.1 FG-TREM Diagnostic Report

## 1 Executive Summary
- Dataset reported by Workflow 6.0: MVTec 3D-AD / aligned RGB-D. Categories=3, support=3, query/test=9.
- H_rgb current: AUROC=0.8101, AUPRO=0.5612, Top5=0.1676.
- Main H_rgb diagnosis: Workflow 6.0 used RGB patch statistics, not real DINOv2 cached tokens. Treat the H_rgb drop as a feature-source/protocol problem first.
- G4 region vs D8: G4_region AUROC=0.8253, AUPRO=0.5259; D8 AUROC=0.5683, AUPRO=0.1177.
- Main H_geo diagnosis: learned region evidence is not the main failure on this run.
- H_geo peak diagnosis: peak redistribution is weak/collapsed relative to region evidence.
- C1 Cross: AUROC=0.9143, AUPRO=0.8275, Top5=0.2303.
- C1 and C2 have identical metrics, so current CRT-lite is not a validated distinct improvement.
- This diagnostic does not add final fusion, gating, router, reliability selection, or any final anomaly score.

## 2 H_rgb Diagnostic
- Declared RGB source: patch_rgb_stats_or_cached_tokens.
- Diagnosed actual RGB source: patch_rgb_stats; DINOv2 cached token used: false.
- Patch grid: 16x16.
- Metric protocol risk: H_rgb is evaluated under the shared geometry/depth valid mask in Workflow 6.0.
- Answer: the H_rgb drop is more likely a pipeline/source mismatch than a proof that DINOv2 appearance evidence is weak.

## 3 H_geo Diagnostic
- G4 region beats D8 on AUROC/AUPRO: True.
- G4 peak vs region: peak AUROC=0.5001, region AUROC=0.8253.
- Real raw extraction check: available.
- Answer: the immediate H_geo fix should target peak decoding / region-to-pixel behavior and baseline naming/loading, not another distance tweak.

## 4 H_cross Diagnostic
- C0 baseline AUROC=NA, C1 AUROC=0.9143.
- C1/C2 identical metrics: True.
- z_rgb reliability warning: C1 was built on patch_rgb_stats, not real DINOv2 tokens.
- Answer: do not add text anchor yet. First fix z_rgb source and H_geo peak, then re-check whether C1 adds unique cross-modal evidence.

## 5 Tri-residual Diagnostic
- Strength tables were copied into workflow6_1_tri_residual_strength.csv.
- Nonredundancy/R2/leakage checks were copied into workflow6_1_tri_residual_nonredundancy.csv and workflow6_1_cross_r2_unique_leakage.csv.
- Perturbation rows remain diagnostic only; they do not replace real GT evaluation.
- Visual diagnostics written: 21 rows in workflow6_1_visualizations.csv.

## 6 Minimal Fix Plan
1. Wire and verify real DINOv2 cached RGB tokens for H_rgb, then rerun the same 3-class subset.
2. Fix H_geo peak redistribution / patch-to-pixel behavior while keeping G4_region as the region evidence baseline.
3. Re-run C1/C2 only after z_rgb and H_geo are reliable; check unique evidence before considering any stronger cross tokenizer.

## 7 Do-not-do List
- Do not add image-level fusion.
- Do not add gating, router, or reliability selection.
- Do not add final fusion or final anomaly score.
- Do not use test GT, anomaly labels, or test results for training, threshold choice, normalization, or model selection.
- Do not add text anchor until C1 failure mode is resolved.

## Output Files
- workflow6_1_rgb_diagnostic.csv
- H_rgb_old_vs_new_comparison.csv
- H_rgb_feature_source_check.txt
- H_rgb_patch_grid_check.txt
- H_rgb_metric_protocol_check.txt
- workflow6_1_geo_extraction_check.csv
- workflow6_1_geo_training_diagnostic.csv
- workflow6_1_geo_embedding_stats.csv
- workflow6_1_geo_memory_distance_stats.csv
- workflow6_1_geo_region_vs_peak.csv
- workflow6_1_geo_d8_vs_g4_category_comparison.csv
- workflow6_1_cross_pair_stats.csv
- workflow6_1_cross_training_diagnostic.csv
- workflow6_1_cross_positive_negative_separation.csv
- workflow6_1_cross_memory_distance_stats.csv
- workflow6_1_cross_r2_unique_leakage.csv
- workflow6_1_cross_geo_source_comparison.csv
- workflow6_1_tri_residual_strength.csv
- workflow6_1_tri_residual_nonredundancy.csv
- workflow6_1_tri_residual_perturbation.csv
- workflow6_1_tri_residual_failure_cases.csv
