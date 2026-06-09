# Workflow 6.4 Official Repaired Baseline

Workflow 6.4 freezes the repaired residual-evidence baseline for MVTec 3D-AD.
It does not add final fusion, router/gating, text anchors, a new Geo backbone,
diffusion REF/CFA, or test-set tuning.

## Official Evidence Branches

- `H_rgb_sn_residual`: RGB appearance support-normal residual.
- `H_geo_normal_subspace_deviation_v2_region`: fixed H_geo diagnostic repair.
- `H_geo_stable_field`: fixed H_geo stable-field diagnostic.
- `C1_Relation_MLP_Memory`: main H_cross branch.
- `H_cross_crossonly_memory_residual`: decomposition-oriented H_cross diagnostic.
- `H_cross_rgb_to_geo_residual__mapping_residual_field`: mapping-refined H_cross diagnostic.

## Residual Evidence Definition

For each branch, a query token is compared with a support-normal reference.
The residual response is the deviation from that normal reference.

- H_rgb measures appearance normality violation.
- H_geo measures local 3D geometry normality violation.
- H_cross measures RGB-3D correspondence normality violation.

H_cross is not `H_rgb + H_geo` and is not a final fused anomaly score.

## Required Inputs

Set these paths before running if your data is not in the default location.

```bash
export SINGLE_INPUT_DIR="outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe"
export DINOV2_CACHE="outputs/residual_disentanglement_dinov2_surface_adapter_vfilter/feature_cache"
```

The input directory must contain `residual_samples.csv`. The cache directory
must contain the DINOv2 token cache files used by Workflow 6.4.

## Run One Category

```bash
CATEGORY=bagel bash scripts/run_workflow6_4_single_category.sh
```

Outputs are written to:

```text
results/workflow6_4_full_mvtec3d/categories/bagel/
```

Each category run writes:

- `metadata.json`
- `metrics.json`
- `maps.npz`
- `report.md`

## Run Full MVTec 3D-AD Benchmark

```bash
bash scripts/run_workflow6_4_full_mvtec3d.sh
```

Default full benchmark protocol:

- categories: bagel, cable_gland, carrot, cookie, dowel, foam, peach, potato, rope, tire
- support shots: 1, 3, 5
- repeats: 3
- main resolution: 320
- resume: enabled at category level

To include the optional 192 resolution comparison:

```bash
INCLUDE_192=1 bash scripts/run_workflow6_4_full_mvtec3d.sh
```

## Collect Tables

The full script runs table collection automatically. To collect manually:

```bash
python -B scripts/collect_workflow6_4_tables.py --results_dir results/workflow6_4_full_mvtec3d
```

Expected full benchmark files:

- `results/workflow6_4_full_mvtec3d/category_metrics.json`
- `results/workflow6_4_full_mvtec3d/overall_metrics.json`
- `results/workflow6_4_full_mvtec3d/evidence_decomposition_table.json`
- `results/workflow6_4_full_mvtec3d/category_caveat_table.json`
- `results/workflow6_4_full_mvtec3d/failure_log.json`
- `results/workflow6_4_full_mvtec3d/full_benchmark_report.md`

## Reproduce the Repaired Three-Category Subset

```bash
python -B workflows/workflow6_4_support_normal_residual_evidence.py \
  --geo_cross_repair_validation \
  --single_input_dir "$SINGLE_INPUT_DIR" \
  --dinov2_cache "$DINOV2_CACHE" \
  --output_dir outputs/workflow6_4_geo_cross_repair_real_verify \
  --report_path reports/workflow6_4_geo_cross_repair_report.md \
  --categories bagel cable_gland dowel \
  --support_shots 1 3 \
  --support_repeats 3 \
  --extended_min_queries_per_category 5 \
  --eval_max_sides 192 320 \
  --max_samples 3
```

The repaired subset is only evidence that the method chain is working. It is
not the final paper benchmark.

## Fixed Caveat

Keep the `cable_gland` missing-depth and boundary-artifact caveat until the
10-category full benchmark confirms category stability.
