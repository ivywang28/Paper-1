# Workflow 6.4 Changelog

## From Workflow 6.3 to Workflow 6.4

- Froze support-normal residual evidence as the main experimental protocol.
- Kept C1 as `H_cross_main`.
- Reframed support-normal H_cross as diagnostic correspondence evidence rather
  than a main-branch replacement.
- Added fixed H_geo repair diagnostics without changing the Geo backbone.
- Added fixed output aliases: `metadata.json`, `metrics.json`, `maps.npz`, and
  `report.md`.
- Added full MVTec 3D-AD benchmark scripts and table collection.

## H_geo Repair

Official repaired H_geo branches:

- `H_geo_normal_subspace_deviation_v2_region`
- `H_geo_stable_field`

The `cable_gland` category keeps a missing-depth and boundary-artifact caveat.

## H_cross Cross-Only Residual

Official diagnostic branch:

- `H_cross_crossonly_memory_residual`

This branch is used as decomposition-oriented correspondence evidence, not as a
final fused score.

## Mapping Refinement

Official diagnostic branch:

- `H_cross_rgb_to_geo_residual__mapping_residual_field`

This branch is used as mapping-refined diagnostic evidence.

## Scope Lock

Workflow 6.4 official baseline forbids:

- final fusion
- router/gating
- text anchor
- new Geo backbone
- diffusion REF/CFA
- test-set tuning
