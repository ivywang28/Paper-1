# Workflow 6.4 Reproducibility Checklist

Fill this checklist for every official run.

- Dataset path:
- Input manifest path:
- DINOv2 cache path:
- Config path: `configs/workflow6_4_official.yaml`
- Workflow script: `workflows/workflow6_4_support_normal_residual_evidence.py`
- Random seed:
- Category:
- Support shots:
- Repeat id:
- Eval max side:
- Checkpoint path: not used by Workflow 6.4 official baseline
- Git branch:
- Git commit hash:
- Git tag:
- Output artifact path:
- `metadata.json` present:
- `metrics.json` present:
- `maps.npz` present:
- `report.md` present:
- Failure log checked:
- Scope lock checked:
  - no final fusion
  - no router/gating
  - no text anchor
  - no new Geo backbone
  - no diffusion REF/CFA
  - no test-set tuning

## Required Traceability Fields

Each run must preserve:

- config path and hash
- evaluation script path and hash
- random seed
- support IDs
- query IDs
- support shot
- support repeat
- eval resolution
- output directory
- timestamp
