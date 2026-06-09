# Feature-Level FCEA Probe

This folder is the first code path aligned with the revised paper story:
new-part transfer in RGB-structure anomaly detection should be evaluated as a
modality evidence reliability problem, using manufacturing features as the
transfer unit.

## What This Adds

- Weak or provided manufacturing feature labels per semantic pair.
- A feature-level reliability prior that avoids object-class inputs.
- A simple feature-conditioned evidence arbitration baseline.
- Diagnostic metrics for structure-region overtrust.
- Category-holdout and feature-holdout split support.

## Smoke Command

```powershell
python experiments\fcea_feature_level\run_feature_fcea.py `
  --semantic-pairs outputs\semantic_pair_minival\semantic_pairs.jsonl `
  --out-dir outputs\fcea_feature_level_smoke `
  --split-mode category_holdout `
  --holdout-categories rope tire
```

## Important Caveat

MVTec 3D-AD does not contain real machining feature annotations. This script can
use weak feature heuristics for public-data diagnostics, but the final paper
claim should use provided feature labels from the self-built closed-loop data.
