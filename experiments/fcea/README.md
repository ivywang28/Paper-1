# FCEA Minimal Feasibility Module

This folder implements a small proof-of-path version of Feature-Conditioned
Evidence Arbitration (FCEA). It is meant to test whether modality arbitration
has signal before building a full pixel-level model.

## Files

- `fcea_router.py`: PyTorch MLP router. Inputs summary evidence features and
  outputs soft weights for RGB, geometry, and shared-fusion evidence.
- `run_fcea_summary.py`: CLI experiment over `semantic_pairs.jsonl`. It trains
  the router, runs baselines, and writes metrics/predictions.

## Smoke Commands

Random split:

```powershell
python experiments\fcea\run_fcea_summary.py `
  --semantic-pairs outputs\semantic_pair_minival\semantic_pairs.jsonl `
  --out-dir outputs\fcea_summary_smoke `
  --epochs 80 --batch-size 64 --seed 0 --cpu
```

Category holdout:

```powershell
python experiments\fcea\run_fcea_summary.py `
  --semantic-pairs outputs\semantic_pair_minival\semantic_pairs.jsonl `
  --out-dir outputs\fcea_summary_category_holdout `
  --split-mode category_holdout `
  --holdout-categories rope tire `
  --epochs 80 --batch-size 64 --seed 0 --cpu
```

## Important Caveat

The current router is trained on oracle-best routes computed from patch AUROC.
This is a feasibility scaffold, not the final deployable method. The next
technical step is to replace oracle route supervision with synthetic
modality-specific perturbations and normal-region reliability estimates.
