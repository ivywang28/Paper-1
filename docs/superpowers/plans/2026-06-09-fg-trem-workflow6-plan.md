# FG-TREM Workflow 6.0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a unified FG-TREM workflow that outputs aligned `H_rgb`, `H_geo`, and `H_cross` residual maps without final fusion.

**Architecture:** Reuse existing real-data loaders, P-LSRE geometry code, and support-only correspondence modules. Add thin modules for token banking, residual heads, metrics, and fixed model-selection reporting.

**Tech Stack:** Python, NumPy, PIL, existing MVTec3D/cache loaders, existing metrics and P-LSRE modules.

---

### Task 1: Tests

**Files:**
- Create: `tests/test_workflow6_0_fg_trem_model_pool.py`

- [ ] Write tests for aligned token bank outputs, RGB/Geo/Cross residual heads, fixed selection protocol, and smoke output files.
- [ ] Run `python -m pytest tests\test_workflow6_0_fg_trem_model_pool.py -q` and confirm the missing modules fail first.

### Task 2: Core Modules

**Files:**
- Create: `modules/fg_trem_token_bank.py`
- Create: `modules/rgb_foundation_residual_head.py`
- Create: `modules/local_surface_tokenizer_pool.py`
- Create: `modules/geo_surface_residual_head.py`
- Create: `modules/geo_peak_decoder.py`
- Create: `modules/cross_relation_tokenizer_pool.py`
- Create: `modules/cross_correspondence_residual_head.py`
- Create: `modules/tri_residual_memory.py`
- Create: `modules/tri_residual_metrics.py`
- Create: `modules/model_selection_protocol.py`

- [ ] Implement geometry/RGB/cross feature-level memories with support-only calibration.
- [ ] Keep `H_cross` relation-token based; do not use `H_rgb` or `H_geo` heatmaps as inputs.

### Task 3: Workflow

**Files:**
- Create: `workflows/workflow6_0_fg_trem_model_pool.py`
- Create: `configs/workflow6_0_fg_trem_model_pool.yaml`
- Create: `scripts/run_workflow6_0_fg_trem_model_pool.py`

- [ ] Add synthetic smoke only for path verification.
- [ ] Add real-data mode that reads the existing residual manifest, support IDs, RGB features when available, and raw RGB-D/XYZ from the real dataset path.
- [ ] Save all requested CSV/report files and visualizations.

### Task 4: Verification

- [ ] Run Workflow 6.0 tests.
- [ ] Run existing related tests for 4.6 and cross modules.
- [ ] Run synthetic smoke.
- [ ] Sync verified files to `E:\2026\Paper-1`.
- [ ] Run E-drive tests and smoke.
