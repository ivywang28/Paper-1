#!/usr/bin/env bash
set -euo pipefail

CATEGORY="${CATEGORY:-${1:-bagel}}"
SINGLE_INPUT_DIR="${SINGLE_INPUT_DIR:-outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe}"
DINOV2_CACHE="${DINOV2_CACHE:-outputs/residual_disentanglement_dinov2_surface_adapter_vfilter/feature_cache}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/workflow6_4_full_mvtec3d/categories}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${CATEGORY}}"
REPORT_PATH="${REPORT_PATH:-${OUTPUT_DIR}/report.md}"
SUPPORT_SHOTS="${SUPPORT_SHOTS:-1 3 5}"
SUPPORT_REPEATS="${SUPPORT_REPEATS:-3}"
EVAL_MAX_SIDES="${EVAL_MAX_SIDES:-320}"
SEED="${SEED:-0}"
RESUME="${RESUME:-1}"
FULL_CATEGORY="${FULL_CATEGORY:-1}"

if [[ "${RESUME}" == "1" && -f "${OUTPUT_DIR}/metrics.json" && -f "${OUTPUT_DIR}/maps.npz" ]]; then
  echo "[skip] ${CATEGORY}: existing metrics.json and maps.npz found"
  exit 0
fi

python -c "from pathlib import Path; Path(r'''${OUTPUT_DIR}''').mkdir(parents=True, exist_ok=True)"

cmd=(
  python -B workflows/workflow6_4_support_normal_residual_evidence.py
  --geo_cross_repair_validation
  --single_input_dir "${SINGLE_INPUT_DIR}"
  --dinov2_cache "${DINOV2_CACHE}"
  --output_dir "${OUTPUT_DIR}"
  --report_path "${REPORT_PATH}"
  --categories "${CATEGORY}"
  --support_repeats "${SUPPORT_REPEATS}"
  --seed "${SEED}"
)

if [[ "${FULL_CATEGORY}" == "1" ]]; then
  cmd+=(--full_benchmark)
else
  cmd+=(--extended_min_queries_per_category "${MIN_QUERIES_PER_CATEGORY:-5}")
fi

cmd+=(--eval_max_sides)
for side in ${EVAL_MAX_SIDES}; do
  cmd+=("${side}")
done

cmd+=(--support_shots)
for shot in ${SUPPORT_SHOTS}; do
  cmd+=("${shot}")
done

echo "[run] ${CATEGORY}: ${cmd[*]}"
"${cmd[@]}"

python -B scripts/eval_workflow6_4_outputs.py --output_dir "${OUTPUT_DIR}" --write > "${OUTPUT_DIR}/eval_summary.json"
