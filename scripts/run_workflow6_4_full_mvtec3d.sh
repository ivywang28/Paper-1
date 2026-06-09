#!/usr/bin/env bash
set -euo pipefail

RESULTS_DIR="${RESULTS_DIR:-results/workflow6_4_full_mvtec3d}"
SINGLE_INPUT_DIR="${SINGLE_INPUT_DIR:-outputs/residual_disentanglement_dinov2_singlelayer_surface_adapter_vfilter_probe}"
DINOV2_CACHE="${DINOV2_CACHE:-outputs/residual_disentanglement_dinov2_surface_adapter_vfilter/feature_cache}"
SUPPORT_SHOTS="${SUPPORT_SHOTS:-1 3 5}"
SUPPORT_REPEATS="${SUPPORT_REPEATS:-3}"
RESUME="${RESUME:-1}"
SEED="${SEED:-0}"

if [[ "${INCLUDE_192:-0}" == "1" ]]; then
  EVAL_MAX_SIDES="${EVAL_MAX_SIDES:-192 320}"
else
  EVAL_MAX_SIDES="${EVAL_MAX_SIDES:-320}"
fi

CATEGORIES=(
  bagel
  cable_gland
  carrot
  cookie
  dowel
  foam
  peach
  potato
  rope
  tire
)

mkdir -p "${RESULTS_DIR}/categories"
FAILURE_LOG="${RESULTS_DIR}/failure_log.jsonl"
: > "${FAILURE_LOG}"

for category in "${CATEGORIES[@]}"; do
  echo "[category] ${category}"
  if ! CATEGORY="${category}" \
    SINGLE_INPUT_DIR="${SINGLE_INPUT_DIR}" \
    DINOV2_CACHE="${DINOV2_CACHE}" \
    OUTPUT_ROOT="${RESULTS_DIR}/categories" \
    SUPPORT_SHOTS="${SUPPORT_SHOTS}" \
    SUPPORT_REPEATS="${SUPPORT_REPEATS}" \
    EVAL_MAX_SIDES="${EVAL_MAX_SIDES}" \
    RESUME="${RESUME}" \
    SEED="${SEED}" \
    FULL_CATEGORY=1 \
    bash scripts/run_workflow6_4_single_category.sh; then
    printf '{"category":"%s","stage":"run_category","reason":"command failed"}\n' "${category}" >> "${FAILURE_LOG}"
  fi
done

python -B scripts/collect_workflow6_4_tables.py \
  --results_dir "${RESULTS_DIR}" \
  --category_root "${RESULTS_DIR}/categories" \
  --categories "${CATEGORIES[@]}"

echo "[done] full benchmark artifacts are in ${RESULTS_DIR}"
