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

SCRIPT_RUNNER="${BASH:-bash}"
FAILURE_LOG="${RESULTS_DIR}/failure_log.jsonl"
RESULTS_DIR="${RESULTS_DIR}" python -c "import os; from pathlib import Path; root=Path(os.environ['RESULTS_DIR']); (root / 'categories').mkdir(parents=True, exist_ok=True); (root / 'logs').mkdir(parents=True, exist_ok=True); (root / 'failure_log.jsonl').write_text('', encoding='utf-8')"

for category in "${CATEGORIES[@]}"; do
  echo "[category] ${category}"
  LOG_PATH="${RESULTS_DIR}/logs/${category}.log"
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
    "${SCRIPT_RUNNER}" scripts/run_workflow6_4_single_category.sh > "${LOG_PATH}" 2>&1; then
    printf '{"category":"%s","stage":"run_category","reason":"command failed","log_path":"%s"}\n' "${category}" "${LOG_PATH}" >> "${FAILURE_LOG}"
    python -c "from pathlib import Path; p=Path(r'''${LOG_PATH}'''); lines=p.read_text(encoding='utf-8', errors='replace').splitlines() if p.exists() else []; print('\n'.join(lines[-20:]))" || true
  else
    python -c "from pathlib import Path; p=Path(r'''${LOG_PATH}'''); lines=p.read_text(encoding='utf-8', errors='replace').splitlines() if p.exists() else []; print('\n'.join(lines[-5:]))" || true
  fi
done

python -B scripts/collect_workflow6_4_tables.py \
  --results_dir "${RESULTS_DIR}" \
  --category_root "${RESULTS_DIR}/categories" \
  --categories "${CATEGORIES[@]}"

echo "[done] full benchmark artifacts are in ${RESULTS_DIR}"
