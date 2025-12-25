#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/root/autodl-tmp/food"
LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

if [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate food

START_ID="${1:-1}"
END_ID="${2:-0}"
MAX_SAMPLES="${3:-0}"
SAVE_INTERVAL="${4:-20}"
MAX_ERRORS="${5:-5}"

nohup python -m src.bench.qwen3_vl_8b_instruct_bench \
  --input "${PROJECT_ROOT}/output/qwen3-vl-8b-instruct_results.jsonl" \
  --output "${PROJECT_ROOT}/output/eval/qwen3-vl-8b-instruct_results.jsonl" \
  --log-file "${LOG_DIR}/bench_qwen3-vl-8b-instruct_internal.log" \
  --start-id "${START_ID}" \
  --end-id "${END_ID}" \
  --max-samples "${MAX_SAMPLES}" \
  --save-interval "${SAVE_INTERVAL}" \
  --max-consecutive-errors "${MAX_ERRORS}" \
  > "${LOG_DIR}/bench_qwen3-vl-8b-instruct.log" 2>&1 &

echo $! > "${LOG_DIR}/bench_qwen3-vl-8b-instruct.pid"
echo "Started qwen3-vl-8b-instruct bench with PID $(cat "${LOG_DIR}/bench_qwen3-vl-8b-instruct.pid")"


