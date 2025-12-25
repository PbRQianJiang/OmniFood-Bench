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

nohup python -m src.bench.llama_3_2_11b_vision_instruct_bench \
  --input "${PROJECT_ROOT}/output/Llama-3.2-11B-Vision-Instruct_results.jsonl" \
  --output "${PROJECT_ROOT}/output/eval/Llama-3.2-11B-Vision-Instruct_results.jsonl" \
  --log-file "${LOG_DIR}/bench_Llama-3.2-11B-Vision-Instruct_internal.log" \
  --start-id "${START_ID}" \
  --end-id "${END_ID}" \
  --max-samples "${MAX_SAMPLES}" \
  --save-interval "${SAVE_INTERVAL}" \
  --max-consecutive-errors "${MAX_ERRORS}" \
  > "${LOG_DIR}/bench_Llama-3.2-11B-Vision-Instruct.log" 2>&1 &

echo $! > "${LOG_DIR}/bench_Llama-3.2-11B-Vision-Instruct.pid"
echo "Started Llama-3.2-11B-Vision-Instruct bench with PID $(cat "${LOG_DIR}/bench_Llama-3.2-11B-Vision-Instruct.pid")"


