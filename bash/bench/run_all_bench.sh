#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

START_ID="${1:-1}"
END_ID="${2:-1208}"
MAX_SAMPLES="${3:-0}"
SAVE_INTERVAL="${4:-20}"
MAX_ERRORS="${5:-5}"

"${SCRIPT_DIR}/run_claude_3_5_sonnet.sh" "${START_ID}" "${END_ID}" "${MAX_SAMPLES}" "${SAVE_INTERVAL}" "${MAX_ERRORS}"
"${SCRIPT_DIR}/run_gemini_3_pro.sh" "${START_ID}" "${END_ID}" "${MAX_SAMPLES}" "${SAVE_INTERVAL}" "${MAX_ERRORS}"
"${SCRIPT_DIR}/run_gpt_5_1.sh" "${START_ID}" "${END_ID}" "${MAX_SAMPLES}" "${SAVE_INTERVAL}" "${MAX_ERRORS}"
"${SCRIPT_DIR}/run_internvl3_5_8b.sh" "${START_ID}" "${END_ID}" "${MAX_SAMPLES}" "${SAVE_INTERVAL}" "${MAX_ERRORS}"
"${SCRIPT_DIR}/run_llama_3_2_11b_vision_instruct.sh" "${START_ID}" "${END_ID}" "${MAX_SAMPLES}" "${SAVE_INTERVAL}" "${MAX_ERRORS}"
"${SCRIPT_DIR}/run_qwen3_vl_8b_instruct.sh" "${START_ID}" "${END_ID}" "${MAX_SAMPLES}" "${SAVE_INTERVAL}" "${MAX_ERRORS}"

echo "All bench jobs have been dispatched with shared arguments."


