#!/bin/bash
# Master script to run all model evaluations

API_ONLY=0
# Usage:
#   bash bash/run_all.sh           # run both API models and local GPU models
#   bash bash/run_all.sh --api-only  # run only the four API models (skip local GPU models)
for arg in "$@"; do
  case "$arg" in
    --api-only)
      API_ONLY=1
      shift
      ;;
    *)
      ;;
  esac
done

echo "======================================"
echo "Starting Food Dataset Evaluation"
echo "======================================"
echo ""

# Make all bash scripts executable
chmod +x bash/run_*.sh

# Run API-based models (can run in parallel)
echo "Starting API-based models..."
bash bash/run_gpt-5.1.sh
sleep 2
bash bash/run_gemini-3-pro.sh
sleep 2
bash bash/run_claude-3-5-sonnet.sh
sleep 2
bash bash/run_qwen3-vl-8b-instruct.sh
sleep 2

echo ""
echo "API-based models started."
echo ""

if [ "$API_ONLY" -eq 1 ]; then
  echo "API-only flag detected; skipping local models."
else
  # Run local models (always start; GPU/VRAM-related failures can be ignored in no-GPU mode)
  echo "Starting local models..."
  bash bash/run_InternVL3_5-8B.sh
  sleep 5  # Give InternVL time to load before starting Llama
  bash bash/run_Llama-3.2-11B-Vision-Instruct.sh
fi

echo ""
echo "======================================"
echo "All evaluations started!"
echo "======================================"
echo ""
echo "Check logs in ./logs/ directory"
echo "Check PIDs in ./logs/*.pid files"
echo ""
echo "To monitor progress:"
echo "  tail -f logs/gpt-5.1_run.log"
echo "  tail -f logs/gemini-3-pro_run.log"
echo "  tail -f logs/claude-3-5-sonnet_run.log"
echo "  tail -f logs/qwen3-vl-8b-instruct_run.log"
echo "  tail -f logs/InternVL3_5-8B_run.log"
echo "  tail -f logs/Llama-3.2-11B-Vision-Instruct_run.log"
echo ""
echo "To check running processes:"
echo "  ps aux | grep eval_"
echo ""

