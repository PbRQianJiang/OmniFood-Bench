#!/bin/bash
# Bash script to run gemini-3-pro evaluation

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate food

# Set working directory
cd /root/autodl-tmp/food

# Allow overriding model from environment
MODEL_NAME="${GEMINI_MODEL:-gemini-3-flash-preview}"

# Run evaluation
nohup python src/eval_gemini-3-pro.py \
    --input food_datasets_1200/data/food_data_1200_samples.jsonl \
    --output output/gemini-3-pro_results.jsonl \
    --log logs/gemini-3-pro.log \
    --model "${MODEL_NAME}" \
    --start_id 380 \
    --end_id 500 \
    --save_interval 20 \
    > logs/gemini-3-pro_run.log 2>&1 &

echo "Started gemini-3-pro evaluation (PID: $!)"
echo $! > logs/gemini-3-pro.pid

