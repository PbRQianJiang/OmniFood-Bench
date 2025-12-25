#!/bin/bash
# Bash script to run claude-3-5-sonnet evaluation

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate food

# Set working directory
cd /root/autodl-tmp/food

# Allow overriding model from environment
#MODEL_NAME="${CLAUDE_MODEL:-claude-sonnet-4-20250514}"
MODEL_NAME="${CLAUDE_MODEL:-claude-sonnet-4-20250514}"


# Run evaluation
nohup python src/eval_claude-3-5-sonnet.py \
    --input food_datasets_1200/data/food_data_1200_samples.jsonl \
    --output output/claude-3-5-sonnet_results.jsonl \
    --log logs/claude-3-5-sonnet.log \
    --model "${MODEL_NAME}" \
    --start_id 320 \
    --end_id 500 \
    --save_interval 20 \
    > logs/claude-3-5-sonnet_run.log 2>&1 &

echo "Started claude-3-5-sonnet evaluation (PID: $!)"
echo $! > logs/claude-3-5-sonnet.pid

