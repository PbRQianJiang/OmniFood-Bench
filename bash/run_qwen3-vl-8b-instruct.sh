#!/bin/bash
# Bash script to run qwen3-vl-8b-instruct evaluation

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate food

# Set working directory
cd /root/autodl-tmp/food

# Run evaluation
nohup python src/eval_qwen3-vl-8b-instruct.py \
    --input food_datasets_1200/data/food_data_1200_samples.jsonl \
    --output output/qwen3-vl-8b-instruct_results.jsonl \
    --log logs/qwen3-vl-8b-instruct.log \
    --model qwen3-vl-8b-instruct \
    --start_id 619 \
    --end_id 1208 \
    --save_interval 20 \
    > logs/qwen3-vl-8b-instruct_run.log 2>&1 &

echo "Started qwen3-vl-8b-instruct evaluation (PID: $!)"
echo $! > logs/qwen3-vl-8b-instruct.pid

