#!/bin/bash
# Bash script to run gpt-5.1 evaluation

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate food

# Set working directory
cd /root/autodl-tmp/food

# Run evaluation
nohup python src/eval_gpt-5.1.py \
    --input food_datasets_1200/data/food_data_1200_samples.jsonl \
    --output output/gpt-5.1_results.jsonl \
    --log logs/gpt-5.1.log \
    --model gpt-5.1 \
    --start_id 480 \
    --end_id 1208 \
    --save_interval 20 \
    > logs/gpt-5.1_run.log 2>&1 &

echo "Started gpt-5.1 evaluation (PID: $!)"
echo $! > logs/gpt-5.1.pid

