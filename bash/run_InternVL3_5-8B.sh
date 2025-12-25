#!/bin/bash
# Bash script to run InternVL3_5-8B evaluation

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate food

# Set working directory
cd /root/autodl-tmp/food

# Run evaluation on cuda:0
nohup python src/eval_InternVL3_5-8B.py \
    --input food_datasets_1200/data/food_data_1200_samples.jsonl \
    --output output/InternVL3_5-8B_results.jsonl \
    --log logs/InternVL3_5-8B.log \
    --model_path models/OpenGVLab/InternVL3_5-8B \
    --device cuda:0 \
    --start_id 1 \
    --end_id 1208 \
    --save_interval 20 \
    > logs/InternVL3_5-8B_run.log 2>&1 &

echo "Started InternVL3_5-8B evaluation (PID: $!)"
echo $! > logs/InternVL3_5-8B.pid

