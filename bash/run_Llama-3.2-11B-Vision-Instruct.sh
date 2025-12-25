#!/bin/bash
# Bash script to run Llama-3.2-11B-Vision-Instruct evaluation

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate food

# Set working directory
cd /root/autodl-tmp/food

# Run evaluation on cuda:0 (single-GPU setup)
nohup python src/eval_Llama-3.2-11B-Vision-Instruct.py \
    --input food_datasets_1200/data/food_data_1200_samples.jsonl \
    --output output/Llama-3.2-11B-Vision-Instruct_results.jsonl \
    --log logs/Llama-3.2-11B-Vision-Instruct.log \
    --model_path models/LLM-Research/Llama-3.2-11B-Vision-Instruct \
    --device cuda:0 \
    --start_id 1 \
    --end_id 1208 \
    --save_interval 20 \
    > logs/Llama-3.2-11B-Vision-Instruct_run.log 2>&1 &

echo "Started Llama-3.2-11B-Vision-Instruct evaluation (PID: $!)"
echo $! > logs/Llama-3.2-11B-Vision-Instruct.pid

