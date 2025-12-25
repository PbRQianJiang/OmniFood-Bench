#!/bin/bash
# Script to download local models from ModelScope
# 从魔搭社区下载本地模型

echo "======================================"
echo "Downloading Local Models"
echo "======================================"
echo ""

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate food

# Set working directory
cd /root/autodl-tmp/food

# Create models directory
mkdir -p models/OpenGVLab
mkdir -p models/LLM-Research

echo "This will download approximately 15-20GB of model files."
echo "Please ensure you have enough disk space."
echo ""
read -p "Continue? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]
then
    echo "Download cancelled."
    exit 1
fi

echo ""
echo "======================================"
echo "Downloading InternVL3.5-8B..."
echo "======================================"
echo ""

modelscope download \
    --model OpenGVLab/InternVL3_5-8B \
    --local_dir ./models/OpenGVLab/InternVL3_5-8B

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ InternVL3.5-8B downloaded successfully"
else
    echo ""
    echo "✗ Failed to download InternVL3.5-8B"
    exit 1
fi

echo ""
echo "======================================"
echo "Downloading Llama-3.2-11B-Vision-Instruct..."
echo "======================================"
echo ""

modelscope download \
    --model LLM-Research/Llama-3.2-11B-Vision-Instruct \
    --local_dir ./models/LLM-Research/Llama-3.2-11B-Vision-Instruct

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Llama-3.2-11B-Vision-Instruct downloaded successfully"
else
    echo ""
    echo "✗ Failed to download Llama-3.2-11B-Vision-Instruct"
    exit 1
fi

echo ""
echo "======================================"
echo "Download Complete!"
echo "======================================"
echo ""
echo "Models saved to:"
echo "  - ./models/OpenGVLab/InternVL3_5-8B"
echo "  - ./models/LLM-Research/Llama-3.2-11B-Vision-Instruct"
echo ""
echo "You can now run local model evaluations:"
echo "  bash bash/run_InternVL3_5-8B.sh"
echo "  bash bash/run_Llama-3.2-11B-Vision-Instruct.sh"
echo ""