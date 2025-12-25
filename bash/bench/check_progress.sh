#!/usr/bin/env bash
# Check benchmark progress for all models

echo "========================================"
echo "Benchmark Progress Monitor"
echo "========================================"
echo ""

for model in claude-3-5-sonnet gemini-3-pro gpt-5.1 InternVL3_5-8B Llama-3.2-11B-Vision-Instruct qwen3-vl-8b-instruct; do
    echo "--- $model ---"
    
    # Check if process is running
    if pgrep -f "src.bench.${model//-/_}_bench" > /dev/null; then
        echo "Status: ✓ Running"
    else
        echo "Status: ✗ Not running"
    fi
    
    # Count processed samples
    output_file="/root/autodl-tmp/food/output/eval/${model}_results.jsonl"
    if [ -f "$output_file" ]; then
        count=$(wc -l < "$output_file")
        echo "Samples: $count / 1208"
    else
        echo "Samples: 0 / 1208"
    fi
    
    # Show last log entry
    log_file="/root/autodl-tmp/food/logs/bench_${model}_internal.log"
    if [ -f "$log_file" ]; then
        last_entry=$(tail -1 "$log_file" | grep -E "(Saved|processed)" | head -1)
        if [ -n "$last_entry" ]; then
            echo "Latest: $last_entry"
        fi
    fi
    
    echo ""
done

echo "========================================"
echo "To view detailed logs:"
echo "  tail -f /root/autodl-tmp/food/logs/bench_<model>_internal.log"
echo "========================================"

