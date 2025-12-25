#!/usr/bin/env python3
"""
Convert food_data_1200_samples.json to JSONL format
"""
import json
import os

def convert_json_to_jsonl():
    input_file = "/root/autodl-tmp/food/food_datasets_1200/data/food_data_1200_samples.json"
    output_file = "/root/autodl-tmp/food/food_datasets_1200/data/food_data_1200_samples.jsonl"
    
    print(f"Reading from {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Writing to {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"Converted {len(data)} items to JSONL format")
    
    # Create copies for each model in output folder
    output_dir = "/root/autodl-tmp/food/output"
    os.makedirs(output_dir, exist_ok=True)
    
    models = [
        "gpt-4o",
        "gemini-3-pro",
        "claude-3-5-sonnet",
        "qwen3-vl-8b-instruct",
        "InternVL3_5-8B",
        "Llama-3.2-11B-Vision-Instruct"
    ]
    
    for model in models:
        output_path = os.path.join(output_dir, f"{model.replace('/', '_')}.jsonl")
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"Created {output_path}")

if __name__ == "__main__":
    convert_json_to_jsonl()

