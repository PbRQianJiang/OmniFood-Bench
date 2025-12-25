#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MAPE (Mean Absolute Percentage Error) Calculation Script

This script recalculates portion_size and nutritional_profile errors using MAPE
instead of MAE, and generates Table 2 (Estimation Ability) in both TXT and MD formats.

MAPE formula: mean(|actual - predicted| / |actual|) * 100%
"""

import json
import os
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional


def load_jsonl(file_path: str) -> List[Dict]:
    """Load JSONL file and return list of dictionaries"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def parse_portion_string(s: str) -> Dict[str, float]:
    """Parse portion string to dict of {item: grams}"""
    if not s or not isinstance(s, str):
        return {}
    try:
        items = eval(s) if s.startswith('[') else json.loads(s)
        out = {}
        for item in items:
            if ':' in item:
                parts = item.split(':', 1)
                key = parts[0].strip()
                val_str = parts[1].strip().replace('g', '').replace('ml', '').strip()
                try:
                    out[key] = float(val_str)
                except ValueError:
                    pass
        return out
    except:
        return {}


def parse_nutrition_string(s: str) -> Dict[str, float]:
    """Parse nutritional profile string to dict"""
    if not s or not isinstance(s, str):
        return {}
    try:
        # Try to parse as JSON first (dict format like '{"fat_g":20.0,...}')
        data = json.loads(s)
        if isinstance(data, dict):
            return {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}
        
        # Otherwise try list format like '["fat_g: 20.0g", ...]'
        items = data if isinstance(data, list) else eval(s)
        out = {}
        for item in items:
            if ':' in item:
                parts = item.split(':', 1)
                key = parts[0].strip()
                val_str = parts[1].strip()
                # Remove units
                for unit in ['kcal', 'g', 'mg', 'μg']:
                    val_str = val_str.replace(unit, '')
                val_str = val_str.strip()
                try:
                    out[key] = float(val_str)
                except ValueError:
                    pass
        return out
    except:
        return {}


def calculate_mape(ground_truth: Dict[str, float], prediction: Dict[str, float]) -> Optional[float]:
    """
    Calculate Mean Absolute Percentage Error (MAPE)
    MAPE = mean(|actual - predicted| / |actual|) * 100%
    
    Returns None if ground_truth is empty or all ground truth values are zero
    """
    if not ground_truth:
        return None
    
    percentage_errors: List[float] = []
    for key, gt_val in ground_truth.items():
        if gt_val == 0:
            # Skip zero ground truth values to avoid division by zero
            continue
        pred_val = prediction.get(key, 0.0)
        percentage_error = abs(pred_val - gt_val) / abs(gt_val) * 100
        percentage_errors.append(percentage_error)
    
    if not percentage_errors:
        return None
    
    return sum(percentage_errors) / len(percentage_errors)


def calculate_mape_for_sample(sample: Dict) -> tuple[Optional[float], Optional[float]]:
    """Calculate MAPE for portion_size and nutritional_profile"""
    # Portion size MAPE
    gt_portion = parse_portion_string(sample.get("portion_size"))
    pred_portion = parse_portion_string(sample.get("output_portion_size"))
    portion_mape = calculate_mape(gt_portion, pred_portion)
    
    # Nutritional profile MAPE (excluding calories)
    gt_nutrition = parse_nutrition_string(sample.get("nutritional_profile"))
    pred_nutrition = parse_nutrition_string(sample.get("output_nutritional_profile"))
    
    gt_nutrition_no_cal = {k: v for k, v in gt_nutrition.items() if 'calorie' not in k.lower()}
    pred_nutrition_no_cal = {k: v for k, v in pred_nutrition.items() if 'calorie' not in k.lower()}
    nutrition_mape = calculate_mape(gt_nutrition_no_cal, pred_nutrition_no_cal)
    
    return portion_mape, nutrition_mape


def collect_mape_stats(model_name: str, data: List[Dict]) -> Dict:
    """
    Collect MAPE statistics for a single model
    
    Returns:
    {
        'estimation_ability_by_food_type': {
            'Homemade food': {'portion_size': mape, 'nutritional_profile': mape},
            'Restaurant food': {'portion_size': mape, 'nutritional_profile': mape},
            ...
        }
    }
    """
    # Determine sample limit based on model type
    closed_source_models = ['claude-3-5-sonnet', 'gemini-3-pro', 'gpt-5.1']
    if any(model.lower() in model_name.lower() for model in closed_source_models):
        sample_limit = 496
    else:
        sample_limit = 1208
    
    # Limit the data to the appropriate number of samples
    data = data[:min(sample_limit, len(data))]
    print(f"  Processing {model_name}: {len(data)} samples (limit: {sample_limit})")
    
    # Collect MAPE values by food type
    stats = defaultdict(lambda: {'portion_size': [], 'nutritional_profile': []})
    
    for item in data:
        food_type = item.get('food_type', 'Unknown')
        portion_mape, nutrition_mape = calculate_mape_for_sample(item)
        
        if portion_mape is not None:
            stats[food_type]['portion_size'].append(portion_mape)
        if nutrition_mape is not None:
            stats[food_type]['nutritional_profile'].append(nutrition_mape)
    
    # Aggregate by averaging
    aggregated = {}
    for food_type, metrics in stats.items():
        aggregated[food_type] = {
            'portion_size': sum(metrics['portion_size']) / len(metrics['portion_size']) if metrics['portion_size'] else None,
            'nutritional_profile': sum(metrics['nutritional_profile']) / len(metrics['nutritional_profile']) if metrics['nutritional_profile'] else None
        }
    
    return {'estimation_ability_by_food_type': aggregated}


def generate_table2_txt(all_stats: Dict[str, Dict]) -> str:
    """Generate Table 2 in TXT format"""
    FOOD_TYPES = ['Homemade food', 'Restaurant food', 'Packaged food', 'Raw vegetables and fruits']
    
    lines = []
    lines.append("=" * 150)
    lines.append("表2：估值能力（portion_size / nutritional_profile）- MAPE 计算")
    lines.append("=" * 150)
    lines.append("")
    lines.append("按食物类型分类，评测模型对份量大小和营养成分的估计能力（使用 MAPE 指标）。")
    lines.append("")
    
    # Header
    header = ["模型名称 / 指标".ljust(30)]
    for food_type in FOOD_TYPES:
        header.append(food_type.ljust(25))
    lines.append(" | ".join(header))
    lines.append("-" * 150)
    
    # Get all models
    all_models = sorted(all_stats.keys())
    
    def fmt(val):
        return f"{val:.2f}%" if val is not None else "N/A"
    
    # Each model
    for model in all_models:
        # portion_size row
        row_ps = [f"{model}".ljust(30)]
        for food_type in FOOD_TYPES:
            ea = all_stats[model].get("estimation_ability_by_food_type", {}).get(food_type, {})
            ps = fmt(ea.get("portion_size"))
            row_ps.append(f"PS: {ps}".ljust(25))
        lines.append(" | ".join(row_ps))
        
        # nutritional_profile row
        row_np = ["  (nutritional_profile)".ljust(30)]
        for food_type in FOOD_TYPES:
            ea = all_stats[model].get("estimation_ability_by_food_type", {}).get(food_type, {})
            np_val = fmt(ea.get("nutritional_profile"))
            row_np.append(f"NP: {np_val}".ljust(25))
        lines.append(" | ".join(row_np))
        lines.append("")
    
    lines.append("=" * 150)
    lines.append("注：PS=portion_size, NP=nutritional_profile")
    lines.append("MAPE (Mean Absolute Percentage Error) = mean(|actual - predicted| / |actual|) * 100%")
    lines.append("数值越小表示预测越准确")
    lines.append("闭源模型：gpt-5.1, gemini-3-pro, claude-3-5-sonnet, qwen3-vl-8b-instruct")
    lines.append("开源模型：InternVL3_5-8B, Llama-3.2-11B-Vision-Instruct")
    lines.append("=" * 150)
    
    return "\n".join(lines)


def generate_table2_md(all_stats: Dict[str, Dict]) -> str:
    """Generate Table 2 in Markdown format"""
    FOOD_TYPES = ['Homemade food', 'Restaurant food', 'Packaged food', 'Raw vegetables and fruits']
    
    lines = []
    lines.append("# 估值能力评测结果（MAPE）\n")
    lines.append("## 表2：估值能力（portion_size / nutritional_profile）\n")
    lines.append("按食物类型分类，评测模型对份量大小和营养成分的估计能力（使用 MAPE 指标）。\n")
    
    # Header
    header = ["模型名称 / 指标"]
    header.extend(FOOD_TYPES)
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    
    # Get all models
    all_models = sorted(all_stats.keys())
    
    def fmt(val):
        return f"{val:.2f}%" if val is not None else "N/A"
    
    # Each model
    for model in all_models:
        # portion_size row
        row_ps = [f"**{model}**<br>portion_size"]
        for food_type in FOOD_TYPES:
            ea = all_stats[model].get("estimation_ability_by_food_type", {}).get(food_type, {})
            ps = fmt(ea.get("portion_size"))
            row_ps.append(ps)
        lines.append("| " + " | ".join(row_ps) + " |")
        
        # nutritional_profile row
        row_np = ["nutritional_profile"]
        for food_type in FOOD_TYPES:
            ea = all_stats[model].get("estimation_ability_by_food_type", {}).get(food_type, {})
            np_val = fmt(ea.get("nutritional_profile"))
            row_np.append(np_val)
        lines.append("| " + " | ".join(row_np) + " |")
    
    lines.append("\n---\n")
    lines.append("**说明：**")
    lines.append("- **MAPE (Mean Absolute Percentage Error)**: mean(|actual - predicted| / |actual|) × 100%")
    lines.append("- **数值含义**: 百分比误差，数值越小表示预测越准确")
    lines.append("- **闭源模型**：gpt-5.1, gemini-3-pro, claude-3-5-sonnet, qwen3-vl-8b-instruct")
    lines.append("- **开源模型**：InternVL3_5-8B, Llama-3.2-11B-Vision-Instruct")
    lines.append("- portion_size 和 nutritional_profile 均使用 MAPE 计算")
    
    return "\n".join(lines)


def main():
    """Main function to calculate MAPE and generate outputs"""
    print("=" * 80)
    print("MAPE Calculation for Food Evaluation Results")
    print("=" * 80)
    
    # Define paths
    eval_dir = Path("/root/autodl-tmp/food/output/eval")
    output_dir = Path("/root/autodl-tmp/food/output/sum_up/MAPE")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Model files mapping
    model_files = {
        'gpt-5.1': 'gpt-5.1_results.jsonl',
        'gemini-3-pro': 'gemini-3-pro_results.jsonl',
        'claude-3-5-sonnet': 'claude-3-5-sonnet_results.jsonl',
        'qwen3-vl-8b-instruct': 'qwen3-vl-8b-instruct_results.jsonl',
        'InternVL3_5-8B': 'InternVL3_5-8B_results.jsonl',
        'Llama-3.2-11B-Vision-Instruct': 'Llama-3.2-11B-Vision-Instruct_results.jsonl'
    }
    
    # Collect MAPE stats for all models
    all_stats = {}
    print("\nProcessing models:")
    for model_name, filename in model_files.items():
        file_path = eval_dir / filename
        if file_path.exists():
            data = load_jsonl(str(file_path))
            stats = collect_mape_stats(model_name, data)
            all_stats[model_name] = stats
        else:
            print(f"  WARNING: {filename} not found, skipping {model_name}")
    
    # Save raw stats to JSON
    json_output = output_dir / "mape_stats.json"
    with open(json_output, 'w', encoding='utf-8') as f:
        json.dump(all_stats, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Saved MAPE stats to: {json_output}")
    
    # Generate TXT format
    txt_content = generate_table2_txt(all_stats)
    txt_output = output_dir / "table2_estimation_ability.txt"
    with open(txt_output, 'w', encoding='utf-8') as f:
        f.write(txt_content)
    print(f"✓ Saved TXT format to: {txt_output}")
    
    # Generate MD format
    md_content = generate_table2_md(all_stats)
    md_output = output_dir / "table2_estimation_ability.md"
    with open(md_output, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"✓ Saved MD format to: {md_output}")
    
    print("\n" + "=" * 80)
    print("MAPE calculation completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()

