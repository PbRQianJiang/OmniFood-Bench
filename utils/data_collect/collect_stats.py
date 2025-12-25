#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data Collection Script for Food Evaluation Results

This script collects and organizes evaluation data from output/eval/*.jsonl files,
categorizing by model name and food type for downstream visualization tasks.
"""

import json
import os
from pathlib import Path
from collections import defaultdict
from typing import Dict, List
import numpy as np


def load_jsonl(file_path: str) -> List[Dict]:
    """Load JSONL file and return list of dictionaries"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def calculate_accuracy(values: List[float], threshold: float = 0.5) -> float:
    """Calculate accuracy based on threshold (values >= threshold are considered correct)"""
    if not values:
        return 0.0
    return sum(1 for v in values if v >= threshold) / len(values) * 100


def calculate_error_rate(values: List[float]) -> float:
    """Calculate average error rate (lower is better)"""
    if not values:
        return 0.0
    return sum(values) / len(values)


def count_portion_size_types(data: List[Dict]) -> int:
    """Count unique portion size types in the dataset"""
    portion_types = set()
    for item in data:
        if 'portion_size' in item and item['portion_size']:
            try:
                portions = json.loads(item['portion_size'].replace("'", '"'))
                for portion in portions:
                    # Extract the food item type (before the colon)
                    portion_types.add(portion.split(':')[0])
            except:
                pass
    return len(portion_types)


def collect_model_stats(model_name: str, data: List[Dict]) -> Dict:
    """
    Collect statistics for a single model
    
    Sample limits:
    - Closed-source models (claude, gemini, gpt): 496 samples
    - Open-source models (others): 1208 samples
    
    Returns a nested dictionary:
    {
        'basic_ability': {
            'Homemade food': {'cooking_method': acc, 'portion': acc},
            'Restaurant food': {'cooking_method': acc, 'portion': acc},
            ...
        },
        'estimation_ability': {
            'Homemade food': {'portion_size': error, 'nutritional_profile': error},
            ...
        },
        'advanced_ability': {
            'High Blood Lipids': acc,
            'Obesity': acc,
            'Chronic Kidney Disease': acc,
            'Diabetes Mellitus': acc
        },
        'portion_size_vs_types': {
            'num_types': int,
            'portion_size_accuracy': error_rate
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
    print(f"      Using {len(data)} samples (limit: {sample_limit})")
    
    stats = {
        'basic_ability': defaultdict(lambda: {'cooking_method': [], 'portion': []}),
        'estimation_ability': defaultdict(lambda: {'portion_size': [], 'nutritional_profile': []}),
        'advanced_ability': {
            'High Blood Lipids': [],
            'Obesity': [],
            'Chronic Kidney Disease': [],
            'Diabetes Mellitus': []
        },
        'portion_size_vs_types': {
            'num_types': 0,
            'portion_size_accuracy': []
        }
    }
    
    # Collect data by food_type
    for item in data:
        food_type = item.get('food_type', 'Unknown')
        
        # Basic ability: cooking_method (accuracy)
        if 'eval_cooking_method' in item:
            stats['basic_ability'][food_type]['cooking_method'].append(item['eval_cooking_method'])
        
        # Basic ability: portion (accuracy - using eval_portion_size as indicator)
        # We'll convert error to accuracy: if error < 50, consider it correct
        if 'eval_portion_size' in item:
            # Store raw values for portion accuracy calculation
            stats['basic_ability'][food_type]['portion'].append(item['eval_portion_size'])
        
        # Estimation ability: portion_size (error rate)
        if 'eval_portion_size' in item:
            stats['estimation_ability'][food_type]['portion_size'].append(item['eval_portion_size'])
        
        # Estimation ability: nutritional_profile (error rate)
        if 'eval_nutritional_profile' in item:
            stats['estimation_ability'][food_type]['nutritional_profile'].append(item['eval_nutritional_profile'])
        
        # Advanced ability: disease prediction
        if 'eval_Disease' in item:
            for disease, correct in item['eval_Disease'].items():
                if disease in stats['advanced_ability']:
                    stats['advanced_ability'][disease].append(correct)
    
    # Calculate portion size types
    stats['portion_size_vs_types']['num_types'] = count_portion_size_types(data)
    
    # Get all portion_size values for the trend analysis
    all_portion_errors = []
    for item in data:
        if 'eval_portion_size' in item:
            all_portion_errors.append(item['eval_portion_size'])
    stats['portion_size_vs_types']['portion_size_accuracy'] = all_portion_errors
    
    # Convert lists to aggregated values
    aggregated = {
        'basic_ability': {},
        'estimation_ability': {},
        'advanced_ability': {},
        'portion_size_vs_types': stats['portion_size_vs_types']
    }
    
    # Aggregate basic ability (accuracy as percentage)
    for food_type, metrics in stats['basic_ability'].items():
        aggregated['basic_ability'][food_type] = {
            'cooking_method': calculate_accuracy(metrics['cooking_method']),
            'portion': calculate_accuracy([1 if v < 50 else 0 for v in metrics['portion']])  # Convert error to binary accuracy
        }
    
    # Aggregate estimation ability (error rates)
    for food_type, metrics in stats['estimation_ability'].items():
        aggregated['estimation_ability'][food_type] = {
            'portion_size': calculate_error_rate(metrics['portion_size']),
            'nutritional_profile': calculate_error_rate(metrics['nutritional_profile'])
        }
    
    # Aggregate advanced ability (accuracy as percentage)
    for disease, values in stats['advanced_ability'].items():
        aggregated['advanced_ability'][disease] = calculate_accuracy(values) if values else 0.0
    
    return aggregated


def main():
    # Setup paths
    project_root = Path("/root/autodl-tmp/food")
    eval_dir = project_root / "output" / "eval"
    output_dir = project_root / "output" / "sum_up"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all JSONL files
    jsonl_files = list(eval_dir.glob("*.jsonl"))
    
    if not jsonl_files:
        print(f"⚠️  No JSONL files found in {eval_dir}")
        return
    
    print(f"📊 Found {len(jsonl_files)} model result files")
    
    # Collect stats for each model
    all_model_stats = {}
    
    for jsonl_file in jsonl_files:
        model_name = jsonl_file.stem.replace('_results', '')
        print(f"   Processing: {model_name}")
        
        # Load data
        data = load_jsonl(str(jsonl_file))
        
        # Collect statistics
        stats = collect_model_stats(model_name, data)
        all_model_stats[model_name] = stats
    
    # Save aggregated statistics
    output_file = output_dir / "aggregated_stats.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_model_stats, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Aggregated statistics saved to: {output_file}")
    
    # Create detailed breakdown by food_type for radar charts
    food_type_stats = {}
    for model_name, stats in all_model_stats.items():
        food_type_stats[model_name] = {
            'basic_ability_by_food_type': stats['basic_ability'],
            'estimation_ability_by_food_type': stats['estimation_ability']
        }
    
    output_file_detailed = output_dir / "food_type_stats.json"
    with open(output_file_detailed, 'w', encoding='utf-8') as f:
        json.dump(food_type_stats, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Food type statistics saved to: {output_file_detailed}")
    
    # Create disease prediction stats for bar charts
    disease_stats = {}
    for model_name, stats in all_model_stats.items():
        disease_stats[model_name] = {
            'disease_prediction': stats['advanced_ability'],
            'nutritional_profile': {}
        }
        # Average nutritional profile across all food types
        nutritional_values = []
        for food_type, metrics in stats['estimation_ability'].items():
            nutritional_values.append(metrics['nutritional_profile'])
        disease_stats[model_name]['nutritional_profile']['avg'] = (
            sum(nutritional_values) / len(nutritional_values) if nutritional_values else 0.0
        )
    
    output_file_disease = output_dir / "disease_stats.json"
    with open(output_file_disease, 'w', encoding='utf-8') as f:
        json.dump(disease_stats, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Disease prediction statistics saved to: {output_file_disease}")
    
    # Create portion size vs types data for line charts
    portion_trends = {}
    for model_name, stats in all_model_stats.items():
        portion_trends[model_name] = {
            'num_portion_types': stats['portion_size_vs_types']['num_types'],
            'portion_size_errors': stats['portion_size_vs_types']['portion_size_accuracy']
        }
        
        # Calculate average error as accuracy metric (lower error = higher accuracy)
        errors = stats['portion_size_vs_types']['portion_size_accuracy']
        if errors:
            # Convert errors to accuracy: accuracy = 100 - min(error, 100)
            accuracies = [max(0, 100 - min(e, 100)) for e in errors]
            portion_trends[model_name]['portion_size_accuracy'] = sum(accuracies) / len(accuracies)
        else:
            portion_trends[model_name]['portion_size_accuracy'] = 0.0
    
    output_file_portion = output_dir / "portion_trends.json"
    with open(output_file_portion, 'w', encoding='utf-8') as f:
        json.dump(portion_trends, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Portion size trends saved to: {output_file_portion}")
    
    # Print summary
    print("\n" + "="*60)
    print("📈 Statistics Summary")
    print("="*60)
    for model_name in all_model_stats.keys():
        print(f"\n{model_name}:")
        stats = all_model_stats[model_name]
        
        # Print basic ability summary
        if stats['basic_ability']:
            avg_cooking = np.mean([v['cooking_method'] for v in stats['basic_ability'].values()])
            avg_portion = np.mean([v['portion'] for v in stats['basic_ability'].values()])
            print(f"  Basic Ability - Cooking Method: {avg_cooking:.2f}%, Portion: {avg_portion:.2f}%")
        
        # Print estimation ability summary
        if stats['estimation_ability']:
            avg_portion_err = np.mean([v['portion_size'] for v in stats['estimation_ability'].values()])
            avg_nutrition_err = np.mean([v['nutritional_profile'] for v in stats['estimation_ability'].values()])
            print(f"  Estimation Ability - Portion Size Error: {avg_portion_err:.2f}, Nutrition Error: {avg_nutrition_err:.2f}")
        
        # Print advanced ability summary
        if stats['advanced_ability']:
            avg_disease = np.mean(list(stats['advanced_ability'].values()))
            print(f"  Advanced Ability - Disease Prediction: {avg_disease:.2f}%")
    
    print("\n" + "="*60)
    print("🎉 Data collection complete!")
    print("="*60)


if __name__ == "__main__":
    main()

