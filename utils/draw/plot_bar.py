#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bar Chart Visualization for Correlations

This script creates dual bar charts showing:
(a) Correlation between Portion (Basic) and Nutritional Profile (Estimation)
(b) Correlation between Nutritional Profile (Estimation) and Disease Suggestions (Advanced)
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# Model display names
MODEL_NAMES = {
    'claude-3-5-sonnet': 'claude-sonnet-4',
    'gemini-3-pro': 'gemini-3-flash',
    'gpt-5.1': 'gpt-5.1',
    'InternVL3_5-8B': 'InternVL3_5-8B',
    'Llama-3.2-11B-Vision-Instruct': 'Llama-3.2-11B-Vision',
    'qwen3-vl-8b-instruct': 'qwen3-vl-8B'
}


def rgb_to_hex(r, g, b):
    """Convert RGB to hex color"""
    return f'#{r:02x}{g:02x}{b:02x}'


def create_bar_chart(all_stats, output_path_pdf, output_path_png):
    """
    Create dual bar charts
    
    Args:
        all_stats: Dictionary containing all model statistics
        output_path_pdf: Path to save PDF
        output_path_png: Path to save PNG
    """
    # Setup matplotlib style
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.linewidth'] = 1.5
    plt.rcParams['font.size'] = 13
    plt.rcParams['font.weight'] = 'bold'
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titleweight'] = 'bold'
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=120)
    
    # Get all models sorted
    all_models = sorted(all_stats.keys())
    model_labels = [MODEL_NAMES.get(m, m) for m in all_models]
    
    x = np.arange(len(all_models))
    width = 0.35
    
    # Colors - RGB(255, 153, 3) and RGB(52, 167, 84)
    color_orange = rgb_to_hex(255, 153, 3)   # Orange
    color_green = rgb_to_hex(52, 167, 84)    # Green
    
    # ==================== Chart (a): Portion vs Nutritional Profile ====================
    portion_values = []
    nutrition_values = []
    
    for model_name in all_models:
        stats = all_stats[model_name]
        
        # Calculate average portion accuracy from basic ability
        portion_accs = []
        if 'basic_ability_by_food_type' in stats:
            for food_type, metrics in stats['basic_ability_by_food_type'].items():
                if 'portion' in metrics:
                    portion_accs.append(metrics['portion'])
        avg_portion = sum(portion_accs) / len(portion_accs) if portion_accs else 0.0
        
        # Calculate average nutritional profile accuracy (convert error to accuracy)
        nutrition_errs = []
        if 'estimation_ability_by_food_type' in stats:
            for food_type, metrics in stats['estimation_ability_by_food_type'].items():
                if 'nutritional_profile' in metrics:
                    nutrition_errs.append(metrics['nutritional_profile'])
        avg_nutrition_err = sum(nutrition_errs) / len(nutrition_errs) if nutrition_errs else 100.0
        avg_nutrition_acc = max(0, 100 - min(avg_nutrition_err, 100))
        
        portion_values.append(avg_portion)
        nutrition_values.append(avg_nutrition_acc)
    
    edge_color = 'black'
    
    # Plot bars with hatching pattern (////)
    rects1_a = ax1.bar(x - width/2, portion_values, width, label='Portion',
                       color=color_orange, edgecolor=edge_color, linewidth=1.5, 
                       hatch='////', zorder=3)
    rects2_a = ax1.bar(x + width/2, nutrition_values, width, label='Nutritional Profile',
                       color=color_green, edgecolor=edge_color, linewidth=1.5, zorder=3)
    
    ax1.set_ylabel('Accuracy (%)', fontweight='bold', fontsize=14)
    ax1.set_ylim(0, 100)
    ax1.set_title('(a)', fontsize=15, fontweight='bold', pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_labels, rotation=20, ha='right', fontsize=12, fontweight='bold')
    legend1 = ax1.legend(loc='upper right', frameon=True, edgecolor='black', 
                        fancybox=False, fontsize=12, framealpha=1)
    plt.setp(legend1.get_texts(), fontweight='bold')
    ax1.grid(True, linestyle='-', alpha=0.3, color='gray', zorder=0, linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis='both', labelsize=12, width=1.5)
    for spine in ax1.spines.values():
        spine.set_linewidth(1.5)
    
    # ==================== Chart (b): Nutritional Profile vs Disease Suggestions ====================
    disease_values = []
    
    for model_name in all_models:
        # Get disease prediction accuracy
        disease_acc = 0.0
        if model_name in all_stats:
            # Load from aggregated stats
            agg_file = Path("/root/autodl-tmp/food/output/sum_up/aggregated_stats.json")
            if agg_file.exists():
                with open(agg_file, 'r', encoding='utf-8') as f:
                    agg_stats = json.load(f)
                if model_name in agg_stats and 'advanced_ability' in agg_stats[model_name]:
                    disease_accs = list(agg_stats[model_name]['advanced_ability'].values())
                    disease_acc = sum(disease_accs) / len(disease_accs) if disease_accs else 0.0
        disease_values.append(disease_acc)
    
    # Plot bars with hatching pattern for first bar
    rects1_b = ax2.bar(x - width/2, nutrition_values, width, label='Nutritional Profile',
                       color=color_orange, edgecolor=edge_color, linewidth=1.5, 
                       hatch='////', zorder=3)
    rects2_b = ax2.bar(x + width/2, disease_values, width, label='Disease Suggestions',
                       color=color_green, edgecolor=edge_color, linewidth=1.5, zorder=3)
    
    ax2.set_ylabel('Accuracy (%)', fontweight='bold', fontsize=14)
    ax2.set_ylim(0, 100)
    ax2.set_title('(b)', fontsize=15, fontweight='bold', pad=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_labels, rotation=20, ha='right', fontsize=12, fontweight='bold')
    legend2 = ax2.legend(loc='upper right', frameon=True, edgecolor='black',
                        fancybox=False, fontsize=12, framealpha=1)
    plt.setp(legend2.get_texts(), fontweight='bold')
    ax2.grid(True, linestyle='-', alpha=0.3, color='gray', zorder=0, linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis='both', labelsize=12, width=1.5)
    for spine in ax2.spines.values():
        spine.set_linewidth(1.5)
    
    # Adjust layout and save
    plt.tight_layout()
    fig.savefig(output_path_pdf, format='pdf', dpi=300, bbox_inches='tight')
    fig.savefig(output_path_png, format='png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    # Setup paths
    project_root = Path("/root/autodl-tmp/food")
    data_dir = project_root / "output" / "sum_up"
    output_dir = project_root / "output" / "figure"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    food_type_stats_file = data_dir / "food_type_stats.json"
    
    if not food_type_stats_file.exists():
        print(f"❌ Data file not found: {food_type_stats_file}")
        print("   Please run collect_stats.py first!")
        return
    
    with open(food_type_stats_file, 'r', encoding='utf-8') as f:
        all_stats = json.load(f)
    
    print("📊 Creating bar charts for correlations...")
    
    # Create bar charts
    create_bar_chart(
        all_stats,
        output_dir / "bar_correlations.pdf",
        output_dir / "bar_correlations.png"
    )
    
    print("   ✅ Bar charts saved")
    print(f"\n🎉 Bar charts created successfully!")
    print(f"   Output directory: {output_dir}")


if __name__ == "__main__":
    main()
