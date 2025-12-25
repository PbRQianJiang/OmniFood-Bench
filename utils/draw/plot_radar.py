#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Radar Chart Visualization for Basic and Estimation Abilities

This script creates 8-dimensional radar charts for:
1. Basic Ability (cooking_method, portion across 4 food types)
2. Estimation Ability (portion_size, nutritional_profile across 4 food types)
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# Color scheme - RGB values converted to hex
COLORS = {
    'gpt-5.1': '#7378e2',                      # RGB(115, 120, 226)
    'gemini-3-flash': '#c12446',               # RGB(193, 36, 70)
    'claude-sonnet-4': '#87d6c1',              # RGB(135, 214, 193)
    'qwen3-vl-8B': '#7497d9',                  # RGB(116, 151, 217)
    'InternVL3_5-8B': '#e9cc8b',               # RGB(233, 204, 139)
    'Llama-3.2-11B-Vision': '#7fa47a'          # RGB(127, 164, 122)
}

# Model display names mapping
MODEL_NAMES = {
    'claude-3-5-sonnet': 'claude-sonnet-4',
    'gemini-3-pro': 'gemini-3-flash',
    'gpt-5.1': 'gpt-5.1',
    'InternVL3_5-8B': 'InternVL3_5-8B',
    'Llama-3.2-11B-Vision-Instruct': 'Llama-3.2-11B-Vision',
    'qwen3-vl-8b-instruct': 'qwen3-vl-8B'
}


def transform_value_for_plot(value):
    """
    Transform values to emphasize differences in 80-100 range
    Using piecewise linear transformation:
    - 0-80: maps to 0-0.8 (linear)
    - 80-100: maps to 0.8-1.0 (compressed by half)
    """
    if value <= 80:
        return value / 100.0
    else:
        # Map 80-100 to 0.8-0.9 (half the original range)
        return 0.8 + (value - 80) / 200.0


def inverse_transform_for_labels(normalized_value):
    """Inverse transform for label display"""
    if normalized_value <= 0.8:
        return normalized_value * 100
    else:
        return 80 + (normalized_value - 0.8) * 200


def create_radar_chart(data_dict, title, labels, output_path_pdf, output_path_png):
    """
    Create a radar chart with enhanced styling
    
    Args:
        data_dict: Dictionary mapping model names to data values (8 dimensions)
        title: Chart title
        labels: List of 8 labels for each dimension
        output_path_pdf: Path to save PDF
        output_path_png: Path to save PNG
    """
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['font.size'] = 13
    plt.rcParams['font.weight'] = 'bold'
    
    fig = plt.figure(figsize=(10, 8), facecolor='#FFFFFF')
    # Adjusted margins: move legend closer to plot
    fig.subplots_adjust(left=0.1, right=0.72, top=0.95, bottom=0.05)
    
    ax = fig.add_subplot(111, polar=True)
    
    # Setup angles for 8 dimensions
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    angles_closed = np.concatenate((angles, [angles[0]]))
    
    lines = []
    
    # Plot each model
    for model_name, values in data_dict.items():
        # Map to display name
        display_name = MODEL_NAMES.get(model_name, model_name)
        
        # Ensure values are numpy array and handle NaN
        values_array = np.array(values)
        values_array = np.nan_to_num(values_array, nan=0.0)
        
        # Apply transform to emphasize differences in high range
        values_transformed = np.array([transform_value_for_plot(v) for v in values_array])
        values_closed = np.concatenate((values_transformed, [values_transformed[0]]))
        
        # Get color
        color = COLORS.get(display_name, '#000000')
        
        # Plot with thicker lines
        line, = ax.plot(angles_closed, values_closed, 
                       linewidth=2.5, color=color, label=display_name,
                       marker='o', markersize=6)
        lines.append(line)
        ax.fill(angles_closed, values_closed, alpha=0.15, color=color)
    
    # Setup radial grid with transformed ticks
    r_tick_values = [20, 40, 60, 80, 90, 100]
    r_tick_positions = [transform_value_for_plot(v) for v in r_tick_values]
    ax.set_rgrids(r_tick_positions, labels=[str(int(v)) for v in r_tick_values], 
                  color='gray', fontsize=11, fontweight='bold')
    ax.set_ylim(0, transform_value_for_plot(100))
    
    # Setup angular labels with larger font
    ax.set_thetagrids(angles * 180 / np.pi, labels, fontsize=14, fontweight='bold')
    
    # Style the polar plot
    ax.spines['polar'].set_linewidth(1.5)
    ax.grid(True, linewidth=1.2, alpha=0.5)
    
    # Add title at bottom
    ax.set_title(title, fontsize=15, fontweight='bold', loc="center", y=-0.12)
    
    # Add legend - moved closer to the plot
    legend = ax.legend(handles=lines, loc='upper left', bbox_to_anchor=(1.08, 1.05),
                      frameon=True, shadow=False, framealpha=0.95,
                      fontsize=12, edgecolor='black', fancybox=False, 
                      labelspacing=0.8, borderpad=0.8, handlelength=2.5)
    plt.setp(legend.get_texts(), fontweight='bold')
    
    # Save figures
    plt.savefig(output_path_pdf, format='pdf', dpi=300, bbox_inches='tight', pad_inches=0.2)
    plt.savefig(output_path_png, format='png', dpi=300, bbox_inches='tight', pad_inches=0.2)
    plt.close()


def main():
    # Setup paths
    project_root = Path("/root/autodl-tmp/food")
    data_dir = project_root / "output" / "sum_up"
    output_dir = project_root / "output" / "figure"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load aggregated statistics
    aggregated_stats_file = data_dir / "aggregated_stats.json"
    
    if not aggregated_stats_file.exists():
        print(f"❌ Data file not found: {aggregated_stats_file}")
        print("   Please run collect_stats.py first!")
        return
    
    with open(aggregated_stats_file, 'r', encoding='utf-8') as f:
        aggregated_stats = json.load(f)
    
    print("📊 Creating radar charts...")
    
    # Define food types (4 categories) - explicitly filter out "Others"
    food_types = ['Homemade food', 'Restaurant food', 'Packaged food', 'Raw vegetables and fruits']
    
    # ==================== Basic Ability Radar Chart ====================
    print("   Creating basic ability radar chart...")
    
    # Create 8 dimensions: food_type x element (cooking_method, portion)
    basic_labels = []
    for ft in food_types:
        # Abbreviate food types for better display
        ft_short = ft.replace(' food', '').replace(' vegetables and fruits', ' V&F')
        basic_labels.append(f'{ft_short}\nCooking')
        basic_labels.append(f'{ft_short}\nPortion')
    
    basic_data = {}
    for model_name, stats in aggregated_stats.items():
        values = []
        for ft in food_types:
            if ft in stats.get('basic_ability', {}):
                cooking = stats['basic_ability'][ft].get('cooking_method', 0.0)
                portion = stats['basic_ability'][ft].get('portion', 0.0)
                values.append(cooking)
                values.append(portion)
                print(f"   {model_name} - {ft}: cooking={cooking:.2f}, portion={portion:.2f}")
            else:
                values.extend([0.0, 0.0])  # Missing data
                print(f"   {model_name} - {ft}: MISSING DATA")
        basic_data[model_name] = values
    
    create_radar_chart(
        basic_data,
        "Basic Ability",
        basic_labels,
        output_dir / "radar_basic_ability.pdf",
        output_dir / "radar_basic_ability.png"
    )
    
    print("   ✅ Basic ability radar chart saved")
    
    # ==================== Estimation Ability Radar Chart ====================
    print("   Creating estimation ability radar chart...")
    
    # Create 8 dimensions: food_type x element (portion_size, nutritional_profile)
    estimation_labels = []
    for ft in food_types:
        ft_short = ft.replace(' food', '').replace(' vegetables and fruits', ' V&F')
        estimation_labels.append(f'{ft_short}\nPortion Size')
        estimation_labels.append(f'{ft_short}\nNutrition')
    
    estimation_data = {}
    for model_name, stats in aggregated_stats.items():
        values = []
        for ft in food_types:
            if ft in stats.get('estimation_ability', {}):
                # Get error values
                portion_error = stats['estimation_ability'][ft].get('portion_size', 500.0)
                nutrition_error = stats['estimation_ability'][ft].get('nutritional_profile', 100.0)
                
                # Convert portion_size error to score using log scale for large errors
                # Score = 100 / (1 + error/50) - this gives reasonable scores even for large errors
                portion_score = 100.0 / (1 + portion_error / 50.0)
                
                # For nutritional_profile, use simpler conversion as errors are smaller
                nutrition_score = max(0, 100 - min(nutrition_error, 100))
                
                values.append(portion_score)
                values.append(nutrition_score)
                print(f"   {model_name} - {ft}: portion_score={portion_score:.2f} (error={portion_error:.1f}), nutrition_score={nutrition_score:.2f} (error={nutrition_error:.1f})")
            else:
                values.extend([0.0, 0.0])  # Missing data
                print(f"   {model_name} - {ft}: MISSING DATA")
        estimation_data[model_name] = values
    
    create_radar_chart(
        estimation_data,
        "Estimation Ability",
        estimation_labels,
        output_dir / "radar_estimation_ability.pdf",
        output_dir / "radar_estimation_ability.png"
    )
    
    print("   ✅ Estimation ability radar chart saved")
    
    print("\n🎉 Radar charts created successfully!")
    print(f"   Output directory: {output_dir}")


if __name__ == "__main__":
    main()
