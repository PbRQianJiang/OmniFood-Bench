#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Line Chart Visualization for Portion Size Prediction vs Variety

This script creates dual line charts showing how portion size prediction accuracy
changes with increasing portion size variety for closed-source and open-source models.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# Color scheme
COLORS_CLOSED = {
    'claude-3-5-sonnet': '#1d73b6',  # Deep blue
    'gemini-3-pro': '#24a645',       # Green
    'gpt-5.1': '#f27830',            # Orange
}

COLORS_OPEN = {
    'InternVL3_5-8B': '#8768a6',     # Purple
    'Llama-3.2-11B-Vision-Instruct': '#bdbf32',  # Yellow-green
    'qwen3-vl-8b-instruct': '#6dc2d2'  # Cyan-blue
}

# Model display names
MODEL_NAMES = {
    'claude-3-5-sonnet': 'claude-sonnet-4',
    'gemini-3-pro': 'gemini-3-flash',
    'gpt-5.1': 'gpt-5.1',
    'InternVL3_5-8B': 'InternVL3_5-8B',
    'Llama-3.2-11B-Vision-Instruct': 'Llama-3.2-11B-Vision',
    'qwen3-vl-8b-instruct': 'qwen3-vl-8B'
}

# Marker styles
MARKERS = ['o', 's', '^', 'D', 'P', 'v']


def calculate_accuracy_trend(portion_errors, num_buckets=6):
    """
    Calculate accuracy trend by grouping errors into buckets
    
    Args:
        portion_errors: List of portion size errors
        num_buckets: Number of buckets to divide data into
    
    Returns:
        x_values: Bucket indices (representing increasing variety)
        y_values: Accuracy values for each bucket
    """
    if not portion_errors:
        return [], []
    
    # Sort errors
    sorted_errors = sorted(portion_errors)
    
    # Divide into buckets
    bucket_size = len(sorted_errors) // num_buckets
    if bucket_size == 0:
        bucket_size = 1
    
    x_values = []
    y_values = []
    
    for i in range(num_buckets):
        start_idx = i * bucket_size
        end_idx = start_idx + bucket_size if i < num_buckets - 1 else len(sorted_errors)
        
        if start_idx >= len(sorted_errors):
            break
        
        bucket_errors = sorted_errors[start_idx:end_idx]
        
        # Calculate accuracy: 100 - average_error (capped at 0-100)
        avg_error = sum(bucket_errors) / len(bucket_errors)
        accuracy = max(0, min(100, 100 - avg_error))
        
        x_values.append(i + 1)
        y_values.append(accuracy)
    
    return x_values, y_values


def create_line_chart(closed_data, open_data, output_path_pdf, output_path_png):
    """
    Create dual line charts for closed-source and open-source models
    
    Args:
        closed_data: Dictionary of closed-source model data
        open_data: Dictionary of open-source model data
        output_path_pdf: Path to save PDF
        output_path_png: Path to save PNG
    """
    # Setup matplotlib style
    plt.style.use('default')
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['axes.edgecolor'] = 'black'
    plt.rcParams['axes.linewidth'] = 1.2
    plt.rcParams['font.weight'] = 'bold'
    plt.rcParams['font.size'] = 22
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titleweight'] = 'bold'
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # ==================== Plot (a): Closed-source models ====================
    marker_idx = 0
    for model_name, errors in closed_data.items():
        display_name = MODEL_NAMES.get(model_name, model_name)
        x_vals, y_vals = calculate_accuracy_trend(errors, num_buckets=6)
        
        if x_vals and y_vals:
            color = COLORS_CLOSED.get(model_name, '#000000')
            marker = MARKERS[marker_idx % len(MARKERS)]
            
            ax1.plot(x_vals, y_vals, linewidth=3.0, color=color, marker=marker,
                    markersize=8.0, markerfacecolor=color, markeredgecolor=color,
                    markeredgewidth=2.0, alpha=1.0, label=display_name)
            marker_idx += 1
    
    ax1.set_xlabel('Portion Size Variety Level', fontsize=22, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=22, fontweight='bold')
    ax1.set_title('(a) Closed-source Models', fontsize=24, fontweight='bold', pad=15)
    ax1.legend(fontsize=14, frameon=True, framealpha=0.9)
    ax1.grid(False)
    ax1.tick_params(axis='both', labelsize=20)
    ax1.locator_params(axis='x', nbins=6)
    ax1.locator_params(axis='y', nbins=6)
    
    # ==================== Plot (b): Open-source models ====================
    marker_idx = 0
    for model_name, errors in open_data.items():
        display_name = MODEL_NAMES.get(model_name, model_name)
        x_vals, y_vals = calculate_accuracy_trend(errors, num_buckets=6)
        
        if x_vals and y_vals:
            color = COLORS_OPEN.get(model_name, '#000000')
            marker = MARKERS[marker_idx % len(MARKERS)]
            
            ax2.plot(x_vals, y_vals, linewidth=3.0, color=color, marker=marker,
                    markersize=8.0, markerfacecolor=color, markeredgecolor=color,
                    markeredgewidth=2.0, alpha=1.0, label=display_name)
            marker_idx += 1
    
    ax2.set_xlabel('Portion Size Variety Level', fontsize=22, fontweight='bold')
    ax2.set_ylabel('Accuracy (%)', fontsize=22, fontweight='bold')
    ax2.set_title('(b) Open-source Models', fontsize=24, fontweight='bold', pad=15)
    ax2.legend(fontsize=14, frameon=True, framealpha=0.9)
    ax2.grid(False)
    ax2.tick_params(axis='both', labelsize=20)
    ax2.locator_params(axis='x', nbins=6)
    ax2.locator_params(axis='y', nbins=6)
    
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
    portion_trends_file = data_dir / "portion_trends.json"
    
    if not portion_trends_file.exists():
        print(f"❌ Data file not found: {portion_trends_file}")
        print("   Please run collect_stats.py first!")
        return
    
    with open(portion_trends_file, 'r', encoding='utf-8') as f:
        portion_trends = json.load(f)
    
    print("📊 Creating line charts for portion size trends...")
    
    # Separate into closed-source and open-source models
    closed_source_models = ['claude-3-5-sonnet', 'gemini-3-pro', 'gpt-5.1']
    open_source_models = ['InternVL3_5-8B', 'Llama-3.2-11B-Vision-Instruct', 'qwen3-vl-8b-instruct']
    
    closed_data = {}
    open_data = {}
    
    for model_name, data in portion_trends.items():
        if model_name in closed_source_models:
            closed_data[model_name] = data.get('portion_size_errors', [])
        elif model_name in open_source_models:
            open_data[model_name] = data.get('portion_size_errors', [])
    
    # Create line charts
    create_line_chart(
        closed_data,
        open_data,
        output_dir / "line_portion_size_vs_variety.pdf",
        output_dir / "line_portion_size_vs_variety.png"
    )
    
    print("   ✅ Line charts saved")
    print(f"\n🎉 Line charts created successfully!")
    print(f"   Output directory: {output_dir}")


if __name__ == "__main__":
    main()
