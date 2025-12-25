#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script to verify sample limits for different models
"""

import json
from pathlib import Path

def check_sample_counts():
    """Check the number of samples in each model's result file"""
    
    project_root = Path("/root/autodl-tmp/food")
    eval_dir = project_root / "output" / "eval"
    
    # Define expected limits
    closed_source_models = ['claude-3-5-sonnet', 'gemini-3-pro', 'gpt-5.1']
    
    print("=" * 70)
    print("Sample Count Verification")
    print("=" * 70)
    print()
    
    jsonl_files = sorted(eval_dir.glob("*.jsonl"))
    
    for jsonl_file in jsonl_files:
        model_name = jsonl_file.stem.replace('_results', '')
        
        # Count lines in JSONL file
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            count = sum(1 for line in f if line.strip())
        
        # Determine expected limit
        is_closed_source = any(m in model_name.lower() for m in ['claude', 'gemini', 'gpt'])
        expected_limit = 496 if is_closed_source else 1208
        will_use = min(expected_limit, count)
        
        model_type = "Closed-source" if is_closed_source else "Open-source"
        
        print(f"Model: {model_name}")
        print(f"  Type:          {model_type}")
        print(f"  Available:     {count} samples")
        print(f"  Limit:         {expected_limit} samples")
        print(f"  Will use:      {will_use} samples")
        
        if count < expected_limit:
            print(f"  ⚠️  Warning: Only {count}/{expected_limit} samples available")
        else:
            print(f"  ✅ Sufficient samples")
        print()
    
    print("=" * 70)

if __name__ == "__main__":
    check_sample_counts()

