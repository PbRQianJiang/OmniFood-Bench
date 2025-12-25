#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
从 output/sum_up/ 下的 JSON 文件中读取数据，
生成3个表格：
1. 基础能力表（行是模型，列是食物类型，包含 cooking_method 和 portion）
2. 估值能力表（行是模型，列是食物类型，包含 portion_size 和 nutritional_profile）
3. 进阶能力表（行是模型，列是疾病类型，包含预测准确率）

输出到：
  - output/sum_up/to_read_format/summary_tables.txt
  - output/sum_up/to_read_format/summary_tables.md
"""

import json
from pathlib import Path
from typing import Dict, Any, List

# 当前脚本位于: output/sum_up/to_read_format
BASE_DIR = Path(__file__).resolve().parents[1]  # .../output/sum_up
OUT_DIR = BASE_DIR / "to_read_format"

# 模型分类（闭源 vs 开源）
CLOSED_SOURCE_MODELS = ["gpt-5.1", "gemini-3-pro", "claude-3-5-sonnet", "qwen3-vl-8b-instruct"]
OPEN_SOURCE_MODELS = ["InternVL3_5-8B", "Llama-3.2-11B-Vision-Instruct"]

# 食物类型顺序
FOOD_TYPES = ["Homemade food", "Restaurant food", "Packaged food", "Raw vegetables and fruits"]

# 疾病类型顺序
DISEASES = ["High Blood Lipids", "Obesity", "Chronic Kidney Disease", "Diabetes Mellitus"]


def load_json(filename: str) -> Dict[str, Any]:
    path = BASE_DIR / filename
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt(v: Any, digits: int = 2) -> str:
    """安全格式化数字，保留 digits 位小数"""
    if v is None:
        return "N/A"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def build_txt_tables(food_stats: Dict, disease_stats: Dict) -> str:
    lines = []
    lines.append("=" * 150)
    lines.append("多模型能力评测结果汇总")
    lines.append("=" * 150)
    lines.append("")
    
    # 获取所有模型并排序（闭源在前，开源在后）
    all_models = CLOSED_SOURCE_MODELS + OPEN_SOURCE_MODELS
    
    # ============ 表1：基础能力 ============
    lines.append("=" * 150)
    lines.append("表1：基础能力（cooking_method / portion）")
    lines.append("=" * 150)
    lines.append("")
    
    # 表头：模型名称 | 食物类型1 | 食物类型2 | ...
    header_parts = ["模型名称".ljust(30)]
    for food_type in FOOD_TYPES:
        header_parts.append(food_type.ljust(25))
    lines.append(" | ".join(header_parts))
    lines.append("-" * 150)
    
    # 每个模型
    for model in all_models:
        # cooking_method 行
        row_cm = [f"{model}".ljust(30)]
        for food_type in FOOD_TYPES:
            ba = food_stats[model].get("basic_ability_by_food_type", {}).get(food_type, {})
            cm = fmt(ba.get("cooking_method"))
            row_cm.append(f"CM: {cm}".ljust(25))
        lines.append(" | ".join(row_cm))
        
        # portion 行
        row_p = ["  (portion)".ljust(30)]
        for food_type in FOOD_TYPES:
            ba = food_stats[model].get("basic_ability_by_food_type", {}).get(food_type, {})
            p = fmt(ba.get("portion"))
            row_p.append(f"P:  {p}".ljust(25))
        lines.append(" | ".join(row_p))
        lines.append("")
    
    lines.append("")
    
    # ============ 表2：估值能力 ============
    lines.append("=" * 150)
    lines.append("表2：估值能力（portion_size / nutritional_profile）")
    lines.append("=" * 150)
    lines.append("")
    
    # 表头
    header_parts = ["模型名称".ljust(30)]
    for food_type in FOOD_TYPES:
        header_parts.append(food_type.ljust(25))
    lines.append(" | ".join(header_parts))
    lines.append("-" * 150)
    
    # 每个模型
    for model in all_models:
        # portion_size 行
        row_ps = [f"{model}".ljust(30)]
        for food_type in FOOD_TYPES:
            ea = food_stats[model].get("estimation_ability_by_food_type", {}).get(food_type, {})
            ps = fmt(ea.get("portion_size"))
            row_ps.append(f"PS: {ps}".ljust(25))
        lines.append(" | ".join(row_ps))
        
        # nutritional_profile 行
        row_np = ["  (nutritional_profile)".ljust(30)]
        for food_type in FOOD_TYPES:
            ea = food_stats[model].get("estimation_ability_by_food_type", {}).get(food_type, {})
            np_val = fmt(ea.get("nutritional_profile"))
            row_np.append(f"NP: {np_val}".ljust(25))
        lines.append(" | ".join(row_np))
        lines.append("")
    
    lines.append("")
    
    # ============ 表3：进阶能力（疾病预测） ============
    lines.append("=" * 150)
    lines.append("表3：进阶能力（疾病预测准确率 %）")
    lines.append("=" * 150)
    lines.append("")
    
    # 表头：模型名称 | 疾病1 | 疾病2 | ...
    header_parts = ["模型名称".ljust(30)]
    for disease in DISEASES:
        header_parts.append(disease.ljust(25))
    lines.append(" | ".join(header_parts))
    lines.append("-" * 150)
    
    # 每个模型
    for model in all_models:
        row = [model.ljust(30)]
        for disease in DISEASES:
            dp = disease_stats[model].get("disease_prediction", {}).get(disease)
            row.append(fmt(dp).ljust(25))
        lines.append(" | ".join(row))
    
    lines.append("")
    lines.append("=" * 150)
    lines.append("注：CM=cooking_method, P=portion, PS=portion_size, NP=nutritional_profile")
    lines.append("闭源模型：gpt-5.1, gemini-3-pro, claude-3-5-sonnet, qwen3-vl-8b-instruct")
    lines.append("开源模型：InternVL3_5-8B, Llama-3.2-11B-Vision-Instruct")
    lines.append("=" * 150)
    
    return "\n".join(lines)


def build_markdown_tables(food_stats: Dict, disease_stats: Dict) -> str:
    lines = []
    lines.append("# 多模型能力评测结果汇总\n")
    
    all_models = CLOSED_SOURCE_MODELS + OPEN_SOURCE_MODELS
    
    # ============ 表1：基础能力 ============
    lines.append("## 表1：基础能力（cooking_method / portion）\n")
    lines.append("按食物类型分类，评测模型对烹饪方法和份量的识别能力。\n")
    
    # 构建表头：模型名称 | 食物类型1 | 食物类型2 | ...
    header = ["模型名称 / 指标"] + FOOD_TYPES
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    
    # 每个模型
    for model in all_models:
        # cooking_method 行
        row_cm = [f"**{model}**<br>cooking_method"]
        for food_type in FOOD_TYPES:
            ba = food_stats[model].get("basic_ability_by_food_type", {}).get(food_type, {})
            cm = fmt(ba.get("cooking_method"))
            row_cm.append(cm)
        lines.append("| " + " | ".join(row_cm) + " |")
        
        # portion 行
        row_p = ["portion"]
        for food_type in FOOD_TYPES:
            ba = food_stats[model].get("basic_ability_by_food_type", {}).get(food_type, {})
            p = fmt(ba.get("portion"))
            row_p.append(p)
        lines.append("| " + " | ".join(row_p) + " |")
    
    lines.append("")
    
    # ============ 表2：估值能力 ============
    lines.append("## 表2：估值能力（portion_size / nutritional_profile）\n")
    lines.append("按食物类型分类，评测模型对份量大小和营养成分的估计能力。\n")
    
    # 构建表头
    header = ["模型名称 / 指标"] + FOOD_TYPES
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    
    # 每个模型
    for model in all_models:
        # portion_size 行
        row_ps = [f"**{model}**<br>portion_size"]
        for food_type in FOOD_TYPES:
            ea = food_stats[model].get("estimation_ability_by_food_type", {}).get(food_type, {})
            ps = fmt(ea.get("portion_size"))
            row_ps.append(ps)
        lines.append("| " + " | ".join(row_ps) + " |")
        
        # nutritional_profile 行
        row_np = ["nutritional_profile"]
        for food_type in FOOD_TYPES:
            ea = food_stats[model].get("estimation_ability_by_food_type", {}).get(food_type, {})
            np_val = fmt(ea.get("nutritional_profile"))
            row_np.append(np_val)
        lines.append("| " + " | ".join(row_np) + " |")
    
    lines.append("")
    
    # ============ 表3：进阶能力（疾病预测） ============
    lines.append("## 表3：进阶能力（疾病预测准确率）\n")
    lines.append("评测模型对特定疾病患者饮食建议的准确性（单位：%）。\n")
    
    # 构建表头：模型名称 | 疾病1 | 疾病2 | ...
    header = ["模型名称"] + DISEASES
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    
    # 每个模型
    for model in all_models:
        row = [f"**{model}**"]
        for disease in DISEASES:
            dp = disease_stats[model].get("disease_prediction", {}).get(disease)
            row.append(fmt(dp))
        lines.append("| " + " | ".join(row) + " |")
    
    lines.append("")
    lines.append("---\n")
    lines.append("**说明：**")
    lines.append("- **闭源模型**：gpt-5.1, gemini-3-pro, claude-3-5-sonnet, qwen3-vl-8b-instruct")
    lines.append("- **开源模型**：InternVL3_5-8B, Llama-3.2-11B-Vision-Instruct")
    lines.append("- cooking_method 和 portion 单位为准确率（%）")
    lines.append("- portion_size 单位为平均误差，nutritional_profile 单位为准确率（%）")
    
    return "\n".join(lines)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    food_stats = load_json("food_type_stats.json")
    disease_stats = load_json("disease_stats.json")
    
    # 生成内容
    txt_content = build_txt_tables(food_stats, disease_stats)
    md_content = build_markdown_tables(food_stats, disease_stats)
    
    # 写入文件
    txt_path = OUT_DIR / "summary_tables.txt"
    md_path = OUT_DIR / "summary_tables.md"
    
    txt_path.write_text(txt_content, encoding="utf-8")
    md_path.write_text(md_content, encoding="utf-8")
    
    print(f"✓ 已生成：{txt_path}")
    print(f"✓ 已生成：{md_path}")
    print(f"\n生成了3个表格：")
    print(f"  1. 基础能力表（行=模型，列=食物类型）")
    print(f"  2. 估值能力表（行=模型，列=食物类型）")
    print(f"  3. 进阶能力表（行=模型，列=疾病类型）")


if __name__ == "__main__":
    main()
