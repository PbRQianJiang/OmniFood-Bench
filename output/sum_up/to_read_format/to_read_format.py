#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
从 output/sum_up/food_type_stats.json 中读取数据，
按“食物类型/烹饪类别”（Homemade food / Restaurant food 等）整理成
便于阅读的 TXT 和 Markdown 格式，输出到：
  - output/sum_up/to_read_format/summary_by_cooking_method.txt
  - output/sum_up/to_read_format/summary_by_cooking_method.md
"""

import json
from pathlib import Path
from typing import Dict, Any

# 当前脚本位于: output/sum_up/to_read_format
# 上一级目录就是: output/sum_up
BASE_DIR = Path(__file__).resolve().parents[1]  # .../output/sum_up
OUT_DIR = BASE_DIR / "to_read_format"


def load_json(filename: str) -> Dict[str, Any]:
    path = BASE_DIR / filename
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt(v: Any, digits: int = 2) -> str:
    """安全格式化数字，保留 digits 位小数；非数字则直接转字符串。"""
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def build_txt(food_stats: Dict[str, Any]) -> str:
    lines = []
    lines.append("按食物类型（烹饪类别）整理的多模型表现概览")
    lines.append("（主要关注：cooking_method，辅以 portion / portion_size / nutritional_profile）")
    lines.append("======================================================================")
    lines.append("")

    models = sorted(food_stats.keys())

    # 取一个模型的结构，抽取所有食物类型名称
    sample_model = next(iter(food_stats.values()))
    food_types = list(sample_model["basic_ability_by_food_type"].keys())

    for food_type in food_types:
        lines.append("=" * 70)
        lines.append(f"食物类型 / 烹饪类别：{food_type}")
        lines.append("=" * 70)
        lines.append("")

        # 基本能力：cooking_method / portion
        lines.append("[1] 基本能力（cooking_method / portion）")
        for model in models:
            m_data = food_stats[model]
            ba = m_data.get("basic_ability_by_food_type", {}).get(food_type, {})
            cm = ba.get("cooking_method", None)
            portion = ba.get("portion", None)
            lines.append(
                f"- {model}: "
                f"cooking_method = {fmt(cm)} , "
                f"portion = {fmt(portion)}"
            )
        lines.append("")

        # 估计能力：portion_size / nutritional_profile
        lines.append("[2] 估计能力（portion_size / nutritional_profile）")
        for model in models:
            m_data = food_stats[model]
            ea = m_data.get("estimation_ability_by_food_type", {}).get(food_type, {})
            ps = ea.get("portion_size", None)
            np_ = ea.get("nutritional_profile", None)
            lines.append(
                f"- {model}: "
                f"portion_size = {fmt(ps)} , "
                f"nutritional_profile = {fmt(np_)}"
            )
        lines.append("")
        lines.append("")

    return "\n".join(lines)


def build_markdown(food_stats: Dict[str, Any]) -> str:
    lines = []
    lines.append("# 按烹饪类别/食物类型整理的多模型表现概览\n")
    lines.append("主要使用 `food_type_stats.json` 中的数据：")
    lines.append("- **basic_ability_by_food_type**: 包含 `cooking_method` 与 `portion`")
    lines.append("- **estimation_ability_by_food_type**: 包含 `portion_size` 与 `nutritional_profile`")
    lines.append("")

    models = sorted(food_stats.keys())
    sample_model = next(iter(food_stats.values()))
    food_types = list(sample_model["basic_ability_by_food_type"].keys())

    # Markdown 表头构造函数
    def table_header(cols):
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        return [header, sep]

    for food_type in food_types:
        lines.append(f"## {food_type}\n")

        # 基本能力表
        lines.append("### 基本能力（cooking_method / portion）")
        lines.extend(table_header(["模型", "cooking_method", "portion"]))

        for model in models:
            m_data = food_stats[model]
            ba = m_data.get("basic_ability_by_food_type", {}).get(food_type, {})
            cm = fmt(ba.get("cooking_method", ""))
            portion = fmt(ba.get("portion", ""))
            lines.append(f"| {model} | {cm} | {portion} |")

        lines.append("")

        # 估计能力表
        lines.append("### 估计能力（portion_size / nutritional_profile）")
        lines.extend(table_header(["模型", "portion_size", "nutritional_profile"]))

        for model in models:
            m_data = food_stats[model]
            ea = m_data.get("estimation_ability_by_food_type", {}).get(food_type, {})
            ps = fmt(ea.get("portion_size", ""))
            np_ = fmt(ea.get("nutritional_profile", ""))
            lines.append(f"| {model} | {ps} | {np_} |")

        lines.append("")  # 空行分隔下一个 food_type

    return "\n".join(lines)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    food_stats = load_json("food_type_stats.json")

    txt_content = build_txt(food_stats)
    md_content = build_markdown(food_stats)

    txt_path = OUT_DIR / "summary_by_cooking_method.txt"
    md_path = OUT_DIR / "summary_by_cooking_method.md"

    txt_path.write_text(txt_content, encoding="utf-8")
    md_path.write_text(md_content, encoding="utf-8")

    print(f"已生成：{txt_path}")
    print(f"已生成：{md_path}")


if __name__ == "__main__":
    main()