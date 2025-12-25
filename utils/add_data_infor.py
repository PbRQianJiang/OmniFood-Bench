import json
from pathlib import Path


# 目标 JSON 文件路径（使用绝对路径，方便直接运行）
JSON_PATH = Path("/root/autodl-tmp/food/food_datasets_1200/data/food_data_1200_samples.json")


def _safe_json_loads(value):
    """
    安全解析 JSON 字符串，不是字符串或解析失败时返回原值或空字典。
    """
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _classify_abc(value, a_max, b_max):
    """
    通用分级函数：
    - value <= a_max  -> 'A'
    - a_max < value <= b_max -> 'B'
    - value > b_max   -> 'C'
    若 value 为 None 则返回 None。
    """
    if value is None:
        return None
    if value <= a_max:
        return "A"
    if value <= b_max:
        return "B"
    return "C"


def process_record(record: dict) -> None:
    """
    对单条记录进行数据处理：
    1. 增加键 ingredient_num：ingredients 列表长度。
    2. 增加键 Disease：根据 nutritional_profile 数值打标签。
    """
    # 1. 处理 ingredient_num
    raw_ingredients = record.get("ingredients")
    ingredients = _safe_json_loads(raw_ingredients)
    if isinstance(ingredients, list):
        record["ingredient_num"] = len(ingredients)
    else:
        # 无法解析为 list 时记为 None，以便后续排查
        record["ingredient_num"] = None

    # 2. 处理 Disease（先解析 nutritional_profile 为字典）
    raw_profile = record.get("nutritional_profile", {})
    profile = _safe_json_loads(raw_profile)
    if not isinstance(profile, dict):
        profile = {}

    def _get_float(key):
        v = profile.get(key)
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    fat = _get_float("fat_g")
    protein = _get_float("protein_g")
    carb = _get_float("carbohydrate_g")
    calories = _get_float("calories_kcal")

    disease = {
        "High Blood Lipids": _classify_abc(fat, 15, 25),
        "Chronic Kidney Disease": _classify_abc(protein, 15, 30),
        "Diabetes Mellitus": _classify_abc(carbine := carb, 55, 80),
        "Obesity": _classify_abc(calories, 500, 750),
    }

    # 确保 Disease 字段写回记录
    record["Disease"] = disease


def main():
    if not JSON_PATH.exists():
        raise FileNotFoundError(f"JSON file not found: {JSON_PATH}")

    with JSON_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected a list of records in the JSON file.")

    # 为每条记录添加顺序 id，并进行数据处理
    for idx, record in enumerate(data, start=1):
        if isinstance(record, dict):
            record["id"] = idx
            process_record(record)

    with JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()


