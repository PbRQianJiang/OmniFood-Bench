import os
import json
import requests
from datasets import load_dataset
import pandas as pd
from urllib.parse import urlparse
import time
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

SAVE_BATCH = 20
SAMPLE_SIZE = 1200

def download_image(url, save_path, timeout=10, max_retries=2):
    """下载单张图片"""
    for attempt in range(max_retries):
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=timeout, stream=True)
            response.raise_for_status()

            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            return True

        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1)
            continue
    return False


def get_file_extension_from_url(url):
    parsed = urlparse(url)
    path = parsed.path
    if '.' in path:
        return path.split('.')[-1].lower()
    return 'jpg'


def process_download(idx, item, images_dir):
    image_url = item['image_url']
    extension = get_file_extension_from_url(image_url)
    image_filename = f"food_{idx:06d}.{extension}"
    image_path = os.path.join(images_dir, image_filename)

    if os.path.exists(image_path):
        success = True
    else:
        success = download_image(image_url, image_path)

    if not success:
        return False, None

    data_item = {
        'dataset_index': idx,
        'image_url': image_url,
        'local_image_path': image_path,
        'image_filename': image_filename,
        'dish_name': item.get('dish_name', ''),
        'food_type': item.get('food_type', ''),
        'ingredients': item.get('ingredients', ''),
        'portion_size': item.get('portion_size', ''),
        'cooking_method': item.get('cooking_method', ''),
        'nutritional_profile': item.get('nutritional_profile', ''),
        'camera_or_phone_prob': float(item.get('camera_or_phone_prob', 0.0)),
        'food_prob': float(item.get('food_prob', 0.0)),
        'sub_dt': int(item.get('sub_dt', 0))
    }
    return True, data_item


def persist_data_records(records, csv_path, json_path, data_dir):
    if not records:
        return
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False, encoding='utf-8')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"📦 已保存 {len(records)} 条记录到 {data_dir}")


def main():
    BASE_DIR = "/root/autodl-tmp/food/food_datasets_1200"
    IMAGES_DIR = os.path.join(BASE_DIR, "images")
    DATA_DIR = os.path.join(BASE_DIR, "data")
    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    CSV_PATH = os.path.join(DATA_DIR, "food_data_1200_samples.csv")
    JSON_PATH = os.path.join(DATA_DIR, "food_data_1200_samples.json")
    REPORT_PATH = os.path.join(DATA_DIR, "download_report.txt")

    records = []
    if os.path.exists(JSON_PATH):
        try:
            with open(JSON_PATH, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if content:
                    records = json.loads(content)
        except json.JSONDecodeError:
            print("⚠️ 旧的 JSON 数据损坏或为空，已跳过加载旧记录。")

    existing_indices = {entry.get('dataset_index') for entry in records if entry.get('dataset_index') is not None}
    successful_downloads = len(records)
    saved_entries = successful_downloads

    print("=" * 50)
    print(f"🍽️  顺序并行下载 {SAMPLE_SIZE} 条美食图片（不覆盖旧数据）")
    print(f"📁 图片保存: {IMAGES_DIR}")
    print(f"📊 数据保存: {DATA_DIR}")
    print("=" * 50)

    print("\n📥 正在加载数据集...")
    cache_path = os.path.join(BASE_DIR, "hf_cache")
    try:
        ds = load_dataset(
            "Codatta/MM-Food-100K",
            cache_dir=cache_path
        )
        train_data = ds['train']
        total_samples = len(train_data)
        print(f"✅ 数据集加载完成，总共 {total_samples:,} 条记录")
    except Exception as e:
        print(f"❌ 加载数据集失败: {e}")
        return

    if successful_downloads >= SAMPLE_SIZE:
        print(f"⚠️ 已经有 {successful_downloads} 个样本，达到目标数量，无需再次下载。")
        return

    current_idx = max(existing_indices) + 1 if existing_indices else 0
    failed_downloads = 0
    max_workers = 24

    print(f"\n📷 从数据集索引 {current_idx} 开始下载，目标成功 {SAMPLE_SIZE} 张。")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        pending = {}
        with tqdm(total=SAMPLE_SIZE, desc="成功样本") as pbar:
            pbar.update(successful_downloads)
            while successful_downloads < SAMPLE_SIZE and current_idx < total_samples:
                if current_idx in existing_indices:
                    current_idx += 1
                    continue

                future = executor.submit(process_download, current_idx, train_data[current_idx], IMAGES_DIR)
                pending[future] = current_idx
                current_idx += 1

                if len(pending) >= max_workers:
                    done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                    for fut in done:
                        idx = pending.pop(fut)
                        success, data_item = fut.result()
                        if success:
                            records.append(data_item)
                            existing_indices.add(idx)
                            successful_downloads += 1
                            pbar.update(1)
                        else:
                            failed_downloads += 1

                        pbar.set_postfix({
                            '成功': successful_downloads,
                            '失败': failed_downloads
                        })

                        if successful_downloads - saved_entries >= SAVE_BATCH:
                            persist_data_records(records, CSV_PATH, JSON_PATH, DATA_DIR)
                            saved_entries = successful_downloads

            if pending:
                done, _ = wait(pending.keys())
                for fut in done:
                    idx = pending.pop(fut)
                    success, data_item = fut.result()
                    if success:
                        records.append(data_item)
                        existing_indices.add(idx)
                        successful_downloads += 1
                        pbar.update(1)
                    else:
                        failed_downloads += 1

                    pbar.set_postfix({
                        '成功': successful_downloads,
                        '失败': failed_downloads
                    })

                    if successful_downloads - saved_entries >= SAVE_BATCH:
                        persist_data_records(records, CSV_PATH, JSON_PATH, DATA_DIR)
                        saved_entries = successful_downloads

            if successful_downloads < SAMPLE_SIZE:
                print(f"⚠️ 数据集索引 {current_idx} 已到达尾部，只获得 {successful_downloads} 个样本。")

    persist_data_records(records, CSV_PATH, JSON_PATH, DATA_DIR)

    print(f"\n📊 处理完成统计:")
    print(f"✅ 成功下载图片: {successful_downloads} 张")
    print(f"❌ 下载失败: {failed_downloads} 张")
    print(f"📄 有效数据: {len(records)} 条")

    if records:
        success_rate = successful_downloads / (successful_downloads + failed_downloads) * 100 if successful_downloads + failed_downloads else 0.0
        with open(REPORT_PATH, 'w', encoding='utf-8') as f:
            f.write("美食数据下载报告\n")
            f.write("=" * 30 + "\n")
            f.write(f"下载时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"目标样本数: {SAMPLE_SIZE}\n")
            f.write(f"成功下载: {successful_downloads} 张图片\n")
            f.write(f"失败数量: {failed_downloads}\n")
            f.write(f"有效数据: {len(records)} 条\n")
            f.write(f"成功率: {success_rate:.1f}%\n")
            f.write(f"图片目录: {IMAGES_DIR}\n")
            f.write(f"数据文件: {CSV_PATH}\n")
        print(f"📋 下载报告已保存: {REPORT_PATH}")
    else:
        print("❌ 没有成功下载任何数据！请检查网络连接和数据集URL")

    print("\n🎉 任务完成！")


if __name__ == "__main__":
    main()
