# 估值能力评测结果（MAPE）

## 表2：估值能力（portion_size / nutritional_profile）

按食物类型分类，评测模型对份量大小和营养成分的估计能力（使用 MAPE 指标）。

| 模型名称 / 指标 | Homemade food | Restaurant food | Packaged food | Raw vegetables and fruits |
| --- | --- | --- | --- | --- |
| **InternVL3_5-8B**<br>portion_size | 63.96% | 62.56% | 108.31% | 140.99% |
| nutritional_profile | 63.61% | 49.32% | 216.76% | 257.92% |
| **Llama-3.2-11B-Vision-Instruct**<br>portion_size | 67.59% | 62.92% | 93.39% | 129.10% |
| nutritional_profile | 90.29% | 62.98% | 406.07% | 143.05% |
| **claude-3-5-sonnet**<br>portion_size | 51.60% | 47.43% | 88.38% | 146.51% |
| nutritional_profile | 61.22% | 49.99% | 88.66% | 346.70% |
| **gemini-3-pro**<br>portion_size | 74.99% | 57.53% | 94.72% | 196.21% |
| nutritional_profile | 114.28% | 71.12% | 167.92% | 209.07% |
| **gpt-5.1**<br>portion_size | 60.54% | 49.59% | 75.36% | 185.24% |
| nutritional_profile | 49.17% | 40.89% | 80.07% | 122.73% |
| **qwen3-vl-8b-instruct**<br>portion_size | 55.86% | 59.22% | 83.57% | 100.02% |
| nutritional_profile | 102.20% | 64.40% | 314.68% | 262.01% |

---

**说明：**
- **MAPE (Mean Absolute Percentage Error)**: mean(|actual - predicted| / |actual|) × 100%
- **数值含义**: 百分比误差，数值越小表示预测越准确
- **闭源模型**：gpt-5.1, gemini-3-pro, claude-3-5-sonnet, qwen3-vl-8b-instruct
- **开源模型**：InternVL3_5-8B, Llama-3.2-11B-Vision-Instruct
- portion_size 和 nutritional_profile 均使用 MAPE 计算