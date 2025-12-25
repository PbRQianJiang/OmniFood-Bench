# 多模型能力评测结果汇总

## 表1：基础能力（cooking_method / portion）

按食物类型分类，评测模型对烹饪方法和份量的识别能力。

| 模型名称 / 指标 | Homemade food | Restaurant food | Packaged food | Raw vegetables and fruits |
| --- | --- | --- | --- | --- |
| **gpt-5.1**<br>cooking_method | 79.06 | 75.81 | 57.14 | 87.23 |
| portion | 37.61 | 43.55 | 39.29 | 21.28 |
| **gemini-3-pro**<br>cooking_method | 73.93 | 69.35 | 42.86 | 87.23 |
| portion | 35.47 | 44.62 | 28.57 | 17.02 |
| **claude-3-5-sonnet**<br>cooking_method | 65.11 | 67.57 | 42.86 | 70.21 |
| portion | 35.32 | 40.00 | 21.43 | 23.40 |
| **qwen3-vl-8b-instruct**<br>cooking_method | 72.25 | 75.94 | 43.68 | 79.67 |
| portion | 49.56 | 48.35 | 44.83 | 28.46 |
| **InternVL3_5-8B**<br>cooking_method | 66.32 | 67.45 | 47.13 | 85.37 |
| portion | 42.58 | 42.69 | 35.63 | 24.39 |
| **Llama-3.2-11B-Vision-Instruct**<br>cooking_method | 73.12 | 73.11 | 47.13 | 83.74 |
| portion | 32.81 | 31.60 | 35.63 | 17.89 |

## 表2：估值能力（portion_size / nutritional_profile）

按食物类型分类，评测模型对份量大小和营养成分的估计能力。

| 模型名称 / 指标 | Homemade food | Restaurant food | Packaged food | Raw vegetables and fruits |
| --- | --- | --- | --- | --- |
| **gpt-5.1**<br>portion_size | 96.59 | 85.48 | 116.13 | 342.21 |
| nutritional_profile | 9.83 | 11.63 | 9.80 | 8.60 |
| **gemini-3-pro**<br>portion_size | 114.96 | 94.66 | 132.78 | 510.91 |
| nutritional_profile | 20.95 | 19.57 | 27.69 | 14.97 |
| **claude-3-5-sonnet**<br>portion_size | 87.55 | 80.12 | 147.56 | 275.13 |
| nutritional_profile | 12.59 | 15.80 | 10.31 | 6.32 |
| **qwen3-vl-8b-instruct**<br>portion_size | 73.51 | 78.10 | 110.52 | 308.42 |
| nutritional_profile | 15.41 | 20.29 | 16.17 | 8.62 |
| **InternVL3_5-8B**<br>portion_size | 88.69 | 77.14 | 141.11 | 336.63 |
| nutritional_profile | 11.01 | 16.36 | 9.58 | 8.12 |
| **Llama-3.2-11B-Vision-Instruct**<br>portion_size | 94.04 | 85.61 | 113.43 | 309.16 |
| nutritional_profile | 17.53 | 21.86 | 17.22 | 10.63 |

## 表3：进阶能力（疾病预测准确率）

评测模型对特定疾病患者饮食建议的准确性（单位：%）。

| 模型名称 | High Blood Lipids | Obesity | Chronic Kidney Disease | Diabetes Mellitus |
| --- | --- | --- | --- | --- |
| **gpt-5.1** | 45.56 | 30.04 | 40.73 | 41.13 |
| **gemini-3-pro** | 40.52 | 34.07 | 39.31 | 26.61 |
| **claude-3-5-sonnet** | 40.52 | 34.27 | 37.10 | 28.63 |
| **qwen3-vl-8b-instruct** | 44.78 | 30.96 | 42.63 | 28.06 |
| **InternVL3_5-8B** | 26.57 | 25.58 | 31.37 | 20.20 |
| **Llama-3.2-11B-Vision-Instruct** | 33.94 | 36.18 | 46.11 | 29.72 |

---

**说明：**
- **闭源模型**：gpt-5.1, gemini-3-pro, claude-3-5-sonnet, qwen3-vl-8b-instruct
- **开源模型**：InternVL3_5-8B, Llama-3.2-11B-Vision-Instruct
- cooking_method 和 portion 单位为准确率（%）
- portion_size 单位为平均误差，nutritional_profile 单位为准确率（%）