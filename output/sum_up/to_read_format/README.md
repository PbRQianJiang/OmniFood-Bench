# 多模型能力评测结果汇总

本目录包含了对多个视觉-语言模型在食物识别和营养分析任务上的评测结果汇总。

## 文件说明

### 1. `summary_tables.md` / `summary_tables.txt`
主要的汇总报告文件，包含三个核心表格：

#### 表1：基础能力（cooking_method / portion）
- **评测维度**：烹饪方法识别 & 份量识别
- **组织方式**：按食物类型（4大类）横向展开，模型纵向排列
- **食物类型**：
  - Homemade food（家庭自制食物）
  - Restaurant food（餐厅食物）
  - Packaged food（包装食品）
  - Raw vegetables and fruits（生鲜果蔬）
- **指标**：准确率（%）

#### 表2：估值能力（portion_size / nutritional_profile）
- **评测维度**：份量大小估计 & 营养成分预测
- **组织方式**：同表1
- **指标**：
  - portion_size：平均误差
  - nutritional_profile：准确率（%）

#### 表3：进阶能力（疾病预测准确率）
- **评测维度**：针对特定疾病患者的饮食建议准确性
- **组织方式**：按疾病类型（4种）横向展开，模型纵向排列
- **疾病类型**：
  - High Blood Lipids（高血脂）
  - Obesity（肥胖症）
  - Chronic Kidney Disease（慢性肾病）
  - Diabetes Mellitus（糖尿病）
- **指标**：准确率（%）

### 2. `generate_readable_summaries.py`
用于生成汇总报告的Python脚本。

**使用方法：**
```bash
cd /root/autodl-tmp/food
python output/sum_up/to_read_format/generate_readable_summaries.py
```

## 模型分类

### 闭源模型
- gpt-5.1
- gemini-3-pro
- claude-3-5-sonnet
- qwen3-vl-8b-instruct

### 开源模型
- InternVL3_5-8B
- Llama-3.2-11B-Vision-Instruct

## 数据源

- `../food_type_stats.json` - 按食物类型统计的能力数据
- `../disease_stats.json` - 按疾病类型统计的预测准确率

## 更新记录

- **2024-12-24**: 初始版本，生成三个核心评测表格

