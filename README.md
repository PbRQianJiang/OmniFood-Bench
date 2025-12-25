# Food Dataset Evaluation System

A comprehensive evaluation framework for assessing multimodal large language models on food image analysis tasks.

## 📋 Project Overview

This project is a specialized multimodal model evaluation framework designed for food image understanding and analysis, supporting systematic evaluation of various open-source and closed-source large language models. The system is based on a food dataset containing 1,200 samples and can evaluate model performance on tasks including nutrition analysis, ingredient identification, disease risk assessment, and more.

**Note**: 
- Images under `food_datasets_1200/images` have been removed due to upload size limitations. If needed, you can download them using `utils/download_1200_samples.py`. The source dataset is available at https://huggingface.co/datasets/Codatta/MM-Food-100K
- Models can be obtained through `bash/download_models.sh`

## ⚠️ Important Note - Model Naming

**Note: Some file naming conventions for model numbers may contain inaccuracies. Please refer to the corresponding research papers for actual model information.**

File naming vs. actual model correspondence:
- `claude-3-5-sonnet` related files → Actually uses `claude-sonnet-4-20250514`
- `gemini-3-pro` related files → Actually uses `gemini-3-flash` series models
- For other model naming, please refer to the actual model configuration in corresponding evaluation scripts

## 🚀 Features

### Supported Model Types
- **Closed-source API Models**: GPT-5.1, Claude-3.5-Sonnet, Gemini-3-Pro, Qwen3-VL-8B-Instruct
- **Open-source Local Models**: InternVL3.5-8B, Llama-3.2-11B-Vision-Instruct

### Evaluation Tasks
- 🍎 **Ingredient Recognition**: Identify food ingredients in images
- 📊 **Nutrition Analysis**: Analyze nutritional content (calories, protein, fat, carbohydrates)
- 🏥 **Disease Risk Assessment**: Evaluate food impact on specific diseases
- 📏 **Portion Estimation**: Estimate food weight and serving size

### Data Visualization
- 📈 **Performance Comparison**: Bar charts, line charts, radar charts
- 📊 **Statistical Analysis**: MAPE error analysis, data distribution statistics
- 📋 **Report Generation**: Auto-generate readable evaluation reports

## 📁 Project Structure

```
food/
├── src/                          # Evaluation scripts
│   ├── eval_*.py                # Model evaluation scripts
│   └── bench/                   # Batch evaluation tools
├── bash/                        # Execution scripts
│   ├── run_all.sh              # Run all evaluations
│   └── run_*.sh                # Individual model run scripts
├── utils/                       # Utility functions
│   ├── draw/                   # Plotting tools
│   └── data_collect/          # Data collection tools
├── output/                      # Output results
│   ├── json/                   # JSON format results
│   ├── figure/                 # Generated charts
│   └── sum_up/                # Statistical summaries
├── dataset/                     # Dataset files
├── food_datasets_1200/         # 1200-sample dataset
└── logs/                       # Runtime logs
```



## 🛠️ Environment Setup

### System Requirements
- Python 3.9+
- CUDA 11.8+ (for local GPU models)
- 16GB+ RAM
- Sufficient disk space for model storage

### Installation

#### Method 1: Using Installation Script (Recommended)
```bash
# Automatically create conda environment and install dependencies
bash install_requirements.sh
```

#### Method 2: Manual Installation
```bash
# Create conda environment
conda create -n food python=3.9 -y
conda activate food

# Install dependencies
pip install -r requirements.txt
```

### API Configuration

Configure the following API keys and endpoints:
```bash
# Set environment variables or configure in scripts
export FOOD_EVAL_API_KEY="your-api-key"
export API_BASE_URL="your-api-endpoint"
```

**Note**: For security reasons, API keys and URLs in the project have been replaced with `***`. Please configure actual API information before use.

## 🎯 Quick Start

### 1. Run Complete Evaluation
```bash
# Evaluate all models (API + local GPU models)
bash bash/run_all.sh

# Evaluate only API models (no GPU required)
bash bash/run_all.sh --api-only
```

### 2. Individual Model Evaluation
```bash
# Evaluate specific models
bash bash/run_claude-3-5-sonnet.sh
bash bash/run_gpt-5.1.sh
bash bash/run_InternVL3_5-8B.sh
```

### 3. Data Analysis & Visualization
```bash
# Generate statistical charts
cd utils/draw
bash run_all_plots.sh

# Collect statistics
python utils/data_collect/collect_stats.py
```

## 📊 Output Description

### Evaluation Results
- `output/json/`: Detailed evaluation results for each model (JSON format)
- `output/*.jsonl`: Raw evaluation output (JSONL format)
- `logs/`: Runtime logs and error messages

### Visualization Charts
- `output/figure/`: Generated performance comparison charts
  - Bar charts: Model performance comparison
  - Line charts: Performance trend analysis
  - Radar charts: Multi-dimensional capability assessment

### Statistical Reports
- `output/sum_up/`: Summary statistics and readable reports
  - MAPE error analysis
  - Food type distribution statistics
  - Disease risk assessment statistics

## 🔧 Custom Configuration

### Modify Evaluation Parameters
Edit corresponding evaluation scripts `src/eval_*.py`:
- Adjust temperature, max tokens, and other model parameters
- Modify output paths and logging configuration
- Set timeout duration and retry counts

### Add New Models
1. Create new evaluation script `src/eval_new_model.py`
2. Implement model interface following existing scripts
3. Add corresponding run script `bash/run_new_model.sh`
4. Update `bash/run_all.sh` to include the new model

## 📈 Performance Benchmarks

Evaluation results based on 1,200 food samples:

### Model Performance Overview
- **GPT-5.1**: Best overall performance, excels in nutrition analysis tasks
- **Claude-Sonnet-4**: High accuracy in ingredient recognition
- **Gemini-3-Flash**: Good performance in disease risk assessment
- **Open-source models**: Approaching closed-source model performance on specific tasks

### Task Difficulty Analysis
- **Nutrition Analysis**: Relatively difficult, requires precise portion estimation
- **Ingredient Recognition**: Medium difficulty, depends on visual understanding capability
- **Disease Risk**: Requires medical knowledge and reasoning ability


## 🤝 Contributing

1. Fork this project
2. Create feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add some feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details

## 🐛 Issue Reporting

If you encounter problems, please report via:
- Create GitHub Issue
- Check error logs in `logs/` directory
- Verify API configuration and network connection

## 📚 Related Resources

- [Food Dataset Documentation](food_datasets_1200/)
- [Model Evaluation Paper]() - Detailed technical description and experimental results
- [API Documentation]() - API interface documentation for each model

## 🔄 Changelog

### v1.0.0 (2024-12-25)
- Initial release
- Support for 6 multimodal model evaluations
- Complete visualization and statistical analysis functionality
- Automated evaluation pipeline

---

**Note**: This project is intended for academic research purposes only. Please ensure compliance with relevant API service terms of use.
