# 电子烟图像内容分析系统

## 📋 项目简介

本项目是一个基于**阿里云Qwen-VL多模态大语言模型**的电子烟相关图像自动分析和分类系统。该系统专门用于分析Instagram等社交媒体平台上的电子烟相关图像内容，能够自动识别和标注多种特征，为公共健康研究和内容监管提供技术支持。

## ✨ 功能特点

- 🚀 **高效批处理**: 支持大规模图像批量处理
- 🔄 **智能重试**: 完善的API调用失败重试机制
- 💾 **增量保存**: 每25张图片自动保存中间结果，防止数据丢失
- 📊 **性能评估**: 自动计算准确率、精确率、召回率、F1分数等指标
- 🎯 **多场景支持**: 支持反电子烟、支持电子烟、通用特征三种分析场景
- ⚡ **效率优化**: 合并指令模式比单独调用快8-10倍

## 🗂️ 文件结构

```
qwen/
├── README.md                           # 项目说明文档
├── qwen2_5_api_combined.py            # 核心批处理脚本（推荐使用）
├── qwen2_5_api.py                     # 单特征处理脚本
├── calculate_metrics.py               # 性能评估脚本
├── running stat.txt                   # 性能统计数据
│
├── 指令文件/
│   ├── general_feature_instructions.txt    # 通用特征指令（21个特征）
│   ├── anti_vaping_image_instruction.txt   # 反电子烟指令（31个特征）
│   ├── anti_vaping_instructions.txt        # 反电子烟简化指令（12个特征）
│   ├── pro_vaping_image_instruction.txt    # 支持电子烟指令（25个特征）
│   └── pro_vaping_instructions.txt         # 支持电子烟简化指令（4个特征）
│
├── result/                            # 主要结果输出
│   ├── *_prediction.xlsx             # 预测结果
│   └── *_prediction_metrics.xlsx     # 性能指标
│
└── human_label_prediction/            # 人工标注对比结果
    ├── *_prediction_combined.xlsx    # 合并预测结果
    └── *_prediction.xlsx             # 标准预测结果
```

## 🔧 安装和配置

### 环境要求
```bash
Python >= 3.8
```

### 依赖安装
```bash
pip install openai pandas numpy scikit-learn tqdm openpyxl
```

### API配置
1. 获取阿里云DashScope API密钥
2. 在脚本中设置API密钥（默认已配置测试密钥）

## 🚀 使用方法

### 1. 快速开始（推荐）

使用合并指令模式处理图像：

```bash
python qwen2_5_api_combined.py \
    --image_dir "path/to/your/images" \
    --instruction_file "general_feature_instructions.txt" \
    --output_file "results.xlsx" \
    --ground_truth_file "ground_truth.xlsx"
```

### 2. 参数说明

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `--image_dir` | 图像文件夹路径 | "data/test_data" |
| `--instruction_file` | 指令文件路径 | "instructions.txt" |
| `--output_file` | 结果输出文件 | "results_combined.xlsx" |
| `--ground_truth_file` | 真实标签文件（可选） | None |
| `--model` | 使用的模型 | "qwen-vl-max" |
| `--api_key` | API密钥 | 已预设 |

### 3. 指令文件选择

根据分析需求选择合适的指令文件：

- **通用分析**: `general_feature_instructions.txt`
- **反电子烟内容**: `anti_vaping_image_instruction.txt`
- **支持电子烟内容**: `pro_vaping_image_instruction.txt`

### 4. 使用示例

```bash
# 分析反电子烟内容
python qwen2_5_api_combined.py \
    --image_dir "data/anti_vaping_images" \
    --instruction_file "anti_vaping_image_instruction.txt" \
    --output_file "anti_vaping_results.xlsx"

# 分析支持电子烟内容
python qwen2_5_api_combined.py \
    --image_dir "data/pro_vaping_images" \
    --instruction_file "pro_vaping_image_instruction.txt" \
    --output_file "pro_vaping_results.xlsx"
```

## 📊 性能对比

基于实际测试数据：

| 处理模式 | 图片数量 | 特征数量 | 总时间 | 平均时间/图片 | 效率提升 |
|----------|----------|----------|--------|---------------|----------|
| 单独调用 | 200 | 4 | 39分钟 | 11.7秒 | - |
| 合并调用 | 200 | 4 | 9分钟 | 2.7秒 | **4.3倍** |
| 单独调用 | 200 | 12 | 135分钟 | 40.5秒 | - |
| 合并调用 | 200 | 12 | 13分钟 | 3.9秒 | **10.4倍** |

**推荐使用合并调用模式（`qwen2_5_api_combined.py`）以获得最佳性能。**

## 📄 输出格式

### 预测结果文件
- **格式**: Excel (.xlsx)
- **结构**: 每行一张图片，每列一个特征
- **命名**: `<image_name>` 列 + 各特征列

### 性能指标文件
- **包含指标**: 准确率、精确率、召回率、F1分数
- **按特征分组**: 每个特征单独计算指标
- **错误处理**: 自动标记处理失败的特征

## 🎯 特征说明

### 通用特征（21个）
- 相关性、性感元素、动物、植物、食物、饮料
- 社交场景、运动、节日主题、统计元素
- 人员统计、性别、年龄、背景设定等

### 反电子烟特征（额外10个）
- 警告标识、恐怖图像、健康风险
- 政府/健康组织信息、戒烟策略
- 医院场景、戒烟里程碑等

### 支持电子烟特征（额外4个）
- 产品识别、推广检测
- 产品类型分类、包装识别

## ⚠️ 注意事项

1. **API限制**: 注意API调用频率限制，系统已内置智能重试机制
2. **图片格式**: 支持PNG、JPG、JPEG、WEBP格式
3. **文件大小**: 建议单张图片不超过20MB
4. **中断恢复**: 支持增量保存，可从中断处继续
5. **错误处理**: 自动处理API错误，错误信息会记录在结果中

## 📝 日志记录

系统会自动生成详细的日志文件：
- `qwen_evaluation_combined.log` - 批处理日志
- `qwen_evaluation.log` - 单独处理日志
- `metrics_calculation.log` - 性能评估日志

## 🔍 故障排除

### 常见问题

1. **API调用失败**
   - 检查网络连接
   - 确认API密钥有效
   - 查看错误日志

2. **内存不足**
   - 减少批处理大小
   - 使用增量保存功能

3. **结果解析错误**
   - 检查指令文件格式
   - 查看模型响应日志

## 🤝 贡献指南

欢迎提交Issue和Pull Request来改进项目！

## 📞 联系信息

如有问题或建议，请通过以下方式联系：
- 创建GitHub Issue
- 发送邮件至项目维护者

---

**最后更新**: 2024年12月
**版本**: 1.0.0
**许可证**: MIT 