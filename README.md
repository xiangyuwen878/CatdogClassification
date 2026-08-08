
# Cat vs Dog Image Classification (ResNet18)

本项目基于 PyTorch 和 ResNet18 预训练模型，实现了一个经典的猫狗二分类图像识别系统。包含数据清洗、模型训练、自定义杂图推理及独立测试集评估的完整闭环。

## 📊 模型表现 (基于未参与训练的 2000 张测试集)

| 类别 | 准确率 |
| :--- | :--- |
| **猫 (Cats)** | **97.30%** (973/1000) |
| **狗 (Dogs)** | **89.50%** (895/1000) |
| **总体准确率** | **93.40%** (1868/2000) |

> 💡 备注：训练集准确率为 96.81%，测试集总体 93.40%，模型泛化能力良好，无明显过拟合。狗的识别精度低于猫，后续可针对性增加数据增强。

---

## 🚀 快速开始

### 1. 安装环境依赖
确保已安装 Anaconda 或 Miniconda，建议新建虚拟环境：
```bash
conda create -n catdog_demo python=3.8
conda activate catdog_demo
```
安装所需库：
```bash
pip install -r requirements.txt
```

### 2. 数据准备 (Kaggle 猫狗数据集)
将 Kaggle 数据集解压后，文件结构需符合以下格式（本项目自带数据校验脚本）：
```text
data/
├── training_set/
│   ├── cats/    (存放猫训练图)
│   └── dogs/    (存放狗训练图)
└── test_set/
    ├── cats/    (存放猫测试图)
    ├── dogs/    (存放狗测试图)
    └── mytest/  (自定义杂项测试文件夹，可放非猫非狗的图片)
```

### 3. 文件结构说明
| 文件名 | 作用 |
| :--- | :--- |
| `config.py` | 统一管理路径、超参数和设备配置 |
| `model.py` | 定义 ResNet18 模型结构 |
| `utils.py` | 图片预处理和通用工具 |
| `train.py` | 执行模型训练并保存权重 |
| `predict.py` | 批量预测 `mytest` 文件夹中的杂项图片 |
| `evaluate.py` | 在标准测试集上计算模型准确率 |
| `check_dataset.py` | 校验数据集数量、命名规范并检测 MD5 重复图片 |

---

## 🛠️ 使用指南

### 训练模型
在终端执行以下命令，训练后的模型权重会自动保存至 `saved_models/catdog_model.pth`。
```bash
python train.py
```

### 自定义图片测试 (杂图预测)
将想要测试的图片放入 `data/test_set/mytest` 文件夹中，执行：
```bash
python predict.py
```
*注：模型内置了 `0.60` 的置信度阈值，遇到非猫非狗的杂图会自动提示“低置信度，疑似非猫非狗”。*

### 标准测试集评估
计算正式的猫狗测试集准确率：
```bash
python evaluate.py
```

### 数据质量校验
检查数据集完整性及是否存在重复文件（MD5 校验）：
```bash
python check_dataset.py
```

---

## 📝 许可证
本项目遵循 MIT 许可证。