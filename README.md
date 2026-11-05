# Cat vs Dog Image Classification (ResNet18)

基于 PyTorch 和 ImageNet 预训练 ResNet18 的猫狗二分类项目。项目包含数据校验、统一训练与评估流程、仅水平翻转数据增强、随机裁剪增强、验证集阈值校准、后期学习率衰减，以及多组实验结果的自动比较。

## 最终结果

在未参与训练的 2,000 张标准测试图片上，最终推荐模型取得了 **97.25% 的总体准确率**：

| 实验组 | 训练策略 | 猫准确率 | 狗准确率 | 总体准确率 |
| --- | --- | ---: | ---: | ---: |
| Baseline | 无增强，5 Epochs | 98.10% | 88.50% | 93.30% |
| Flip | 水平翻转，5 Epochs | 97.70% | 90.60% | 94.15% |
| Flip + 阈值校准 | 水平翻转，5 Epochs，验证集校准 | 95.00% | 95.30% | 95.15% |
| Augmentation | 随机裁剪 + 水平翻转，5 Epochs | 93.20% | 96.50% | 94.85% |
| **Flip Schedule 8** | **水平翻转，8 Epochs，后期降低学习率** | **97.60%** | **96.90%** | **97.25%** |
| Flip Schedule 8 + 校准 | 8 Epochs，后期降低学习率，验证集校准 | 97.20% | 97.30% | 97.25% |

最终 8 轮实验相对 5 轮 `flip` 实验：

- 总体准确率提高 **3.10 个百分点**。
- 错误图片从 **117 张降至 55 张**。
- 猫类错误从 23 张增加到 24 张，基本保持不变。
- 狗类错误从 94 张降至 31 张，减少 63 张。
- 配对 McNemar 检验 `p < 0.001`，说明提升不是少量随机样本翻转造成的。
- 最佳验证准确率为 96.94%，测试准确率为 97.25%，两者较为接近。

阈值校准后的总体准确率仍为 97.25%，主要作用是将猫、狗准确率从 97.60%/96.90% 调整为 97.20%/97.30%。因此最终的主要提升来自训练轮数和学习率策略，而不是阈值调整。

## 数据来源与规模

项目使用 Kaggle Cats vs Dogs 猫狗分类数据集，目录结构如下：

```text
data/
├── training_set/
│   ├── cats/
│   └── dogs/
└── test_set/
    ├── cats/
    ├── dogs/
    └── mytest/
```

当前数据检查结果：

| 数据部分 | 猫 | 狗 | 其他/自定义 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 训练目录 | 4,000 | 4,000 | 0 | 8,000 |
| 标准测试集 | 1,000 | 1,000 | 0 | 2,000 |
| 自定义测试集 | 0 | 0 | 2 | 2 |
| 总计 | 5,000 | 5,000 | 2 | 10,002 |

训练脚本按随机种子 42 将训练目录划分为：

- 6,400 张训练图片。
- 1,600 张验证图片。
- 2,000 张标准测试图片只用于最终测试，不参与训练或阈值选择。

`check_dataset.py` 检查了图片后缀、命名规范和 MD5 重复项。当前 10,002 张图片的命名均符合规则，并在训练集狗类中发现 1 组内容重复的图片。

## 模型与训练策略

- Backbone：ImageNet 预训练 ResNet18。
- 分类层：将原 1,000 类全连接层替换为 2 类输出层。
- 微调方式：全部模型参数参与微调。
- 输入尺寸：224 × 224。
- Batch Size：32。
- 损失函数：CrossEntropyLoss。
- 优化器：Adam。
- 数据归一化：ImageNet mean/std。
- 随机种子：42。

### 8 轮最终方案

最终方案在训练阶段只使用水平翻转：

```text
Resize(224 × 224)
→ RandomHorizontalFlip(p=0.5)
→ ToTensor
→ ImageNet Normalize
```

验证和测试阶段只使用确定性的 `Resize + ToTensor + Normalize`，不使用随机增强。

学习率安排：

- Epoch 1–5：`0.001`。
- Epoch 6–8：`0.0003`。

降低学习率后，验证集准确率从第 5 轮的 94.31% 快速提升到第 6 轮的 96.38%，第 7 轮达到最佳 96.94%。第 8 轮验证损失开始上升，因此保存验证集最佳的第 7 轮模型。

## 实验结论

### 1. 随机裁剪影响了猫类识别

“随机裁剪 + 水平翻转”的总体准确率提高到 94.85%，但猫类从 98.10% 降至 93.20%，狗类从 88.50% 升至 96.50%。

这说明模型出现了明显的类别边界偏移。随机裁剪可能移除猫耳、面部、身体轮廓等识别信息，因此后续采用不裁剪图片的仅水平翻转方案。

### 2. 水平翻转本身是安全的

仅使用水平翻转时：

- 总体准确率：93.30% → 94.15%。
- 猫准确率：98.10% → 97.70%，仅下降 0.40 个百分点。
- 狗准确率：88.50% → 90.60%，提高 2.10 个百分点。

这支持了“随机裁剪是主要风险来源”的判断。水平翻转能够在保留完整图像的同时，小幅改善模型泛化能力。

### 3. 验证集阈值校准能够修正分类边界

5 轮 `flip` 模型的默认分类阈值使狗类偏保守。使用 1,600 张验证图片选择阈值后：

- 总体准确率从 94.15% 提高到 95.15%。
- 猫准确率从 97.70% 变为 95.00%。
- 狗准确率从 90.60% 提高到 95.30%。

阈值规则为：

```text
score = logit_dog - logit_cat
score > threshold 时预测为狗，否则预测为猫
```

最终模型将校准阈值保存为 JSON，并在测试评估中复用。测试集不参与阈值选择。

### 4. 更充分的训练是本次提升的主要来源

前 5 轮训练记录与原始 `flip` 实验一致。第 6 轮降低学习率后，训练和验证指标同时明显改善：

| Epoch | 学习率 | 训练准确率 | 验证准确率 | 验证损失 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 0.001 | 96.16% | 94.31% | 0.1553 |
| 6 | 0.0003 | 98.44% | 96.38% | 0.0922 |
| 7 | 0.0003 | 99.28% | **96.94%** | 0.0955 |
| 8 | 0.0003 | 99.45% | 96.75% | 0.1020 |

这说明 5 轮训练在较高学习率下没有充分收敛。降低学习率后，模型能够在已有特征附近进行更稳定的精细调整，从而明显改善原本较弱的狗类识别，同时保持猫类准确率。

## 项目结构

| 文件 | 作用 |
| --- | --- |
| `config.py` | 路径、超参数、实验模型保存路径和设备配置 |
| `model.py` | 定义 ImageNet 预训练 ResNet18 |
| `utils.py` | 训练、验证和推理预处理 |
| `train.py` | 训练 baseline、flip、augmentation 和 8 轮学习率衰减实验 |
| `evaluate.py` | 在独立测试集评估指定模型，可选加载校准阈值 |
| `calibrate_threshold.py` | 仅在验证集上搜索二分类阈值 |
| `compare_experiments.py` | 汇总并比较各实验测试结果 |
| `predict.py` | 对 `mytest` 文件夹中的图片进行批量推理 |
| `check_dataset.py` | 检查数据规模、命名规范及 MD5 重复图片 |
| `results/` | 保存训练、评估和校准结果 JSON |
| `saved_models/` | 本地模型权重目录，不上传 Git |

## 快速开始

### 1. 安装依赖

```bash
conda create -n catdog_demo python=3.8
conda activate catdog_demo
pip install -r requirements.txt
```

### 2. 检查数据

```bash
python check_dataset.py
```

### 3. 复现最终推荐模型

```bash
python train.py --experiment flip_schedule8 --seed 42
python evaluate.py --experiment flip_schedule8
```

该命令训练 8 轮，并在第 6 轮将学习率从 `0.001` 降至 `0.0003`。最佳验证模型保存为：

```text
saved_models/catdog_flip_schedule8.pth
```

### 4. 应用阈值校准

```bash
python calibrate_threshold.py --experiment flip_schedule8 --seed 42
python evaluate.py --experiment flip_schedule8 --use-calibration
```

### 5. 比较所有实验

若本地已有各组评估结果：

```bash
python compare_experiments.py
```

### 6. 复现原始对照实验

```bash
python train.py --experiment baseline --epochs 5 --seed 42
python train.py --experiment flip --epochs 5 --seed 42
python train.py --experiment augmentation --epochs 5 --seed 42

python evaluate.py --experiment baseline
python evaluate.py --experiment flip
python evaluate.py --experiment augmentation
python compare_experiments.py
```

### 7. 自定义图片预测

将待测试图片放入 `data/test_set/mytest/`，然后执行：

```bash
python predict.py --experiment flip_schedule8
```

如需使用验证集校准后的分类边界：

```bash
python predict.py --experiment flip_schedule8 --use-calibration
```

当前推理脚本使用 0.60 的置信度阈值，低置信度时会提示“疑似非猫非狗”。该功能是工程层面的拒识提示，不等同于训练了第三个“其他”类别。

## 复现性与限制

- 训练、验证和测试使用相同随机种子及固定数据划分。
- 训练数据目录只包含猫狗二分类样本，测试目录不参与优化。
- 模型权重、原始数据集和自定义测试图片保存在本地，不提交到 Git。
- `results/` 中的 JSON 保留了训练曲线、测试指标和校准参数，便于复查。
- 当前主要结论基于单个随机种子和一次固定数据划分，后续可通过多个随机种子进一步验证稳定性。
- 测试集中存在少量标签存疑的图片，因此 97.25% 是按现有标注计算的结果。

## 许可证

本项目遵循 MIT 许可证。
