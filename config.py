import os
import torch

# ================= 1. 路径配置 =================
# 基于当前脚本所在的根目录，动态生成所有路径，确保任意电脑都能跑
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_DATA_DIR = os.path.join(DATA_DIR, "training_set")

# 模型存放目录及文件名
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
MODEL_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "catdog_model.pth")
BASELINE_MODEL_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "catdog_baseline.pth")
FLIP_MODEL_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "catdog_flip.pth")
FLIP_SCHEDULE8_MODEL_SAVE_PATH = os.path.join(
    SAVED_MODELS_DIR, "catdog_flip_schedule8.pth"
)
AUGMENTATION_MODEL_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "catdog_augmentation.pth")

# 实验指标保存目录
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ================= 2. 训练超参数 =================
BATCH_SIZE = 32
NUM_EPOCHS = 5
LEARNING_RATE = 0.001
IMAGE_SIZE = 224

# ================= 3. 类别与设备配置 =================
# 注意：这里的顺序必须与数据集文件夹里的字母顺序一致（ImageFolder 默认按字母排序）
# 即 'cats' 排在前面，对应索引 0；'dogs' 排在后面，对应索引 1
CLASS_NAMES = ['猫', '狗']

# 自动检测显卡，避免每次在代码里重复写这一长串
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
