import os
import torch
from PIL import Image
from tqdm import tqdm

from config import *
from model import create_resnet18
from utils import get_transform

# 设定评估数据目录
test_root = os.path.join(DATA_DIR, "test_set")
# 只针对标准测试集进行验证，排除 mytest 杂项文件夹
eval_folders = ['cats', 'dogs']

# 文件夹名到预测索引的映射（与 ImageFolder 自动按字母排序一致）
label_map = {'cats': 0, 'dogs': 1}

# 加载模型与预处理
transform = get_transform(IMAGE_SIZE)
model = create_resnet18(num_classes=len(CLASS_NAMES))
state_dict = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model = model.to(DEVICE)
model.eval()

print("=== 开始测试集准确率评估 ===")
print("-" * 50)

total_correct = 0
total_samples = 0
valid_exts = ('.jpg', '.jpeg', '.png')

for folder in eval_folders:
    folder_path = os.path.join(test_root, folder)
    if not os.path.exists(folder_path):
        print(f"文件夹不存在: {folder_path}")
        continue

    true_label = label_map[folder]
    correct_in_folder = 0

    # 过滤出所有合法的图片文件
    all_files = os.listdir(folder_path)
    image_files = [f for f in all_files if f.lower().endswith(valid_exts)]
    count_in_folder = len(image_files)

    loop = tqdm(image_files, desc=f"评估 {folder}", unit="img")
    for file_name in loop:
        img_path = os.path.join(folder_path, file_name)
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            continue

        input_tensor = transform(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            outputs = model(input_tensor)
            _, predicted = torch.max(outputs, 1)

        if predicted.item() == true_label:
            correct_in_folder += 1

    total_correct += correct_in_folder
    total_samples += count_in_folder

    acc = (correct_in_folder / count_in_folder) * 100 if count_in_folder else 0
    print(f"{folder} 准确率: {acc:.2f}% ({correct_in_folder}/{count_in_folder})")

print("-" * 50)
if total_samples > 0:
    overall_acc = (total_correct / total_samples) * 100
    print(f"总体测试集准确率: {overall_acc:.2f}% ({total_correct}/{total_samples})")
else:
    print("未找到有效图片进行测试。")
print("=== 评估完成 ===")