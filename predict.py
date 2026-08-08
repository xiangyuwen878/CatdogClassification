import os
import torch
from PIL import Image

# 导入我们定义好的配置文件、模型和工具
from config import *
from model import create_resnet18
from utils import get_transform


def predict_single_image(model, image_path, transform, class_names):
    """对单张图片进行推理并打印结果"""
    if not os.path.exists(image_path):
        print(f"文件不存在: {image_path}")
        return

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"读取图片失败: {e}")
        return

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    score = confidence.item()
    pred_idx = predicted.item()
    label = class_names[pred_idx]

    # 置信度阈值判定，处理非猫非狗的图片
    if score < 0.60:
        result_info = f"低置信度 ({score:.2%})，疑似非猫非狗"
    else:
        result_info = f"{label} ({score:.2%})"

    print(f"{os.path.basename(image_path)} -> {result_info}")


if __name__ == "__main__":
    # 构建模型并加载刚才训练好的权重
    model = create_resnet18(num_classes=len(CLASS_NAMES))
    state_dict = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()

    transform = get_transform(IMAGE_SIZE)

    # 设置测试路径：默认指向 mytest 文件夹
    test_dir = os.path.join(DATA_DIR, "test_set", "mytest")

    # 也可以改为手动输入图片路径
    # test_dir = input("请输入图片路径或包含图片的文件夹路径: ").strip()

    if os.path.isdir(test_dir):
        print(f"批量预测文件夹: {test_dir}")
        print("-" * 40)
        files = os.listdir(test_dir)
        valid_exts = ('.jpg', '.jpeg', '.png')

        # 遍历文件夹内的图片
        for file_name in files:
            if file_name.lower().endswith(valid_exts):
                img_path = os.path.join(test_dir, file_name)
                predict_single_image(model, img_path, transform, CLASS_NAMES)
        print("-" * 40)
        print("批量预测完成。")

    elif os.path.isfile(test_dir):
        predict_single_image(model, test_dir, transform, CLASS_NAMES)
    else:
        print(f"路径不存在或格式不支持: {test_dir}")