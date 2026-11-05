import argparse
import json
import os
import torch
from PIL import Image

# 导入我们定义好的配置文件、模型和工具
from config import (
    AUGMENTATION_MODEL_SAVE_PATH,
    BASELINE_MODEL_SAVE_PATH,
    CLASS_NAMES,
    DATA_DIR,
    DEVICE,
    FLIP_MODEL_SAVE_PATH,
    FLIP_SCHEDULE8_MODEL_SAVE_PATH,
    IMAGE_SIZE,
    RESULTS_DIR,
)
from model import create_resnet18
from utils import get_transform


MODEL_PATHS = {
    "baseline": BASELINE_MODEL_SAVE_PATH,
    "flip": FLIP_MODEL_SAVE_PATH,
    "flip_schedule8": FLIP_SCHEDULE8_MODEL_SAVE_PATH,
    "augmentation": AUGMENTATION_MODEL_SAVE_PATH,
}


def parse_args():
    parser = argparse.ArgumentParser(description="使用训练好的猫狗分类模型预测图片")
    parser.add_argument(
        "--experiment",
        choices=MODEL_PATHS.keys(),
        default="flip_schedule8",
        help="选择实验模型，默认使用8轮最终模型",
    )
    parser.add_argument(
        "--use-calibration",
        action="store_true",
        help="使用该实验在验证集上校准的阈值",
    )
    return parser.parse_args()


def predict_single_image(
    model,
    image_path,
    transform,
    class_names,
    calibration_threshold=None,
):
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
        if calibration_threshold is None:
            confidence, predicted = torch.max(probabilities, 1)
            pred_idx = predicted.item()
            score = confidence.item()
        else:
            logit_margin = outputs[0, 1] - outputs[0, 0]
            pred_idx = 1 if logit_margin.item() > calibration_threshold else 0
            score = probabilities[0, pred_idx].item()

    label = class_names[pred_idx]

    # 置信度阈值判定，处理非猫非狗的图片
    if score < 0.60:
        result_info = f"低置信度 ({score:.2%})，疑似非猫非狗"
    else:
        result_info = f"{label} ({score:.2%})"

    print(f"{os.path.basename(image_path)} -> {result_info}")


if __name__ == "__main__":
    args = parse_args()
    model_path = MODEL_PATHS[args.experiment]
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"未找到模型权重: {model_path}\n"
            f"请先运行: python train.py --experiment {args.experiment}"
        )

    calibration_threshold = None
    if args.use_calibration:
        calibration_path = os.path.join(
            RESULTS_DIR, f"{args.experiment}_calibration.json"
        )
        if not os.path.exists(calibration_path):
            raise FileNotFoundError(
                f"未找到校准结果: {calibration_path}\n"
                f"请先运行: python calibrate_threshold.py "
                f"--experiment {args.experiment}"
            )
        with open(calibration_path, "r", encoding="utf-8") as file:
            calibration_threshold = json.load(file)["threshold"]

    # 构建模型并加载所选实验的权重
    model = create_resnet18(num_classes=len(CLASS_NAMES))
    state_dict = torch.load(model_path, map_location=DEVICE)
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
                predict_single_image(
                    model,
                    img_path,
                    transform,
                    CLASS_NAMES,
                    calibration_threshold,
                )
        print("-" * 40)
        print("批量预测完成。")

    elif os.path.isfile(test_dir):
        predict_single_image(
            model,
            test_dir,
            transform,
            CLASS_NAMES,
            calibration_threshold,
        )
    else:
        print(f"路径不存在或格式不支持: {test_dir}")
