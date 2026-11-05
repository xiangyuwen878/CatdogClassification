import argparse
import json
import os

import torch
from PIL import Image
from tqdm import tqdm

from config import (
    AUGMENTATION_MODEL_SAVE_PATH,
    BASELINE_MODEL_SAVE_PATH,
    CLASS_NAMES,
    DATA_DIR,
    DEVICE,
    FLIP_MODEL_SAVE_PATH,
    FLIP_SCHEDULE8_MODEL_SAVE_PATH,
    IMAGE_SIZE,
    MODEL_SAVE_PATH,
    RESULTS_DIR,
)
from model import create_resnet18
from utils import get_eval_transform


MODEL_PATHS = {
    "legacy": MODEL_SAVE_PATH,
    "baseline": BASELINE_MODEL_SAVE_PATH,
    "flip": FLIP_MODEL_SAVE_PATH,
    "flip_schedule8": FLIP_SCHEDULE8_MODEL_SAVE_PATH,
    "augmentation": AUGMENTATION_MODEL_SAVE_PATH,
}


def parse_args():
    parser = argparse.ArgumentParser(description="评估猫狗分类实验")
    parser.add_argument(
        "--experiment",
        choices=MODEL_PATHS.keys(),
        default="legacy",
        help="选择原模型、基线、仅翻转或裁剪加翻转实验模型",
    )
    parser.add_argument(
        "--use-calibration",
        action="store_true",
        help="使用该实验在验证集上校准的 logit 阈值",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = MODEL_PATHS[args.experiment]
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"未找到模型权重: {model_path}\n"
            f"请先运行: python train.py --experiment {args.experiment}"
        )

    threshold = None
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
            calibration = json.load(file)
        threshold = calibration["threshold"]

    test_root = os.path.join(DATA_DIR, "test_set")
    eval_folders = ["cats", "dogs"]
    label_map = {"cats": 0, "dogs": 1}
    valid_exts = (".jpg", ".jpeg", ".png")

    transform = get_eval_transform(IMAGE_SIZE)
    model = create_resnet18(num_classes=len(CLASS_NAMES))
    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()

    print(f"=== 开始评估: {args.experiment} ===")
    print(f"模型权重: {model_path}")
    print("-" * 50)

    total_correct = 0
    total_samples = 0
    class_results = {}

    for folder in eval_folders:
        folder_path = os.path.join(test_root, folder)
        if not os.path.exists(folder_path):
            print(f"文件夹不存在: {folder_path}")
            continue

        true_label = label_map[folder]
        correct_in_folder = 0
        evaluated_in_folder = 0
        image_files = [
            file_name
            for file_name in os.listdir(folder_path)
            if file_name.lower().endswith(valid_exts)
        ]

        loop = tqdm(image_files, desc=f"评估 {folder}", unit="img")
        for file_name in loop:
            img_path = os.path.join(folder_path, file_name)
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception as error:
                print(f"跳过无法读取的图片 {img_path}: {error}")
                continue

            input_tensor = transform(image).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                outputs = model(input_tensor)
                if threshold is None:
                    predicted = outputs.argmax(dim=1)
                else:
                    score = outputs[0, 1] - outputs[0, 0]
                    predicted = torch.tensor(
                        [1 if score.item() > threshold else 0],
                        device=DEVICE,
                    )

            evaluated_in_folder += 1
            if predicted.item() == true_label:
                correct_in_folder += 1

        accuracy = (
            100 * correct_in_folder / evaluated_in_folder
            if evaluated_in_folder
            else 0.0
        )
        class_results[folder] = {
            "correct": correct_in_folder,
            "total": evaluated_in_folder,
            "accuracy": accuracy,
        }
        total_correct += correct_in_folder
        total_samples += evaluated_in_folder
        print(
            f"{folder} 准确率: {accuracy:.2f}% "
            f"({correct_in_folder}/{evaluated_in_folder})"
        )

    overall_accuracy = (
        100 * total_correct / total_samples if total_samples else 0.0
    )
    print("-" * 50)
    print(
        f"总体测试集准确率: {overall_accuracy:.2f}% "
        f"({total_correct}/{total_samples})"
    )
    print("=== 评估完成 ===")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    result_name = (
        f"{args.experiment}_calibrated" if threshold is not None
        else args.experiment
    )
    result = {
        "experiment": result_name,
        "model_path": model_path,
        "calibration_threshold": threshold,
        "classes": class_results,
        "overall": {
            "correct": total_correct,
            "total": total_samples,
            "accuracy": overall_accuracy,
        },
    }
    result_path = os.path.join(RESULTS_DIR, f"{result_name}_evaluation.json")
    with open(result_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(f"评估记录: {result_path}")


if __name__ == "__main__":
    main()
