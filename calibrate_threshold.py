import argparse
import json
import os

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from tqdm import tqdm

from config import (
    AUGMENTATION_MODEL_SAVE_PATH,
    BASELINE_MODEL_SAVE_PATH,
    CLASS_NAMES,
    DEVICE,
    FLIP_MODEL_SAVE_PATH,
    FLIP_SCHEDULE8_MODEL_SAVE_PATH,
    IMAGE_SIZE,
    RESULTS_DIR,
    TRAIN_DATA_DIR,
)
from model import create_resnet18
from utils import get_eval_transform


EXPERIMENT_MODELS = {
    "baseline": BASELINE_MODEL_SAVE_PATH,
    "flip": FLIP_MODEL_SAVE_PATH,
    "flip_schedule8": FLIP_SCHEDULE8_MODEL_SAVE_PATH,
    "augmentation": AUGMENTATION_MODEL_SAVE_PATH,
}


def parse_args():
    parser = argparse.ArgumentParser(description="使用验证集校准二分类阈值")
    parser.add_argument(
        "--experiment",
        choices=EXPERIMENT_MODELS.keys(),
        default="flip",
        help="选择需要校准的实验模型",
    )
    parser.add_argument("--seed", type=int, default=42, help="训练时使用的随机种子")
    return parser.parse_args()


def collect_scores(model, data_loader):
    """返回验证标签及 dog-cat logit margin。"""
    all_labels = []
    all_scores = []

    loop = tqdm(data_loader, desc="收集验证集分数", unit="batch")
    with torch.no_grad():
        for inputs, labels in loop:
            outputs = model(inputs.to(DEVICE)).cpu()
            scores = outputs[:, 1] - outputs[:, 0]
            all_labels.append(labels)
            all_scores.append(scores)

    return torch.cat(all_labels), torch.cat(all_scores)


def class_accuracies(labels, predictions):
    cat_accuracy = (predictions[labels == 0] == 0).float().mean().item() * 100
    dog_accuracy = (predictions[labels == 1] == 1).float().mean().item() * 100
    return cat_accuracy, dog_accuracy


def select_threshold(labels, scores):
    """
    选择验证集总体准确率最高的阈值。
    若准确率相同，优先选择两类准确率更均衡的阈值。
    """
    thresholds = torch.linspace(scores.min().item(), scores.max().item(), 1001)
    candidates = []

    for threshold in thresholds:
        predictions = (scores > threshold).long()
        accuracy = (predictions == labels).float().mean().item() * 100
        cat_accuracy, dog_accuracy = class_accuracies(labels, predictions)
        candidates.append(
            (
                accuracy,
                min(cat_accuracy, dog_accuracy),
                -abs(threshold.item()),
                threshold.item(),
            )
        )

    best = max(candidates)
    return best[3], best[0]


def main():
    args = parse_args()
    model_path = EXPERIMENT_MODELS[args.experiment]
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"未找到模型权重: {model_path}")

    dataset = datasets.ImageFolder(
        root=TRAIN_DATA_DIR,
        transform=get_eval_transform(IMAGE_SIZE),
    )
    dataset_size = len(dataset)
    train_size = int(0.8 * dataset_size)
    indices = torch.randperm(
        dataset_size,
        generator=torch.Generator().manual_seed(args.seed),
    ).tolist()
    _, val_indices = indices[:train_size], indices[train_size:]
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=64,
        shuffle=False,
    )

    model = create_resnet18(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    labels, scores = collect_scores(model, val_loader)
    threshold, best_accuracy = select_threshold(labels, scores)
    predictions = (scores > threshold).long()
    cat_accuracy, dog_accuracy = class_accuracies(labels, predictions)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    result = {
        "experiment": args.experiment,
        "model_path": model_path,
        "seed": args.seed,
        "validation_size": len(val_indices),
        "score_definition": "logit_dog - logit_cat",
        "decision_rule": "score > threshold => dog, otherwise cat",
        "threshold": threshold,
        "validation_accuracy": best_accuracy,
        "validation_cat_accuracy": cat_accuracy,
        "validation_dog_accuracy": dog_accuracy,
    }
    result_path = os.path.join(RESULTS_DIR, f"{args.experiment}_calibration.json")
    with open(result_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print(f"实验模型: {args.experiment}")
    print(f"验证集样本: {len(val_indices)}")
    print(f"校准阈值: {threshold:.6f}")
    print(f"验证集总体准确率: {best_accuracy:.2f}%")
    print(f"验证集猫准确率: {cat_accuracy:.2f}%")
    print(f"验证集狗准确率: {dog_accuracy:.2f}%")
    print(f"校准结果: {result_path}")


if __name__ == "__main__":
    main()
