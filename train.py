import argparse
import json
import os
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from tqdm import tqdm

from config import (
    AUGMENTATION_MODEL_SAVE_PATH,
    BASELINE_MODEL_SAVE_PATH,
    BATCH_SIZE,
    CLASS_NAMES,
    DEVICE,
    FLIP_MODEL_SAVE_PATH,
    FLIP_SCHEDULE8_MODEL_SAVE_PATH,
    IMAGE_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    RESULTS_DIR,
    SAVED_MODELS_DIR,
    TRAIN_DATA_DIR,
)
from model import create_resnet18
from utils import get_eval_transform, get_train_transform


EXPERIMENT_CONFIGS = {
    "baseline": {
        "augmentation_mode": "none",
        "model_path": BASELINE_MODEL_SAVE_PATH,
    },
    "flip": {
        "augmentation_mode": "flip",
        "model_path": FLIP_MODEL_SAVE_PATH,
    },
    "flip_schedule8": {
        "augmentation_mode": "flip",
        "model_path": FLIP_SCHEDULE8_MODEL_SAVE_PATH,
        "default_epochs": 8,
        "lr_decay_start_epoch": 5,
        "late_learning_rate": 0.0003,
    },
    "augmentation": {
        "augmentation_mode": "crop_flip",
        "model_path": AUGMENTATION_MODEL_SAVE_PATH,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="训练猫狗分类对照实验")
    parser.add_argument(
        "--experiment",
        choices=EXPERIMENT_CONFIGS.keys(),
        default="baseline",
        help=(
            "baseline=无增强；flip=仅水平翻转；"
            "flip_schedule8=8轮并降低后期学习率；"
            "augmentation=随机裁剪与水平翻转"
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"训练轮数；默认普通实验{NUM_EPOCHS}轮，flip_schedule8为8轮",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def set_reproducible_seed(seed):
    """尽量保证两组实验采用一致的数据划分和随机状态。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dataloaders(augmentation_mode, seed):
    train_source = datasets.ImageFolder(
        root=TRAIN_DATA_DIR,
        transform=get_train_transform(IMAGE_SIZE, augmentation_mode),
    )
    val_source = datasets.ImageFolder(
        root=TRAIN_DATA_DIR,
        transform=get_eval_transform(IMAGE_SIZE),
    )

    dataset_size = len(train_source)
    train_size = int(0.8 * dataset_size)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_size, generator=generator).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = Subset(train_source, train_indices)
    val_dataset = Subset(val_source, val_indices)

    # 两组实验使用相同种子，使训练数据的 shuffle 顺序保持可比。
    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    return train_loader, val_loader, train_size, len(val_indices)


def run_epoch(model, data_loader, criterion, optimizer=None, description=""):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(data_loader, desc=description, unit="batch")
    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for inputs, labels in loop:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            if is_training:
                optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * labels.size(0)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            loop.set_postfix(
                loss=f"{running_loss / total:.4f}",
                acc=f"{100 * correct / total:.2f}%",
            )

    return running_loss / total, 100 * correct / total


def main():
    args = parse_args()
    set_reproducible_seed(args.seed)
    experiment = EXPERIMENT_CONFIGS[args.experiment]
    model_path = experiment["model_path"]
    epochs = (
        args.epochs
        if args.epochs is not None
        else experiment.get("default_epochs", NUM_EPOCHS)
    )
    if epochs < 1:
        raise ValueError("--epochs 必须大于等于 1")

    train_loader, val_loader, train_size, val_size = build_dataloaders(
        experiment["augmentation_mode"],
        args.seed,
    )

    print(f"实验组: {args.experiment}")
    print(f"数据增强方式: {experiment['augmentation_mode']}")
    print(f"训练轮数: {epochs}")
    if "late_learning_rate" in experiment:
        print(
            f"学习率: 前{experiment['lr_decay_start_epoch']}轮 "
            f"{LEARNING_RATE}，之后 {experiment['late_learning_rate']}"
        )
    print(f"随机种子: {args.seed}")
    print(f"设备: {DEVICE}")
    print(f"训练/验证样本: {train_size}/{val_size}")
    print(f"模型保存路径: {model_path}")

    model = create_resnet18(num_classes=len(CLASS_NAMES)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []
    best_val_acc = -1.0
    best_epoch = 0
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for epoch in range(1, epochs + 1):
        decay_start = experiment.get("lr_decay_start_epoch")
        if decay_start and epoch == decay_start + 1:
            late_learning_rate = experiment["late_learning_rate"]
            for param_group in optimizer.param_groups:
                param_group["lr"] = late_learning_rate
            print(
                f"第{epoch}轮开始降低学习率: "
                f"{LEARNING_RATE} -> {late_learning_rate}"
            )

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            description=f"Train {epoch}/{epochs}",
        )
        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            description=f"Val {epoch}/{epochs}",
        )

        epoch_result = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(epoch_result)
        print(
            f"Epoch {epoch} | "
            f"train loss={train_loss:.4f}, acc={train_acc:.2f}% | "
            f"val loss={val_loss:.4f}, acc={val_acc:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), model_path)
            print(f"已保存新的最佳验证模型: epoch {epoch}")

    result = {
        "experiment": args.experiment,
        "use_augmentation": experiment["augmentation_mode"] != "none",
        "augmentation_mode": experiment["augmentation_mode"],
        "seed": args.seed,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "backbone": "ResNet18 (ImageNet pretrained)",
        "train_size": train_size,
        "val_size": val_size,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "model_path": model_path,
        "history": history,
    }
    if "late_learning_rate" in experiment:
        result["learning_rate_schedule"] = {
            "initial_learning_rate": LEARNING_RATE,
            "decay_start_epoch": experiment["lr_decay_start_epoch"],
            "late_learning_rate": experiment["late_learning_rate"],
        }
    result_path = os.path.join(RESULTS_DIR, f"{args.experiment}_training.json")
    with open(result_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print("训练完成。")
    print(f"最佳验证准确率: {best_val_acc:.2f}%（epoch {best_epoch}）")
    print(f"训练记录: {result_path}")


if __name__ == "__main__":
    main()
