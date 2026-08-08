import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

# 导入我们定义好的配置文件、模型和工具
from config import *
from model import create_resnet18
from utils import get_transform

print(f"Device: {DEVICE}")

# 数据预处理与加载
transform = get_transform(IMAGE_SIZE)
full_dataset = datasets.ImageFolder(root=TRAIN_DATA_DIR, transform=transform)

# 划分训练集（80%）和验证集（20%）
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# 构建数据加载器
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 初始化模型、损失函数与优化器
model = create_resnet18(num_classes=len(CLASS_NAMES))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 训练循环
for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}", unit="batch")
    for inputs, labels in loop:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        loop.set_postfix(loss=loss.item(), acc=f"{100 * correct / total:.2f}%")

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    print(f"Epoch {epoch + 1} 结束 | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}%")

# 保存训练好的模型权重
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
torch.save(model.state_dict(), MODEL_SAVE_PATH)