import torch.nn as nn
from torchvision import models


def create_resnet18(num_classes=2):
    """
    加载预训练的 ResNet18，并根据给定的类别数修改全连接层。
    默认用于猫狗二分类，因此 num_classes 设置为 2。
    """
    # 使用 ImageNet 预训练权重作为基础，加速收敛
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # 获取原全连接层的输入特征数（ResNet18 是 512）
    in_features = model.fc.in_features

    # 替换全连接层，适应我们自己的分类任务
    model.fc = nn.Linear(in_features, num_classes)

    return model