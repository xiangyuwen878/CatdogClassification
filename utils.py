from torchvision import transforms


def get_train_transform(image_size=224, augmentation_mode="none"):
    """返回训练阶段预处理；不同实验组只切换数据增强方式。"""
    # 兼容之前以布尔值表示是否开启增强的调用方式。
    if isinstance(augmentation_mode, bool):
        augmentation_mode = "crop_flip" if augmentation_mode else "none"

    if augmentation_mode == "none":
        augmentation = [transforms.Resize((image_size, image_size))]
    elif augmentation_mode == "flip":
        augmentation = [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
    elif augmentation_mode == "crop_flip":
        augmentation = [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
    else:
        raise ValueError(f"不支持的数据增强方式: {augmentation_mode}")

    return transforms.Compose([
        *augmentation,
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def get_eval_transform(image_size=224):
    """
    返回确定性的验证/测试预处理，评估阶段不能使用随机增强。
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def get_transform(image_size=224):
    """兼容原有推理代码，等价于确定性的评估预处理。"""
    return get_eval_transform(image_size)
