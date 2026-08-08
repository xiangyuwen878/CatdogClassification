from torchvision import transforms

def get_transform(image_size=224):
    """
    返回标准化的图像预处理流程，训练和推理复用同一套逻辑。
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])