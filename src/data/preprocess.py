"""Image preprocessing: resize to 224×224 RGB, normalize, augment for training."""
from PIL import Image
import torch
from torchvision import transforms

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_train_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def preprocess_image(pil_image: Image.Image) -> torch.Tensor:
    """Preprocess a single PIL image for inference. Returns [1,3,224,224] tensor."""
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    return get_eval_transform()(pil_image).unsqueeze(0)
