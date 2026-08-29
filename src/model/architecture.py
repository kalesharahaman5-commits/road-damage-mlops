"""Model architectures: BaselineCNN + MobileNetV2 transfer learning."""
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 2


class BaselineCNN(nn.Module):
    """Simple from-scratch CNN baseline (assignment M1 requirement)."""
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((4,4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*4*4, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
    def forward(self, x): return self.classifier(self.features(x))


def build_mobilenet(num_classes=NUM_CLASSES, freeze_features=True, pretrained=True):
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    if freeze_features and pretrained:
        for p in model.features.parameters():
            p.requires_grad = False
    in_feats = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_feats, num_classes)
    return model


def build_model(arch="mobilenet", pretrained=True):
    if arch == "baseline":  return BaselineCNN()
    if arch == "mobilenet": return build_mobilenet(pretrained=pretrained)
    raise ValueError(f"Unknown arch: {arch}")


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable,
            "trainable_pct": round(100*trainable/total, 2)}
