import torch
import torch.nn as nn
from torchvision import models


class XrayModel(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # 🔥 Remove final FC
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # feature maps

        # 🔥 Classifier head
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, 1)

    def forward(self, x):
        features = self.backbone(x)   # (B, 512, H, W)

        pooled = self.pool(features)
        pooled = pooled.view(pooled.size(0), -1)

        out = self.fc(pooled)

        return out, features  # 🔥 IMPORTANT


def get_xray_model():
    return XrayModel()