import torch
import torch.nn as nn
from torchvision import models


class SkinModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = models.densenet121(
            weights=models.DenseNet121_Weights.DEFAULT
        )

        # disable inplace ReLU in modules (partial fix)
        for m in self.backbone.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False

        self.backbone.classifier = nn.Sequential(
            nn.Linear(self.backbone.classifier.in_features, 256),
            nn.ReLU(inplace=False),
            nn.Dropout(0.5),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        out = self.backbone(x)

        # 🔥 CRITICAL FIX (SHAP SAFE)
        return out.clone()


# keep compatibility
def get_skin_model():
    return SkinModel()