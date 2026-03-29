import torch
import numpy as np
import cv2
from PIL import Image
import shap
from torchvision import transforms

from src.models.skin_model import SkinModel


class SkinSHAP:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = SkinModel().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

        # 🔥 USE GradientExplainer (NOT DeepExplainer)
        background = torch.zeros((1, 3, 224, 224)).to(self.device)

        self.explainer = shap.GradientExplainer(self.model, background)

    def explain(self, image_path):

        # -------- LOAD IMAGE --------
        img = Image.open(image_path).convert("RGB")
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        # -------- SHAP --------
        shap_values = self.explainer.shap_values(img_tensor)

        # -------- PROCESS SHAP --------
        shap_map = shap_values[0][0].transpose(1, 2, 0)

        shap_map = np.abs(shap_map).mean(axis=2)
        shap_map = (shap_map - shap_map.min()) / (shap_map.max() + 1e-8)

        shap_map = cv2.resize(shap_map, (224, 224))

        heatmap = cv2.applyColorMap(
            np.uint8(255 * shap_map),
            cv2.COLORMAP_JET
        )

        # -------- OVERLAY --------
        original = cv2.imread(image_path)
        original = cv2.resize(original, (224, 224))

        overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

        output_path = "outputs/skin_shap.png"
        cv2.imwrite(output_path, overlay)

        return output_path