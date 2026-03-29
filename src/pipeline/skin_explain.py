import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.models.skin_model import get_skin_model


# 🔥 WRAPPER: ensures CAM receives ONLY logits
class ModelWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        # your SkinModel returns logits tensor (no tuple)
        # keep generic in case you later change it
        if isinstance(out, tuple):
            out = out[0]
        return out


class SkinExplain:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- LOAD BASE MODEL ----
        base_model = get_skin_model()
        base_model.load_state_dict(torch.load(model_path, map_location=self.device))
        base_model.to(self.device)
        base_model.eval()

        # ---- WRAP FOR CAM ----
        self.model = ModelWrapper(base_model)

        # ---- TARGET LAYER (DenseNet last conv layer) ----
        self.target_layer = base_model.backbone.features[-1]

        # ---- CAM ----
        self.cam = GradCAM(model=self.model, target_layers=[self.target_layer])

        # ---- TRANSFORM ----
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    def run(self, image_path):
        # ---- LOAD IMAGE ----
        image = Image.open(image_path).convert("RGB")

        # ---- PREPROCESS ----
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # ---- PREDICTION ----
        with torch.no_grad():
            out = self.model(input_tensor)
        prob = torch.sigmoid(out).item()

        diagnosis = "Malignant" if prob > 0.5 else "Benign"
        if prob > 0.7:
            interpretation = "High confidence of malignant lesion"
        elif prob > 0.5:
            interpretation = "Possible malignant lesion"
        else:
            interpretation = "Likely benign lesion"

        # ---- CAM (requires gradients) ----
        input_tensor.requires_grad_(True)
        grayscale_cam = self.cam(input_tensor=input_tensor)[0]

        # ---- VISUALIZE ----
        rgb_img = np.array(image.resize((224, 224))) / 255.0
        cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

        output_path = "outputs/skin_cam.jpg"
        cv2.imwrite(output_path, cam_image[:, :, ::-1])

        return {
            "probability": prob,
            "diagnosis": diagnosis,
            "interpretation": interpretation,
            "output_image": output_path
        }