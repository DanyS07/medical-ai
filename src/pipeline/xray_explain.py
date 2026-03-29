import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

from pytorch_grad_cam import GradCAMPlusPlus
from src.models.xray_model import get_xray_model
from src.models.lung_unet import get_lung_unet


# -------- WRAPPER (handles tuple output) --------
class ModelWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, tuple):
            out = out[0]
        return out


class XrayExplain:
    def __init__(self, model_path):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # -------- CLASSIFIER --------
        base_model = get_xray_model()
        base_model.load_state_dict(torch.load(model_path, map_location=self.device))
        base_model.to(self.device).eval()

        self.model = ModelWrapper(base_model)

        # -------- U-NET --------
        self.unet = get_lung_unet()
        self.unet.load_state_dict(
            torch.load("outputs/models/lung_unet.pth", map_location=self.device)
        )
        self.unet.to(self.device).eval()

        # -------- CAM --------
        self.cam = GradCAMPlusPlus(
            model=self.model,
            target_layers=[base_model.backbone[-1]]
        )

        # -------- TRANSFORM --------
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    # -------- LUNG MASK --------
    def get_lung_mask(self, image):

        img = cv2.resize(image, (224, 224))
        img = img / 255.0

        tensor = torch.tensor(img.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            mask = self.unet(tensor)

        mask = torch.sigmoid(mask)[0][0].cpu().numpy()

        # ---- IMPROVED MASK ----
        mask = (mask > 0.3).astype(np.uint8)

        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # keep 2 largest components
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

        if num_labels > 1:
            sizes = stats[1:, cv2.CC_STAT_AREA]

            if len(sizes) >= 2:
                largest = sizes.argsort()[-2:] + 1
            else:
                largest = [sizes.argmax() + 1]

            new_mask = np.zeros_like(mask)
            for l in largest:
                new_mask[labels == l] = 1

            mask = new_mask

        mask = cv2.medianBlur(mask.astype(np.uint8), 5)

        return mask

    def run(self, image_path):

        # -------- LOAD IMAGE --------
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        original_img = cv2.resize(image, (224, 224))

        # -------- GET MASK --------
        lung_mask = self.get_lung_mask(image)
        mask_resized = cv2.resize(lung_mask, (224, 224))

        # -------- PREP FOR MODEL --------
        pil_image = Image.fromarray(original_img)
        input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

        # -------- PREDICTION --------
        with torch.no_grad():
            pred = self.model(input_tensor)

        prob = torch.sigmoid(pred).item()

        # -------- GRAD-CAM --------
        input_tensor.requires_grad_(True)
        cam = self.cam(input_tensor=input_tensor)[0]

        cam = (cam - cam.min()) / (cam.max() + 1e-8)

        # 🔥 APPLY MASK TO CAM (NOT IMAGE)
        cam = cam * mask_resized

        # -------- CREATE HEATMAP --------
        cam_uint8 = (cam * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        heatmap = heatmap.astype(np.float32) / 255.0

        # -------- OVERLAY --------
        rgb_img = original_img.astype(np.float32) / 255.0
        overlay = 0.6 * rgb_img + 0.4 * heatmap
        overlay = np.clip(overlay, 0, 1)
        overlay = (overlay * 255).astype(np.uint8)

        # -------- BRIGHT REGION DETECTION --------
        gray = cv2.cvtColor(original_img, cv2.COLOR_RGB2GRAY)
        gray_norm = (gray - gray.min()) / (gray.max() + 1e-8)

        threshold = np.percentile(gray_norm, 85)
        bright_regions = (gray_norm > threshold).astype(np.uint8)

        # apply mask
        bright_regions = bright_regions * mask_resized

        # clean
        kernel = np.ones((5, 5), np.uint8)
        bright_regions = cv2.morphologyEx(bright_regions, cv2.MORPH_OPEN, kernel)

        # -------- FIND CONTOURS --------
        contours, _ = cv2.findContours(
            bright_regions.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # -------- DRAW --------
        for cnt in contours:
            if cv2.contourArea(cnt) > 150:
                cv2.drawContours(overlay, [cnt], -1, (0, 255, 0), 2)

        # -------- SAVE --------
        output_path = "outputs/xray_final.jpg"
        cv2.imwrite(output_path, overlay[:, :, ::-1])

        return {
            "probability": prob,
            "diagnosis": "Pneumonia" if prob > 0.5 else "Normal",
            "interpretation": "Grad-CAM + density-based region detection",
            "region": "Lung field",
            "output_image": output_path
        }