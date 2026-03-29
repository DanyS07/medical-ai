import torch
import numpy as np
import cv2
from src.models.lung_unet import get_lung_unet


class LungSegmenter:

    def __init__(self, model_path, device):
        self.device = device

        self.model = get_lung_unet()
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device)
        self.model.eval()

    def predict_mask(self, image_np):
        """
        image_np: (H, W, 3) normalized [0,1]
        """

        x = torch.tensor(image_np.transpose(2, 0, 1)) \
            .unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            mask = torch.sigmoid(self.model(x))[0, 0].cpu().numpy()

        # -------- THRESHOLD --------
        mask = (mask > 0.5).astype("uint8")

        # -------- CLEAN (important) --------
        kernel = np.ones((7, 7), np.uint8)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)

        return mask