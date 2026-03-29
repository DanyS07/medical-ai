import torch
import numpy as np
import cv2
from PIL import Image
import os

from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.models.xray_model import get_xray_model
from src.explainability.lung_segmenter import LungSegmenter


def load_model(path, device):
    model = get_xray_model()

    checkpoint = torch.load(path, map_location=device)

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model


def preprocess(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    img = Image.open(image_path).convert("RGB")

    tensor = transform(img).unsqueeze(0)

    img_np = np.array(img.resize((224, 224))) / 255.0

    return tensor, img_np


def interpret(cam):
    m = cam.mean()

    if m > 0.5:
        return "Strong activation - possible pneumonia"
    elif m > 0.2:
        return "Moderate activation"
    return "Low activation"


def region_analysis(cam):
    h = cam.shape[0]

    upper = cam[:h // 2]
    lower = cam[h // 2:]

    return "Lower lung dominance" if lower.mean() > upper.mean() else "Upper/spread activation"


def run_gradcam():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -------- LOAD MODEL --------
    model = load_model("outputs/models/best_model.pth", device)

    # -------- LOAD SEGMENTER --------
    segmenter = LungSegmenter("outputs/models/lung_unet.pth", device)

    # -------- IMAGE --------
    image_path = "data/xray/images/00000001_000.png"
    input_tensor, img_np = preprocess(image_path)

    input_tensor = input_tensor.to(device)

    # -------- PREDICTION --------
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output).item()

    # -------- GRAD-CAM --------
    target_layer = model.layer4[-1]

    cam = GradCAM(model=model, target_layers=[target_layer])

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=[ClassifierOutputTarget(0)]
    )[0]

    # -------- REMOVE BORDER ARTIFACTS --------
    grayscale_cam[:20, :] = 0
    grayscale_cam[-20:, :] = 0
    grayscale_cam[:, :20] = 0
    grayscale_cam[:, -20:] = 0

    # -------- LUNG SEGMENTATION --------
    lung_mask = segmenter.predict_mask(img_np)

    # -------- APPLY MASK --------
    grayscale_cam = grayscale_cam * lung_mask

    # -------- NORMALIZE --------
    if grayscale_cam.max() > 0:
        grayscale_cam = grayscale_cam / grayscale_cam.max()

    # -------- VISUALIZE --------
    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

    # -------- SAVE --------
    os.makedirs("outputs/gradcam", exist_ok=True)

    output_path = "outputs/gradcam/xray_result.png"

    cv2.imwrite(
        output_path,
        cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
    )

    # -------- REPORT --------
    print("\n--- AI Diagnosis Report ---")
    print(f"Pneumonia Probability: {prob:.2f}")
    print("Diagnosis:", "Likely" if prob > 0.5 else "Unlikely")
    print("Interpretation:", interpret(grayscale_cam))
    print("Region:", region_analysis(grayscale_cam))
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    run_gradcam()