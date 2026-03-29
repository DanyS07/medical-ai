# Medical AI System

A full-stack AI system for medical image analysis.

## Features

- X-ray Pneumonia Detection
- Skin Lesion Classification
- Grad-CAM Explainability
- SHAP Explainability
- Lung Segmentation (U-Net)
- FastAPI Web Interface

## Tech Stack

- Python
- PyTorch
- FastAPI
- OpenCV
- SHAP
- Grad-CAM

## Project Structure
app/ → API + UI
src/ → Models + Training + Explainability


## Run Locally

```bash
python -m venv env
env\Scripts\activate
pip install -r requirements.txt
uvicorn app.api:app --reload

## Notes
Models and datasets are excluded from repo
Designed for research and educational use
