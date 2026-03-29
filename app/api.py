import os
import shutil

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.explainability.skin_shap import SkinSHAP  # ✅ SHAP IMPORT
from src.pipeline.xray_explain import XrayExplain
from src.pipeline.skin_explain import SkinExplain

app = FastAPI()

# -------- PATHS --------
UPLOAD_DIR = "temp"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# -------- LOAD MODELS --------
xray_explainer = XrayExplain("outputs/models/best_model.pth")
skin_explainer = SkinExplain("outputs/models/skin_best_model.pth")

# ✅ SHAP INITIALIZATION
skin_shap = SkinSHAP("outputs/models/skin_best_model.pth")


# -------- COMMON STYLE --------
STYLE = """
<style>
body {
    font-family: Arial, sans-serif;
    background: #f4f7fb;
    margin: 0;
}
.header {
    background: #0b5ed7;
    color: white;
    padding: 20px;
    text-align: center;
    font-size: 24px;
}
.container {
    max-width: 900px;
    margin: 30px auto;
}
.card {
    background: white;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.1);
    margin-bottom: 25px;
}
button {
    background: #0b5ed7;
    color: white;
    border: none;
    padding: 10px 20px;
    border-radius: 6px;
    cursor: pointer;
}
button:hover {
    background: #084298;
}
.result-box {
    background: #eef3ff;
    padding: 15px;
    border-radius: 8px;
    margin-top: 15px;
}
img {
    margin-top: 15px;
    border-radius: 10px;
}
</style>
"""


# -------- HOME --------
@app.get("/", response_class=HTMLResponse)
def home():
    return f"""
    <html>
    <head>
        <title>Medical AI System</title>
        {STYLE}
    </head>
    <body>

        <div class="header">Medical AI Diagnostic System</div>

        <div class="container">

            <div class="card">
                <h3>Chest X-ray Analysis</h3>
                <form action="/analyze/xray" enctype="multipart/form-data" method="post">
                    <input type="file" name="file" required>
                    <br><br>
                    <button type="submit">Analyze X-ray</button>
                </form>
            </div>

            <div class="card">
                <h3>Skin Lesion Analysis</h3>
                <form action="/analyze/skin" enctype="multipart/form-data" method="post">
                    <input type="file" name="file" required>
                    <br><br>
                    <button type="submit">Analyze Skin</button>
                </form>
            </div>

        </div>

    </body>
    </html>
    """


# -------- X-RAY --------
@app.post("/analyze/xray", response_class=HTMLResponse)
async def analyze_xray(file: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = xray_explainer.run(file_path)

    return f"""
    <html>
    <head>{STYLE}</head>
    <body>

        <div class="header">X-ray Analysis Result</div>

        <div class="container">
            <div class="card">

                <div class="result-box">
                    <p><b>Probability:</b> {result.get('probability', 0):.2f}</p>
                    <p><b>Diagnosis:</b> {result.get('diagnosis', 'N/A')}</p>
                    <p><b>Interpretation:</b> {result.get('interpretation', 'Not available')}</p>
                    <p><b>Region:</b> {result.get('region', 'N/A')}</p>
                </div>

                <h4>Grad-CAM Visualization</h4>
                <img src="/{result.get('output_image')}" width="400">

                <br><br>
                <a href="/">← Back to Home</a>

            </div>
        </div>

    </body>
    </html>
    """


# -------- SKIN --------
@app.post("/analyze/skin", response_class=HTMLResponse)
async def analyze_skin(file: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = skin_explainer.run(file_path)

    # ✅ SHAP GENERATION
    shap_path = skin_shap.explain(file_path)

    return f"""
    <html>
    <head>{STYLE}</head>
    <body>

        <div class="header">Skin Analysis Result</div>

        <div class="container">
            <div class="card">

                <div class="result-box">
                    <p><b>Probability:</b> {result.get('probability', 0):.2f}</p>
                    <p><b>Diagnosis:</b> {result.get('diagnosis', 'N/A')}</p>
                    <p><b>Interpretation:</b> {result.get('interpretation', 'Not available')}</p>
                </div>

                <h4>Grad-CAM Visualization</h4>
                <img src="/{result.get('output_image')}" width="400">

                <h4>SHAP Explanation</h4>
                <img src="/{shap_path}" width="400">

                <br><br>
                <a href="/">← Back to Home</a>

            </div>
        </div>

    </body>
    </html>
    """