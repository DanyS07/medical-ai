import streamlit as st
from PIL import Image
import tempfile

from src.pipeline.xray_explain import XrayExplain
from src.pipeline.skin_explain import SkinExplain

import os
os.system("pip uninstall -y opencv-python")


# -------- LOAD MODELS --------
xray_model = XrayExplain("outputs/models/best_model.pth")
skin_model = SkinExplain("outputs/models/skin_best_model.pth")


st.title("Medical AI System")

option = st.selectbox(
    "Select Analysis Type",
    ["X-ray Pneumonia Detection", "Skin Lesion Detection"]
)

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")

    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        temp_path = tmp.name

    # -------- X-RAY --------
    if option == "X-ray Pneumonia Detection":

        result = xray_model.run(temp_path)

        st.subheader("Result")
        st.write(f"Probability: {result['probability']:.2f}")
        st.write(f"Diagnosis: {result['diagnosis']}")
        st.write(f"Interpretation: {result['interpretation']}")

        st.image(result["output_image"], caption="Grad-CAM Output")

    # -------- SKIN --------
    else:

        result = skin_model.run(temp_path)

        st.subheader("Result")
        st.write(f"Probability: {result['probability']:.2f}")
        st.write(f"Diagnosis: {result['diagnosis']}")
        st.write(f"Interpretation: {result['interpretation']}")

        st.image(result["output_image"], caption="Grad-CAM Output")