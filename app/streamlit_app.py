import os
import streamlit as st
from PIL import Image

from src.router import MedicalRouter

st.set_page_config(page_title="Medical AI System", layout="centered")

st.title("Medical AI Diagnostic System")

# -------- Router --------
@st.cache_resource
def load_router():
    return MedicalRouter()

router = load_router()

# -------- Modality --------
modality = st.selectbox("Select Modality", ["xray", "skin"])

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:

    os.makedirs("outputs/gradcam", exist_ok=True)

    temp_path = f"temp_{uploaded_file.name}"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    col1, col2 = st.columns(2)

    # -------- INPUT IMAGE --------
    with col1:
        st.subheader("Input Image")
        st.image(Image.open(temp_path), use_column_width=True)

    # -------- RUN MODEL --------
    result = router.route(temp_path, modality=modality)

    # -------- GRAD-CAM --------
    with col2:
        st.subheader("Grad-CAM")
        if os.path.exists(result["output_image"]):
            st.image(result["output_image"], use_column_width=True)

    # -------- X-RAY OUTPUT --------
    if modality == "xray":

        st.markdown("### Diagnosis")

        st.write(f"**Probability:** {result['probability']:.4f}")
        st.write(f"**Prediction:** {result['diagnosis']}")

        st.markdown("### Explainability")

        st.write(f"**Activation Strength:** {result['activation']}")
        st.write(f"**Region Focus:** {result['region']}")

    # -------- SKIN OUTPUT --------
    elif modality == "skin":

        st.markdown("### Diagnosis")

        st.write(f"**Probability:** {result['probability']:.4f}")
        st.write(f"**Prediction:** {result['diagnosis']}")

        st.markdown("### ABCD Analysis")

        for k, v in result["ABCD"].items():
            st.write(f"{k}: {v:.3f}")