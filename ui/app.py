import sys
import os
import tempfile

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.append(PROJECT_ROOT)

import streamlit as st
from PIL import Image

from src.inference import predict_image
from src.gradcam import generate_heatmap


st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon="🫁",
    layout="wide"
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title(
    "🫁 Pneumonia Detection using Explainable AI"
)

st.markdown(
    """
Upload a chest X-ray image and the AI model will:

- Detect Pneumonia or Normal
- Show Confidence Score
- Generate Grad-CAM Explainability Heatmap
"""
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("Project Information")

    st.write("""
**Model:** ResNet18

**Framework:** PyTorch

**Explainability:** Grad-CAM

**Frontend:** Streamlit
""")

# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Chest X-Ray",
    type=["jpg", "jpeg", "png"]
)

# --------------------------------------------------
# PROCESS IMAGE
# --------------------------------------------------

if uploaded_file:

    image = Image.open(uploaded_file)

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".jpg"
    ) as tmp:

        tmp.write(
            uploaded_file.getbuffer()
        )

        image_path = tmp.name

    col1, col2 = st.columns(2)

    # ------------------------------------------
    # ORIGINAL IMAGE
    # ------------------------------------------

    with col1:

        st.subheader(
            "Original X-Ray"
        )

        st.image(
            image,
            width=700
        )

    # ------------------------------------------
    # RUN MODEL
    # ------------------------------------------

    with st.spinner(
        "Analyzing X-Ray..."
    ):

        result = predict_image(
            image_path
        )

        heatmap_image = generate_heatmap(
            image_path
        )

    prediction = result["class"]

    confidence = (
        result["confidence"] * 100
    )

    # ------------------------------------------
    # PREDICTION
    # ------------------------------------------

    with col2:

        st.subheader(
            "Prediction Result"
        )

        if prediction == "PNEUMONIA":

            st.error(
                f"Prediction: {prediction}"
            )

        else:

            st.success(
                f"Prediction: {prediction}"
            )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.progress(
            confidence / 100
        )

        st.divider()

        st.subheader(
            "Model Performance"
        )

        metric_col1, metric_col2 = st.columns(2)

        with metric_col1:

            st.metric(
                "Test Accuracy",
                "85.26%"
            )

            st.metric(
                "Precision",
                "81.17%"
            )

        with metric_col2:

            st.metric(
                "Recall",
                "99.49%"
            )

            st.metric(
                "F1 Score",
                "89.40%"
            )

        st.info(
            """
Model: ResNet18

Dataset: Chest X-Ray Pneumonia Dataset

Classes: NORMAL, PNEUMONIA
"""
        )

    st.divider()

    # ------------------------------------------
    # HEATMAP
    # ------------------------------------------

    st.subheader(
        "🔥 Grad-CAM Explainability"
    )

    heatmap_image = heatmap_image.resize(
        (700, 700)
    )

    st.image(
        heatmap_image,
        caption="Model Attention Heatmap"
    )

    # ------------------------------------------
    # INTERPRETATION
    # ------------------------------------------

    st.subheader(
        "Clinical Interpretation"
    )

    if prediction == "PNEUMONIA":

        st.warning(
            """
The model detected patterns
consistent with pneumonia.

Highlighted red/yellow regions
represent areas that influenced
the model's decision.
"""
        )

    else:

        st.success(
            """
The model found no strong evidence
of pneumonia.

Highlighted regions indicate
where the model focused while
making its prediction.
"""
        )

    os.remove(
        image_path
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Educational AI Healthcare Demo | ResNet18 + Grad-CAM + Streamlit"
)