
"""
Image Recognition App
Classifies images using pretrained Vision Transformer
or ResNet-50 models from Hugging Face.
"""

import streamlit as st
from PIL import Image
from transformers import pipeline

# Page configuration
st.set_page_config(
    page_title="Image Recognition",
    page_icon="🖼️",
    layout="centered"
)

# Available models
MODELS = {
    "ViT Base (Google)": "google/vit-base-patch16-224",
    "ResNet-50 (Microsoft)": "microsoft/resnet-50"
}


# Load image classification model
@st.cache_resource(show_spinner="Loading model... Please wait.")
def load_classifier(model_id):
    return pipeline(
        "image-classification",
        model=model_id
    )


# Sidebar settings
st.sidebar.header("Settings")

model_name = st.sidebar.selectbox(
    "Select Model",
    list(MODELS.keys())
)

top_k = st.sidebar.slider(
    "Number of predictions",
    min_value=1,
    max_value=10,
    value=5
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Models are trained on ImageNet categories."
)


# Main application
st.title("🖼️ Image Recognition")

st.write(
    "Upload an image or take a photo to identify objects using AI."
)

# Upload and camera tabs
tab_upload, tab_camera = st.tabs(
    ["📁 Upload Image", "📷 Camera"]
)

image = None

with tab_upload:
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp", "bmp"]
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception:
            st.error("Unable to open the uploaded image.")

with tab_camera:
    camera_photo = st.camera_input("Take a picture")

    if camera_photo is not None:
        try:
            image = Image.open(camera_photo).convert("RGB")
        except Exception:
            st.error("Unable to process the camera image.")


# Display and recognize image
if image is not None:

    st.image(
        image,
        caption="Selected Image",
        use_container_width=True
    )

    if st.button("🔍 Recognize Image", type="primary"):

        try:
            classifier = load_classifier(
                MODELS[model_name]
            )

            with st.spinner("Analyzing image..."):
                results = classifier(
                    image,
                    top_k=top_k
                )

            # Best prediction
            best = results[0]

            st.success(
                f"Top Prediction: {best['label']}"
            )

            st.metric(
                "Confidence",
                f"{best['score'] * 100:.2f}%"
            )

            # All predictions
            st.subheader("📊 All Predictions")

            for result in results:

                label = result["label"]
                score = float(result["score"])

                st.write(
                    f"**{label}** — {score * 100:.2f}%"
                )

                st.progress(score)

        except Exception as error:
            st.error(
                f"Error during image recognition: {error}"
            )

else:
    st.info(
        "👆 Upload an image or use your camera to get started."
    )

# Footer
st.markdown("---")
st.caption("Image Recognition System | Powered by Hugging Face Transformers")
