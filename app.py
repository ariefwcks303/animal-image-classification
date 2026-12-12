
import streamlit as st
import json
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Animal Image Classification",
    page_icon="🐾",
    layout="centered"
)


# ============================================================
# 2. LOAD MODEL AND CLASS NAMES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "my_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model


@st.cache_data
def load_class_names():
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return metadata["class_names"]


# Load application resources
model = load_model()
class_names = load_class_names()


# Validate model output and class metadata
if len(class_names) != model.output_shape[-1]:
    st.error("Class names do not match model output!")
    st.stop()


# ============================================================
# 3. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize image to model input dimensions
    image = image.resize((150, 150))

    # Convert image to NumPy array
    image_array = np.array(image, dtype=np.float32)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# ============================================================
# 4. APPLICATION HEADER
# ============================================================

st.title("🐾 Animal Image Classification")

st.write(
    "Upload an animal image and let our AI model "
    "predict which animal it is."
)

st.divider()


# ============================================================
# 5. IMAGE UPLOAD SECTION
# ============================================================

uploaded_file = st.file_uploader(
    "Upload an animal image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    # Open uploaded image
    try:
        image = Image.open(uploaded_file)
        image.verify()

        # Reopen image after verification
        uploaded_file.seek(0)
        image = Image.open(uploaded_file)

        st.write(f"Original image mode: {image.mode}")

    except Exception:
        st.error(
            "Invalid image file. Please upload a valid image."
        )
        st.stop()


    # Display uploaded image
    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )


    # ========================================================
    # 6. IMAGE PREPROCESSING
    # ========================================================

    processed_image = preprocess_image(image)


    # ========================================================
    # 7. MODEL INFERENCE
    # ========================================================

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    probabilities = predictions[0]


    # ========================================================
    # 8. EXTRACT PREDICTION RESULT
    # ========================================================

    predicted_index = int(np.argmax(probabilities))

    predicted_class = class_names[predicted_index]

    confidence = float(probabilities[predicted_index]) * 100


    # ========================================================
    # 9. DISPLAY PREDICTION RESULT
    # ========================================================

    st.subheader("Prediction Result")

    st.metric(
        label="Predicted Animal",
        value=predicted_class.title(),
        delta=f"{confidence:.2f}% confidence"
    )


    # ========================================================
    # 10. DISPLAY CLASS PROBABILITIES
    # ========================================================

    st.subheader("Class Probabilities")

    for class_name, probability in zip(
        class_names,
        probabilities
    ):

        st.write(
            f"{class_name}: {probability * 100:.2f}%"
        )

        st.progress(float(probability))


    # ========================================================
    # 11. DISPLAY PROBABILITY CHART
    # ========================================================

    st.subheader("Prediction Probability Chart")

    probability_data = {
        "Animal": class_names,
        "Probability": probabilities
    }

    st.bar_chart(
        probability_data,
        x="Animal",
        y="Probability",
        horizontal=True
    )
