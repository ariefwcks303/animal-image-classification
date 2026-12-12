
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

# ============================================================
# 1. DEFINE PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "my_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
IMAGE_DIR = BASE_DIR / "assets" / "tests_images"

IMAGE_SIZE = (150, 150)

# ============================================================
# 2. LOAD MODEL AND CLASS NAMES
# ============================================================

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

class_names = metadata["class_names"]

assert len(class_names) == model.output_shape[-1], (
    "Number of class names does not match model output!"
)

print("Model and metadata loaded successfully.")
print(f"Number of classes: {len(class_names)}")

# ============================================================
# 3. RUN INFERENCE ON TEST IMAGES
# ============================================================

print("\nINFERENCE RESULTS")
print("=" * 65)

for class_name in class_names:

    # Handle the existing grasshopper filename
    image_filename = (
        "grasshoper.png"
        if class_name == "grasshopper"
        else f"{class_name}.png"
    )

    image_path = IMAGE_DIR / image_filename

    if not image_path.exists():
        print(f"[SKIPPED] Image not found: {image_path.name}")
        continue

    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    # Model prediction
    probabilities = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index]) * 100

    # Compare prediction with expected class
    status = "CORRECT" if predicted_class == class_name else "INCORRECT"

    print(f"\nExpected   : {class_name}")
    print(f"Predicted  : {predicted_class}")
    print(f"Confidence : {confidence:.2f}%")
    print(f"Status     : {status}")

print("\nInference testing completed.")
