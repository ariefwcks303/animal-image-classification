
# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================
import os
import keras
import tensorflow as tf
import numpy as np

# ============================================================
# 2. DEFINE MODEL PATH
# ============================================================
model_path = os.path.join("models", "my_model.keras")

# ============================================================
# 3. VERIFY MODEL FILE
# ============================================================
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model not found: {model_path}")

print(f"Model file found: {model_path}")
print(f"Model size: {os.path.getsize(model_path) / (1024**2):.2f} MB")

# ============================================================
# 4. DISPLAY LIBRARY VERSIONS
# ============================================================
print(f"TensorFlow version: {tf.__version__}")
print(f"Keras version: {keras.__version__}")
print(f"NumPy version: {np.__version__}")

# ============================================================
# 5. LOAD TRAINED MODEL
# ============================================================
model = tf.keras.models.load_model(model_path)

# ============================================================
# 6. INSPECT MODEL
# ============================================================
print("\nModel loaded successfully!")
model.summary()
