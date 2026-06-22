import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import json
import os

# 1️⃣ Load trained model
MODEL_PATH = "component_classifier.h5"
CLASS_INDICES_PATH = "class_indices.json"  # optional: saved class mapping

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found!")

model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# 2️⃣ Load class mapping if exists, else define manually
if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)
else:
    class_indices = {'capacitor': 0, 'ic': 1, 'led': 2, 'microprocessor': 3, 'resistor': 4, 'transistor': 5}

# Invert mapping to decode predictions
index_to_class = {v: k for k, v in class_indices.items()}

# 3️⃣ Ask user for image path
image_path = input("Enter path to component image: ")
# Remove surrounding quotes if any
image_path = image_path.strip('"').strip("'")

if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image '{image_path}' not found!")

# 4️⃣ Preprocess image
IMG_SIZE = 224  # same as training
img = image.load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)  # make batch of 1
img_array /= 255.0  # normalize 0-1

# 5️⃣ Predict
preds = model.predict(img_array)
pred_class_index = np.argmax(preds)
pred_class_name = index_to_class[pred_class_index]
confidence = preds[0][pred_class_index] * 100

# 6️⃣ Show result
print(f"\n🔹 Component: {pred_class_name}")
print(f"🔹 Confidence: {confidence:.2f}%")
