import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os

# Load trained model
MODEL_PATH = "component_classifier.h5"
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# Class labels (make sure order matches your training folders)
class_labels = ['capacitor', 'ic', 'led', 'microprocessor', 'resistor', 'transistor']

# Function to predict component from image
def predict_component(image_path):
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print("⚠️ Could not read image:", image_path)
        return

    # Resize to model input size
    # Resize to model input size
    img_resized = cv2.resize(img, (224, 224))  # match training size

    # Normalize pixel values
    img_normalized = img_resized / 255.0
    # Expand dims to match model input (1, 244, 244, 3)
    img_input = np.expand_dims(img_normalized, axis=0)

    # Predict
    preds = model.predict(img_input)
    class_index = np.argmax(preds)
    confidence = preds[0][class_index]

    print(f"Component: {class_labels[class_index]}, Confidence: {confidence*100:.2f}%")

# Example usage
image_path = r"C:\Users\Asus Tuf\Minor project\dataset\resistor\resistor1.jpg" # put your test image path here
predict_component(image_path)
