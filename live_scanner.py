# import cv2
# import numpy as np

# import os
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # suppress info/warning messages

# import sys
# import tensorflow as tf

# # Redirect stdout/stderr temporarily
# sys.stdout = open(os.devnull, 'w')
# sys.stderr = open(os.devnull, 'w')


# from tensorflow.keras.models import load_model
# import json

# # 1️⃣ Load trained model
# MODEL_PATH = "component_classifier.h5"
# CLASS_INDICES_PATH = "class_indices.json"

# if not os.path.exists(MODEL_PATH):
#     raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found!")

# model = load_model(MODEL_PATH)
# print("✅ Model loaded successfully!")

# # 2️⃣ Load class mapping
# if os.path.exists(CLASS_INDICES_PATH):
#     with open(CLASS_INDICES_PATH, "r") as f:
#         class_indices = json.load(f)
# else:
#     class_indices = {'capacitor': 0, 'ic': 1, 'led': 2, 'microprocessor': 3, 'resistor': 4, 'transistor': 5}

# index_to_class = {v: k for k, v in class_indices.items()}

# # 3️⃣ Open camera
# cap = cv2.VideoCapture(1)  # 0 for default webcam, or use DroidCam's port (e.g., 1)
# IMG_SIZE = 224
# CONF_THRESHOLD = 0.6  # confidence threshold for “no component”

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # Optionally crop a central region for prediction
#     h, w, _ = frame.shape
#     x1, y1 = int(w*0.3), int(h*0.3)
#     x2, y2 = int(w*0.7), int(h*0.7)
#     roi = frame[y1:y2, x1:x2]

#     # Preprocess ROI
#     img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
#     img_array = np.expand_dims(img, axis=0)
#     img_array = img_array / 255.0

#     # Predict
#     preds = model.predict(img_array, verbose=0)
#     pred_idx = np.argmax(preds)
#     confidence = preds[0][pred_idx]

#     if confidence > CONF_THRESHOLD:
#         label = f"{index_to_class[pred_idx]}: {confidence*100:.1f}%"
#     else:
#         label = "No component detected"

#     # Draw rectangle and label
#     cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#     cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

#     # Show frame
#     cv2.imshow("Live Component Scanner", frame)

#     key = cv2.waitKey(1)
#     if key == 27:  # ESC to quit
#         break

# cap.release()
# cv2.destroyAllWindows()


import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import json
import os

# ----- Load Model -----
MODEL_PATH = "component_classifier.h5"
CLASS_INDICES_PATH = "class_indices.json"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found!")

model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# Load class mapping
if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)
else:
    class_indices = {'capacitor': 0, 'ic': 1, 'led': 2, 'microprocessor': 3, 'resistor': 4, 'transistor': 5}

index_to_class = {v: k for k, v in class_indices.items()}

# ----- Parameters -----
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.6  # minimum confidence to detect component

# ----- Start camera -----
cap = cv2.VideoCapture(0)  # 0 for default webcam, DroidCam also works

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Make sure camera is connected.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize and preprocess
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict
    preds = model.predict(img_array, verbose=0)
    pred_index = np.argmax(preds)
    confidence = preds[0][pred_index]

    # Display result
    if confidence >= CONFIDENCE_THRESHOLD:
        label = f"{index_to_class[pred_index]} ({confidence*100:.1f}%)"
    else:
        label = "No component detected"

    # Draw label on frame
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 0, 255), 2)

    # Show live feed
    cv2.imshow("Live Component Scanner", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
