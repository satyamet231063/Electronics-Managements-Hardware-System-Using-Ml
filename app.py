import cv2
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import json
import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageTk

# ----------------------------
# 1️⃣ Load Model and Classes
# ----------------------------
MODEL_PATH = "component_classifier.h5"
CLASS_INDICES_PATH = "class_indices.json"
IMG_SIZE = 224  # model input size
CONFIDENCE_THRESHOLD = 50  # % below this => no component

model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)
else:
    class_indices = {'capacitor': 0, 'ic': 1, 'led': 2, 'microprocessor': 3, 'resistor': 4, 'transistor': 5}

index_to_class = {v: k for k, v in class_indices.items()}

# ----------------------------
# 2️⃣ Tkinter GUI
# ----------------------------
class App:
    def __init__(self, window, window_title, video_source=0):
        self.window = window
        self.window.title(window_title)
        self.video_source = video_source

        # Open video source (webcam / DroidCam)
        self.vid = cv2.VideoCapture(self.video_source)
        if not self.vid.isOpened():
            raise ValueError("Unable to open video source", self.video_source)

        # Tkinter canvas
        self.canvas = tk.Canvas(window, width=640, height=480)
        self.canvas.pack()

        # Buttons
        self.btn_snapshot = Button(window, text="Scan Component", width=50, command=self.scan_component)
        self.btn_snapshot.pack(anchor=tk.CENTER, expand=True)

        # Label for results
        self.result_label = Label(window, text="", font=("Helvetica", 16))
        self.result_label.pack(anchor=tk.CENTER)

        self.update()
        self.window.mainloop()

    def update(self):
        ret, frame = self.vid.read()
        if ret:
            # Optional: crop center ROI for better detection
            h, w, _ = frame.shape
            size = min(h, w)
            cx, cy = w // 2, h // 2
            half = size // 2
            roi = frame[cy - half:cy + half, cx - half:cx + half]

            # Draw rectangle on original frame
            cv2.rectangle(frame, (cx - half, cy - half), (cx + half, cy + half), (0, 255, 0), 2)

            # Convert to PIL for Tkinter
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
            self.imgtk = imgtk  # prevent garbage collection

        self.window.after(10, self.update)

    def scan_component(self):
        ret, frame = self.vid.read()
        if ret:
            # Crop ROI same as in update
            h, w, _ = frame.shape
            size = min(h, w)
            cx, cy = w // 2, h // 2
            half = size // 2
            roi = frame[cy - half:cy + half, cx - half:cx + half]

            # Preprocess for model
            img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
            img = img.astype("float32") / 255.0
            img = np.expand_dims(img, axis=0)

            preds = model.predict(img)
            pred_class_index = np.argmax(preds)
            confidence = preds[0][pred_class_index] * 100

            if confidence < CONFIDENCE_THRESHOLD:
                pred_class_name = "No component detected"
                confidence = 0
            else:
                pred_class_name = index_to_class[pred_class_index]

            self.result_label.config(text=f"Component: {pred_class_name} ({confidence:.2f}%)")

# ----------------------------
# 3️⃣ Run App
# ----------------------------
App(tk.Tk(), "Component Detector", video_source=0)  # change video_source if using DroidCam
