# final_viacamera_classify_user.py
import cv2
import numpy as np
import os
import time
from collections import deque
from tensorflow.keras.models import load_model

# ----------------- User-configurable -----------------
IMG_SIZE = 224
CONF_THRESHOLD = 0.50           # below this = “no component detected”
SMOOTHING_FRAMES = 5
CAM_INDEX_FALLBACKS = [1, 0, 2, 3]
MODEL_PATH = "component_classifier.h5"
DEBUG_SAVE_DIR = "debug_captures"
# ----------------------------------------------------

# Load model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# Define 6 classes manually (no json needed)
class_indices = {
    'capacitor': 0,
    'ic': 1,
    'led': 2,
    'microprocessor': 3,
    'resistor': 4,
    'transistor': 5
}
index_to_class = {v: k for k, v in class_indices.items()}

# Colors for each component (BGR)
COLORS = {
    'capacitor': (255, 0, 0),        # blue
    'ic': (128, 0, 128),             # purple
    'led': (0, 255, 0),              # green
    'microprocessor': (255, 0, 255), # pink
    'resistor': (0, 0, 255),         # red
    'transistor': (0, 255, 255)      # yellow
}

os.makedirs(DEBUG_SAVE_DIR, exist_ok=True)

# ---------- CAMERA HANDLING ----------
def try_open_local_cam(indices=(0,1,2,3)):
    """Try available camera indices (including DroidCam virtual camera)."""
    for idx in indices:
        cap = cv2.VideoCapture(idx)
        time.sleep(0.4)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"✅ Camera connected at index {idx}")
                return cap
        cap.release()
    return None

cap = try_open_local_cam(CAM_INDEX_FALLBACKS)
if cap is None:
    raise SystemExit("❌ No camera found! Please open DroidCam Client first, then rerun this script.")

print("🎥 Live classification started. Press 'q' to quit, 's' to save ROI.")

# Buffer to smooth predictions
recent_preds = deque(maxlen=SMOOTHING_FRAMES)
cv2.namedWindow("Electronic Hardware Management System", cv2.WINDOW_NORMAL)

def preprocess_roi_bgr(roi_bgr):
    """Preprocess ROI for model prediction."""
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(roi_rgb, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0), roi_rgb

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ No frame received. Reconnecting...")
        cap.release()
        cap = try_open_local_cam(CAM_INDEX_FALLBACKS)
        continue

    h, w, _ = frame.shape
    box_size = min(w, h, 380)
    x1 = (w - box_size) // 2
    y1 = (h - box_size) // 2
    x2 = x1 + box_size
    y2 = y1 + box_size
    roi_bgr = frame[y1:y2, x1:x2]

    processed, roi_rgb = preprocess_roi_bgr(roi_bgr)
    preds = model.predict(processed, verbose=0)[0]

    # Smoothing
    recent_preds.append(preds)
    avg_probs = np.mean(np.stack(recent_preds, axis=0), axis=0)

    top_idx = int(np.argmax(avg_probs))
    top_prob = float(avg_probs[top_idx])
    pred_class = index_to_class[top_idx]

    if top_prob >= CONF_THRESHOLD:
        label_text = f"{pred_class.upper()} ({top_prob*100:.1f}%)"
        color = COLORS.get(pred_class, (255, 255, 255))
    else:
        label_text = "NO COMPONENT DETECTED"
        color = (128, 128, 128)

    # Draw ROI + label
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Electronic Hardware Management System", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        fname = os.path.join(DEBUG_SAVE_DIR, f"{int(time.time())}_{pred_class}.jpg")
        cv2.imwrite(fname, cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR))
        print(f"🖼️ Saved ROI: {fname}")

cap.release()
cv2.destroyAllWindows()

