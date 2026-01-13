import tensorflow as tf
import numpy as np
import json
import cv2
import matplotlib.pyplot as plt
import sys
import os

# ----------------------------
# CONFIGURATION
# ----------------------------
MODEL_PATH = "hand_gesture_model.h5"
CLASS_NAMES_PATH = "class_names.json"

# Change these paths as needed
INPUT_IMAGE_PATH = "input_image.jpg"          # image you want to predict
REFERENCE_IMAGE_PATH = "dataset-cover.png" # image showing all gesture symbols

IMG_SIZE = 128

# ----------------------------
# SAFETY CHECKS
# ----------------------------
if not os.path.exists(MODEL_PATH):
    print("❌ Model file not found:", MODEL_PATH)
    sys.exit()

if not os.path.exists(CLASS_NAMES_PATH):
    print("❌ Class names file not found:", CLASS_NAMES_PATH)
    sys.exit()

if not os.path.exists(INPUT_IMAGE_PATH):
    print("❌ Input image not found:", INPUT_IMAGE_PATH)
    sys.exit()

if not os.path.exists(REFERENCE_IMAGE_PATH):
    print("❌ Reference image not found:", REFERENCE_IMAGE_PATH)
    sys.exit()

# ----------------------------
# LOAD MODEL & CLASS NAMES
# ----------------------------
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

print("✅ Model and class names loaded")
print("Classes:", class_names)

# ----------------------------
# IMAGE PREPROCESSING
# ----------------------------
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# ----------------------------
# PREDICTION
# ----------------------------
def predict_gesture(image_path):
    img = preprocess_image(image_path)
    preds = model.predict(img)
    class_index = np.argmax(preds)
    confidence = float(np.max(preds))
    symbol_number = class_names[class_index]
    return symbol_number, confidence

# ----------------------------
# DISPLAY RESULTS
# ----------------------------
def show_results(input_image_path, reference_image_path, symbol_number, confidence):
    input_img = cv2.imread(input_image_path)
    input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)

    ref_img = cv2.imread(reference_image_path)
    ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(input_img)
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(ref_img)
    plt.title("Gesture Reference Chart")
    plt.axis("off")

    plt.suptitle(
        f"Predicted Symbol Number: {symbol_number} | Confidence: {confidence:.2f}",
        fontsize=14
    )

    plt.show()

# ----------------------------
# MAIN EXECUTION
# ----------------------------
if __name__ == "__main__":
    symbol_number, confidence = predict_gesture(INPUT_IMAGE_PATH)

    print("\n🎯 PREDICTION RESULT")
    print("-------------------")
    print("Predicted Symbol Number:", symbol_number)
    print("Confidence:", round(confidence, 3))

    show_results(
        INPUT_IMAGE_PATH,
        REFERENCE_IMAGE_PATH,
        symbol_number,
        confidence
    )
