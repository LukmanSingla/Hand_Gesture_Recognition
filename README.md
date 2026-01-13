# ✋ Hand Gesture Recognition using CNN

This project implements a **Hand Gesture Recognition system** using a **Convolutional Neural Network (CNN)**.  
The model predicts hand gesture symbols from a single input image and maps the prediction to a reference gesture chart.

---

## 📌 Features
- Single image gesture prediction
- CNN-based deep learning model
- Displays input image and reference symbol chart
- Outputs predicted symbol number with confidence
- Easy to run and demo-ready

---

## 🧠 Technologies Used
- Python
- TensorFlow (tf.keras)
- OpenCV
- NumPy
- Matplotlib

---

## 📂 Project Structure
Hand-Gesture-Recognition/
│
├── main.py
├── hand_gesture_model.h5
├── class_names.json
├── gesture_reference.png
├── input_image.jpg
├── requirements.txt
├── README.md
└── .gitignore

---

## ⚙️ How It Works
1. The input image is resized and normalized
2. The trained CNN model predicts the gesture class
3. The predicted symbol number is displayed
4. Reference image is shown for gesture mapping

---

## ▶️ How to Run

### 1️⃣ Install dependencies
pip install -r requirements.txt

### 2️⃣ Run the project
python main.py

---

## 🖼️ Input & Output
- Input: Single hand gesture image
- Output:
    - Predicted gesture symbol number
    - Confidence score
    - Visual display of input and reference chart

---

## 🎓 Use Cases
- Human–Computer Interaction
- Sign Language Research
- Touchless Systems
- Academic Mini Projects

---

## 🚀 Future Enhancements
- Real-time webcam gesture recognition
- GUI-based interface
- Gesture-to-action mapping
- Improved accuracy with data augmentation

---

## 👨‍💻 Author
Lukman Singla

---