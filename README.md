# 🎭 Recognizing Emotion from Face

A real-time **Facial Emotion Recognition System** using **OpenCV**, **TensorFlow/Keras**, and **Haar Cascade Classifier**.
This project detects human faces from a webcam feed and predicts the corresponding emotional state using a trained deep learning model.

---

## 📌 Project Overview

Facial expressions are a key indicator of human emotions. This project uses **computer vision** and **deep learning** to:

* Detect faces in real time
* Extract facial features
* Predict emotions such as *Angry, Happy, Sad,* etc.
* Display emotion labels on live video feed

---

## 🧠 Emotions Recognized

The model classifies the following emotions:

* Angry
* Sad
* Neutral
* Happy
* Surprise
* Fear
* Calm

---

## 🛠️ Technologies Used

* Python 3.x
* OpenCV
* NumPy
* TensorFlow / Keras
* Haar Cascade Classifier
* Deep Learning (CNN)

---

## 📂 Project Structure

```
Recognizing-Emotion-From-Face/
│
├── emotion_model.hdf5                 # Trained CNN emotion model
├── haarcascade_frontalface_default.xml# Haar cascade for face detection
├── main.py                            # Main Python script
├── requirements.txt                   # Project dependencies
├── README.md                          # Project documentation

```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/Recognizing-Emotion-From-Face.git
cd Recognizing-Emotion-From-Face
```

### 2️⃣ Create Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install opencv-python numpy tensorflow
```

---

## ▶️ How to Run the Project

1. Ensure your **webcam is connected**
2. Place the following files in the project folder:

   * `emotion_model.hdf5`
   * `haarcascade_frontalface_default.xml`
3. Run the application:

```bash
python main.py
```

4. Press **`Q`** to exit the application.

---

## 🔍 How It Works

1. Captures live video from webcam
2. Converts frames to grayscale
3. Detects faces using Haar Cascade
4. Resizes face images to **64×64**
5. Normalizes pixel values
6. Passes the image to CNN model
7. Predicts emotion and displays it on screen

---

## 🧪 Model Details

* Input Shape: `(64, 64, 1)`
* Model Type: **Convolutional Neural Network (CNN)**
* Framework: **TensorFlow / Keras**
* Output: Emotion class probabilities

---

## 🚀 Applications

* Human–Computer Interaction
* Mental health monitoring
* Smart surveillance systems
* Emotion-aware AI assistants
* Educational AI projects

---

## ⚠️ Limitations

* Performance depends on lighting conditions
* Accuracy may drop with occluded faces
* Works best with frontal face images

---

## 🔮 Future Improvements

* Use **DeepFace / MediaPipe** for better face detection
* Add **emotion confidence score**
* Improve accuracy with larger datasets
* Deploy as a **web or mobile app**
* Add **voice emotion recognition**

---

## 👨‍💻 Author

Aadhavan S
AI | Computer Vision | ML | Edge AI Enthusiast

---

## 📜 License

This project is licensed under the **MIT License** – feel free to use and modify.

---


