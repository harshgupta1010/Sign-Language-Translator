# Real-Time Sign Language Translator 🤟

A computer vision project that detects ASL hand gestures 
from live webcam and converts them to text and speech in real time.

## 🎯 Accuracy: 99.5%

## 🛠️ Tech Stack
- Python
- MediaPipe
- OpenCV
- scikit-learn (Random Forest)
- macOS Text to Speech

## ✨ Features
- Real-time hand detection
- 10 ASL signs recognized (A-J)
- Text to Speech output
- Sentence builder
- 99.5% model accuracy

## 📁 Project Structure
sign-language-translator/
├── app.py                  # Main translator
├── data_collection.py      # Collect training data
├── train_model.py          # Train the model
├── dataset/                # Collected landmark data
├── model/                  # Saved trained model
└── README.md

## 🚀 How to Run

1. Install dependencies
pip install opencv-python mediapipe numpy scikit-learn pyttsx3 tensorflow

2. Collect data
python3 data_collection.py

3. Train model
python3 train_model.py

4. Run translator
python3 app.py

## 👨‍💻 Built By
Harsh Gupta — B.Tech CSE (AI), 6th Semester
Shri Shankaracharya Technical Campus