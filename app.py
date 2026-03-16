import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
import os
import urllib.request

# Download model if not exists
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand landmark model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
        model_path
    )
    print("Model downloaded!")

# Load trained model and labels
print("Loading trained model...")
with open("model/sign_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("model/labels.pkl", "rb") as f:
    labels = pickle.load(f)
print("Model loaded!")

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.5
)

# Start webcam
cap = cv2.VideoCapture(0)
print("🎉 Translator running! Show a sign. Press Q to quit.")
os.system("say translator started")

# Variables
current_sign = ""
last_spoken_time = 0
speak_delay = 2
sentence = ""
last_added_time = 0
add_delay = 2

def speak(text):
    os.system(f"say {text}")

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        if result.hand_landmarks:
            h, w, _ = frame.shape
            for hand in result.hand_landmarks:

                # Draw skeleton
                points = []
                for lm in hand:
                    x, y = int(lm.x * w), int(lm.y * h)
                    points.append((x, y))
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

                connections = [
                    (0,1),(1,2),(2,3),(3,4),
                    (0,5),(5,6),(6,7),(7,8),
                    (0,9),(9,10),(10,11),(11,12),
                    (0,13),(13,14),(14,15),(15,16),
                    (0,17),(17,18),(18,19),(19,20),
                    (5,9),(9,13),(13,17)
                ]
                for start, end in connections:
                    cv2.line(frame, points[start], points[end], (0, 255, 255), 2)

                # Extract landmarks
                landmarks = []
                for lm in hand:
                    landmarks.extend([lm.x, lm.y, lm.z])

                # Predict sign
                prediction = model.predict([landmarks])[0]
                confidence = max(model.predict_proba([landmarks])[0]) * 100

                # Only show if confidence is high
                if confidence > 70:
                    now = time.time()

                    # Speak the sign
                    if prediction != current_sign or (now - last_spoken_time) > speak_delay:
                        speak(prediction)
                        current_sign = prediction
                        last_spoken_time = now

                    # Add to sentence
                    if prediction != current_sign or (now - last_added_time) > add_delay:
                        sentence += prediction
                        last_added_time = now

                    # Show prediction on screen
                    cv2.putText(frame, f"Sign: {prediction}", (30, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 0), 4)
                    cv2.putText(frame, f"Confidence: {confidence:.1f}%", (30, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                else:
                    cv2.putText(frame, "Low confidence...", (30, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

        # Show sentence at bottom
        cv2.putText(frame, f"Sentence: {sentence}", (30, frame.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Instructions
        cv2.putText(frame, "Q = Quit | C = Clear sentence", (30, frame.shape[0] - 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

        cv2.imshow("Sign Language Translator", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            sentence = ""
            print("Sentence cleared!")

cap.release()
cv2.destroyAllWindows()
print("Camera closed.")