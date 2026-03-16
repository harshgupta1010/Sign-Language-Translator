import cv2
import mediapipe as mp
import numpy as np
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

# Initialize MediaPipe new API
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

# ---- SETTINGS ----
SIGNS = ['A', 'B', 'C', 'D', 'E',
         'F', 'G', 'H', 'I', 'J']

SAMPLES_PER_SIGN = 200
DATASET_DIR = "dataset"
# ------------------

# Create dataset folder
os.makedirs(DATASET_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    for sign in SIGNS:
        print(f"\n--- Get ready to show sign: {sign} ---")
        print("Press SPACEBAR when ready to start recording...")

        # Wait for spacebar
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            # Draw landmarks if hand visible
            if result.hand_landmarks:
                h, w, _ = frame.shape
                for hand in result.hand_landmarks:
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

            cv2.putText(frame, f"GET READY: Sign '{sign}'", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            cv2.putText(frame, "Press SPACEBAR to start recording", (30, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("Data Collection", frame)

            key = cv2.waitKey(1)
            if key == 32:  # Spacebar
                break
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                exit()

        # Start collecting samples
        collected = 0
        data = []

        while collected < SAMPLES_PER_SIGN:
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

                    # Extract 63 landmark values
                    landmarks = []
                    for lm in hand:
                        landmarks.extend([lm.x, lm.y, lm.z])

                    data.append(landmarks)
                    collected += 1

                cv2.putText(frame, f"Recording '{sign}': {collected}/{SAMPLES_PER_SIGN}",
                            (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "No hand detected! Show your hand", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Data Collection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Save data for this sign
        np.save(os.path.join(DATASET_DIR, f"{sign}.npy"), np.array(data))
        print(f"✅ Saved {collected} samples for sign '{sign}'")

cap.release()
cv2.destroyAllWindows()
print("\n🎉 Data collection complete! Check your dataset folder.")