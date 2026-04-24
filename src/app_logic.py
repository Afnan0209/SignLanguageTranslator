import cv2
import mediapipe as mp
import numpy as np
import json
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from src.utils_drawing import draw_prediction

# ── Import model architecture (Person 2's file) ──────────────
from src.model_architecture import get_model, SEQUENCE_LENGTH, INPUT_SIZE

# =========================
# Configuration
# =========================
MODEL_PATH   = "models/sign_model.pth"
LABELS_PATH  = "labels.json"
TASK_FILE    = "hand_landmarker.task"   # Person 1's file — must be in project root
MODEL_TYPE   = "gru"

# =========================
# Load Labels
# =========================
with open(LABELS_PATH, "r") as f:
    id_to_label = json.load(f)          # { "0": "Holiday", "1": "Smile", ... }

num_classes = len(id_to_label)

# =========================
# Load Trained Model
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = get_model(MODEL_TYPE, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

print(f"Model loaded from {MODEL_PATH}")
print(f"Classes: {id_to_label}")
print(f"Device : {device}")

# =========================
# MediaPipe Setup (new Tasks API)
# =========================
base_options = mp_python.BaseOptions(model_asset_path=TASK_FILE)
options      = vision.HandLandmarkerOptions(
    base_options                  = base_options,
    num_hands                     = 2,
    min_hand_detection_confidence = 0.7,
    min_hand_presence_confidence  = 0.5,
    min_tracking_confidence       = 0.5,
    running_mode                  = vision.RunningMode.VIDEO
)
detector = vision.HandLandmarker.create_from_options(options)

# =========================
# 30-Frame Sequence Buffer
# =========================
sequence_buffer      = []
CONFIDENCE_THRESHOLD = 0.2  # The 10-sample model peaks at ~0.4 confidence. 0.2 hits all the correct predictions while avoiding random drops.

# =========================
# Extract landmarks from both hands (126 features)
# =========================
def extract_landmarks(result):
    if result.hand_landmarks:
        hand = []
        for lm in result.hand_landmarks[0]:   # take first detected hand
            hand.extend([lm.x, lm.y, lm.z])
        return hand[:63]                      # ensure exactly 63
    return [0.0] * 63

# =========================
# Run Model on 30-Frame Sequence
# =========================
def predict_sequence(sequence):
    x = torch.tensor(np.array(sequence), dtype=torch.float32)  # (30, INPUT_SIZE)
    x = x.unsqueeze(0).to(device)                               # (1, 30, INPUT_SIZE)

    with torch.no_grad():
        logits     = model(x)
        probs      = torch.softmax(logits, dim=1)
        confidence = probs.max().item()
        class_idx  = probs.argmax().item()

    if confidence < CONFIDENCE_THRESHOLD:
        return "..."

    return id_to_label[str(class_idx)]


def run_app():
    # =========================
    # Webcam
    # =========================
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Webcam not accessible")
        return
    else:
        print("Webcam opened. Press Q to quit.")

    # =========================
    # Main Loop
    # =========================
    prediction_text = ""

    HAND_CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17)
    ]

    frame_timestamp_ms = 0

    prediction_text = "Initializing..."
    last_valid_prediction = ""
    frames_since_valid = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # New Tasks API — needs mediapipe Image + video timestamp
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        # Webcams often return 0.0 for CAP_PROP_POS_MSEC, causing mediapipe to drop or crash.
        # Ensure monotonically increasing timestamps manually:
        frame_timestamp_ms += 33  # ~30 FPS assumption
        result    = detector.detect_for_video(mp_image, frame_timestamp_ms)

        # Draw hand landmarks manually (new API does not use mp_drawing)
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                h, w, _ = frame.shape
                # Draw dots on each landmark
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
                # Draw connections between landmarks
               
                for connection in HAND_CONNECTIONS:
                    start  = hand_landmarks[connection[0]]
                    end    = hand_landmarks[connection[1]]
                    sx, sy = int(start.x * w), int(start.y * h)
                    ex, ey = int(end.x * w),   int(end.y * h)
                    cv2.line(frame, (sx, sy), (ex, ey), (255, 255, 255), 1)

        # Extract landmarks for this frame
        frame_landmarks = extract_landmarks(result)
        global sequence_buffer
        sequence_buffer.append(frame_landmarks)

        # Keep only last 30 frames
        if len(sequence_buffer) > SEQUENCE_LENGTH:
            sequence_buffer.pop(0)

        # Once we have 30 frames -> predict
        if len(sequence_buffer) == SEQUENCE_LENGTH:
            # Skip prediction if hands are completely out of frame (all zeros) to avoid garbage outputs
            if np.all(np.array(sequence_buffer[-1]) == 0.0):
                pred = "..."
            else:
                pred = predict_sequence(sequence_buffer)
            # Smoothing: Keep prediction on screen for a bit so it doesn't flicker
            if pred != "...":
                last_valid_prediction = pred
                frames_since_valid = 0
            else:
                frames_since_valid += 1
                
            if last_valid_prediction and frames_since_valid < 45: # Hold text for 1.5 seconds
                prediction_text = last_valid_prediction
            else:
                prediction_text = "..."

        # Draw prediction text on frame
        frame = draw_prediction(frame, prediction_text)

        # Green progress bar at bottom — fills as frames are collected
        progress = int((len(sequence_buffer) / SEQUENCE_LENGTH) * 640)
        cv2.rectangle(frame, (0, frame.shape[0] - 8), (progress, frame.shape[0]), (0, 255, 0), -1)

        cv2.imshow("Sign Language Translator", frame)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()