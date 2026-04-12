# ============================================================
# preprocess.py  —  Phase 1: Data & Preprocessing (Krish)
# What this script does:
#   1. Reads every video from raw_videos/
#   2. Goes through each video frame by frame
#   3. Uses MediaPipe to find hand landmarks in each frame
#   4. Saves those landmarks as a .npy file in dataset_landmarks/
#   5. Writes a metadata.csv that maps each file to its label
# ============================================================

import cv2          # OpenCV  — reads video files frame by frame
import mediapipe as mp  # MediaPipe — detects hand landmarks
import numpy as np  # NumPy   — saves data as arrays (.npy files)
import pandas as pd # Pandas  — creates the metadata.csv file
import os           # os      — helps us read folder/file paths

# ── Folder paths ────────────────────────────────────────────
RAW_VIDEOS_DIR   = "raw_videos"        # folder where your .mp4 files are
LANDMARKS_DIR    = "dataset_landmarks" # folder where .npy files will be saved

# Create the output folder if it doesn't exist yet
os.makedirs(LANDMARKS_DIR, exist_ok=True)

# ── MediaPipe setup ─────────────────────────────────────────
# mp_hands is the MediaPipe hand-detection tool
mp_hands = mp.solutions.hands

# We create a "Hands" detector:
#   static_image_mode=False  → optimized for video (not single photos)
#   max_num_hands=2          → detect up to 2 hands at once
#   min_detection_confidence → how sure MediaPipe must be before saying "yes, that's a hand"
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5
)

# ── Helper function: extract landmarks from one video ────────
def extract_landmarks(video_path):
    """
    Opens a video file, reads every frame,
    runs MediaPipe on each frame,
    and returns a list of landmark arrays.
    Returns None if no hand was detected in any frame.
    """

    # Open the video file using OpenCV
    cap = cv2.VideoCapture(video_path)

    # This list will store one numpy array per frame
    all_frames_landmarks = []

    # Loop through every frame of the video
    while True:
        # Read the next frame
        # ret  = True if frame was read successfully, False if video ended
        # frame = the actual image (as a numpy array of pixels)
        ret, frame = cap.read()

        # If ret is False, we've reached the end of the video — stop looping
        if not ret:
            break

        # MediaPipe needs the image in RGB color (OpenCV gives BGR by default)
        # So we convert the color order
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run the hand detector on this frame
        results = hands_detector.process(frame_rgb)

        # Check if any hand was detected in this frame
        if results.multi_hand_landmarks:
            # Take the FIRST detected hand (index 0)
            hand = results.multi_hand_landmarks[0]

            # Each hand has 21 landmarks (fingertips, knuckles, wrist etc.)
            # Each landmark has x, y, z coordinates
            # We flatten them into a single list of 63 numbers (21 x 3)
            frame_landmarks = []
            for landmark in hand.landmark:
                frame_landmarks.append(landmark.x)  # horizontal position
                frame_landmarks.append(landmark.y)  # vertical position
                frame_landmarks.append(landmark.z)  # depth

            # Add this frame's 63 numbers to our list
            all_frames_landmarks.append(frame_landmarks)

        else:
            # No hand detected in this frame — fill with zeros
            # This keeps all videos the same shape
            all_frames_landmarks.append([0.0] * 63)

    # Release (close) the video file
    cap.release()

    # If we got zero frames, something went wrong — return None
    if len(all_frames_landmarks) == 0:
        return None

    # Convert our list to a NumPy array
    # Final shape: (number_of_frames, 63)
    return np.array(all_frames_landmarks)


# ── Main processing loop ─────────────────────────────────────
print("Starting preprocessing...")
print(f"Looking for videos in: {RAW_VIDEOS_DIR}/")
print("-" * 40)

# This list will collect rows for our metadata.csv
metadata_rows = []

# Get all files in the raw_videos folder
video_files = os.listdir(RAW_VIDEOS_DIR)

# Filter: only keep .mp4 files
video_files = [f for f in video_files if f.endswith(".mp4")]

# If no videos found, warn the user
if len(video_files) == 0:
    print("ERROR: No .mp4 files found in raw_videos/ folder!")
    print("Make sure your videos are named like: Candy_001.mp4")
    exit()

print(f"Found {len(video_files)} video(s) to process.\n")

# Process each video one by one
for video_filename in video_files:

    # Full path to the video file
    video_path = os.path.join(RAW_VIDEOS_DIR, video_filename)

    # Extract the label from the filename
    # Example: "Candy_001.mp4"  →  split by "_"  →  first part = "Candy"
    label = video_filename.split("_")[0]

    print(f"Processing: {video_filename}  |  Label: {label}")

    # Run our landmark extraction function on this video
    landmarks = extract_landmarks(video_path)

    # If extraction failed (no frames), skip this video
    if landmarks is None:
        print(f"  WARNING: Could not extract landmarks from {video_filename}. Skipping.")
        continue

    # Create the output filename  e.g.  "Candy_001.npy"
    npy_filename = video_filename.replace(".mp4", ".npy")

    # Full path where we'll save the .npy file
    npy_path = os.path.join(LANDMARKS_DIR, npy_filename)

    # Save the numpy array to disk
    np.save(npy_path, landmarks)

    print(f"  Saved: {npy_filename}  |  Shape: {landmarks.shape}")

    # Add a row to our metadata list
    metadata_rows.append({
        "filename": npy_filename,  # e.g.  Candy_001.npy
        "label":    label          # e.g.  Candy
    })

# ── Save metadata.csv ────────────────────────────────────────
# Convert our list of rows into a Pandas DataFrame (like a table)
metadata_df = pd.DataFrame(metadata_rows)

# Save it as a CSV file in the project root folder
metadata_df.to_csv("metadata.csv", index=False)

print("-" * 40)
print(f"Done! Processed {len(metadata_rows)} video(s).")
print(f"Landmarks saved in:  {LANDMARKS_DIR}/")
print(f"Metadata saved as:   metadata.csv")
print("\nYour metadata.csv looks like this:")
print(metadata_df.to_string(index=False))