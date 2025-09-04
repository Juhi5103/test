import os
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import urllib.request
import requests
import mediapipe as mp

# ----------------- EDIT THESE -----------------
INPUT_VIDEO_PATH = "C:/Users/Dell/OneDrive/Desktop/action/video.mp4"   # local video
OUTPUT_VIDEO_PATH = "C:/Users/Dell/OneDrive/Desktop/action/output.mp4"
# ----------------------------------------------

# ----------------- MediaPipe Pose -----------------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

# ----------------- MoViNet Model -----------------
MOVINET_URL = "https://tfhub.dev/tensorflow/movinet/a2/base/kinetics-600/classification/3"
LABELS_URL = ("https://raw.githubusercontent.com/tensorflow/models/"
              "f8af2291cced43fc9f1d9b41ddbf772ae7b0d7d2/official/projects/movinet/files/kinetics_600_labels.txt")

print("Loading MoViNet model...")
model = hub.load(MOVINET_URL)
sig = model.signatures['serving_default']

print("Loading labels...")
with urllib.request.urlopen(LABELS_URL) as f:
    labels = [l.decode("utf-8").strip() for l in f.readlines()]

# ----------------- Helper functions -----------------
def preprocess_frame(frame, size=(224,224)):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, size)
    return img.astype(np.float32) / 255.0

def draw_action_label(frame, text):
    cv2.rectangle(frame, (5,5), (300,40), (0,0,0), -1)
    cv2.putText(frame, f"Action: {text}", (10,30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    return frame

# ----------------- Video Processing -----------------
cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (W,H))

frames = []
window = 32    # temporal window for MoViNet
current_label = "detecting..."

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ---- MediaPipe Pose (skeleton) ----
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    # ---- Collect frames for MoViNet ----
    img = preprocess_frame(frame)
    frames.append(img)
    if len(frames) > window:
        frames.pop(0)

    # ---- Predict action ----
    if len(frames) == window:
        clip = np.expand_dims(np.array(frames), 0)  # shape (1,32,224,224,3)
        outputs = sig(image=tf.constant(clip))
        logits = outputs["classifier_head"].numpy()[0]
        pred_id = int(np.argmax(logits))
        current_label = labels[pred_id]

    # ---- Draw action label ----
    frame = draw_action_label(frame, current_label)

    # ---- Save output ----
    out.write(frame)
    cv2.imshow("Action Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"✅ Done! Output saved at {OUTPUT_VIDEO_PATH}")
