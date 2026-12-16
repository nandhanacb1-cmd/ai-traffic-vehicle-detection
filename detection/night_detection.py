from ultralytics import YOLO
import cv2
import os
import sys
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from utils.preprocessing import (
    gamma_correction,
    apply_clahe
)


# -----------------------------
# Load YOLOv11 model
# -----------------------------

model = YOLO("yolo11n.pt")


# -----------------------------
# Input and output paths
# -----------------------------

video_path = "uploads/night_video.mp4"

output_path = "outputs/night_detected_video.mp4"


# -----------------------------
# Open video
# -----------------------------

cap = cv2.VideoCapture(video_path)


if not cap.isOpened():
    print("Error: Cannot open video")
    exit()


width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

fps = int(
    cap.get(cv2.CAP_PROP_FPS)
)


# -----------------------------
# Create video writer
# -----------------------------

fourcc = cv2.VideoWriter_fourcc(*"mp4v")


writer = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)


print("Night detection started...")


# -----------------------------
# Process frames
# -----------------------------

while True:

    ret, frame = cap.read()


    if not ret:
        break


    # Improve night visibility

    enhanced_frame = gamma_correction(
        frame,
        gamma=1.5
    )


    enhanced_frame = apply_clahe(
        enhanced_frame
    )


    # YOLO detection

    results = model(
        enhanced_frame
    )


    annotated_frame = results[0].plot()


    # Save frame

    writer.write(
        annotated_frame
    )


cap.release()

writer.release()


print("Night detection completed!")
print("Saved:", output_path)