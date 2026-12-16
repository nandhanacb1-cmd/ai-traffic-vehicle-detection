from ultralytics import YOLO
import supervision as sv
import cv2
import os


# Load YOLO model
model = YOLO("yolo11n.pt")


# Create ByteTrack tracker
tracker = sv.ByteTrack()


# Input video
video_path = "uploads/traffic_video.mp4"


# Output video
output_path = "outputs/tracked_video.mp4"


# Open video
cap = cv2.VideoCapture(video_path)


# Video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))


# Video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)


print("Tracking started...")


while True:

    ret, frame = cap.read()

    if not ret:
        break


    # YOLO detection
    results = model(frame)[0]


    # Convert YOLO output to supervision format
    detections = sv.Detections.from_ultralytics(results)


    # Track objects
    tracked_objects = tracker.update_with_detections(
        detections
    )


    # Draw tracking results
    labels = []

    for xyxy, tracker_id, class_id in zip(
        tracked_objects.xyxy,
        tracked_objects.tracker_id,
        tracked_objects.class_id
    ):

        label = f"ID {tracker_id}"
        labels.append(label)


    frame = sv.BoxAnnotator().annotate(
        scene=frame,
        detections=tracked_objects
    )


    frame = sv.LabelAnnotator().annotate(
        scene=frame,
        detections=tracked_objects,
        labels=labels
    )


    writer.write(frame)



cap.release()
writer.release()


print("Tracking completed!")
print("Saved:", output_path)