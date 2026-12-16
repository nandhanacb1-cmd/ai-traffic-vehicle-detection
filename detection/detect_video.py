from ultralytics import YOLO
import cv2
import os


# Load YOLO model
model = YOLO("yolo11n.pt")


# Video path
video_path = "uploads/traffic_video.mp4"


# Check video exists
if not os.path.exists(video_path):
    print("Video not found!")
    exit()


# Open video
cap = cv2.VideoCapture(video_path)


# Get video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))


# Create output folder
os.makedirs("outputs", exist_ok=True)


# Output video path
output_path = "outputs/detected_video.mp4"


# Video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)


print("Processing video...")


while True:

    ret, frame = cap.read()

    if not ret:
        break


    # YOLO detection
    results = model(frame)


    # Draw bounding boxes
    annotated_frame = results[0].plot()


    # Save frame
    writer.write(annotated_frame)



# Release resources
cap.release()
writer.release()


print("Video processing completed!")
print("Saved:", output_path)