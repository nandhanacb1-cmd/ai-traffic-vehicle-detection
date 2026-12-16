from ultralytics import YOLO
import supervision as sv
import cv2
import os


# -----------------------------
# Load YOLO model
# -----------------------------

model = YOLO("yolo11n.pt")


# -----------------------------
# Create ByteTrack tracker
# -----------------------------

tracker = sv.ByteTrack()


# -----------------------------
# Video input/output
# -----------------------------

video_path = "uploads/traffic_video.mp4"

output_path = "outputs/counting_video.mp4"


# -----------------------------
# Open video
# -----------------------------

cap = cv2.VideoCapture(video_path)


width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))


# -----------------------------
# Video writer
# -----------------------------

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)


# -----------------------------
# Counting variables
# -----------------------------

vehicle_ids = set()

vehicle_counts = {

    "car":0,
    "truck":0,
    "bus":0,
    "motorcycle":0

}


# COCO vehicle classes

vehicle_classes = {

    2:"car",
    3:"motorcycle",
    5:"bus",
    7:"truck"

}



print("Vehicle counting started...")


# -----------------------------
# Process frames
# -----------------------------

while True:


    ret, frame = cap.read()


    if not ret:
        break



    # YOLO detection

    results = model(frame)[0]



    # Convert to supervision format

    detections = sv.Detections.from_ultralytics(results)



    # Tracking

    tracked = tracker.update_with_detections(
        detections
    )



    # Count vehicles

    for class_id, tracker_id in zip(
        tracked.class_id,
        tracked.tracker_id
    ):


        if tracker_id not in vehicle_ids:


            vehicle_ids.add(tracker_id)



            if class_id in vehicle_classes:


                vehicle_name = vehicle_classes[class_id]

                vehicle_counts[vehicle_name] += 1



    # Draw boxes

    frame = sv.BoxAnnotator().annotate(
        scene=frame,
        detections=tracked
    )



    # Display statistics

    y = 40

    for vehicle, count in vehicle_counts.items():

        text = f"{vehicle}: {count}"

        cv2.putText(
            frame,
            text,
            (20,y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        y += 40



    total = len(vehicle_ids)


    cv2.putText(
        frame,
        f"Total Vehicles: {total}",
        (20,y+20),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        2
    )


    writer.write(frame)



cap.release()

writer.release()


print("Counting completed!")

print(vehicle_counts)

print("Saved:",output_path)