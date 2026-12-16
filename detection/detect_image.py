from ultralytics import YOLO
import cv2
import os

# Load YOLO model
model = YOLO("yolo11n.pt")

# Image path
image_path = "uploads/traffic.jpg"

# Check image exists
if not os.path.exists(image_path):
    print(f"Image not found: {image_path}")
    exit()

# Read image
image = cv2.imread(image_path)

# Run detection
results = model(image)

# Draw detections
annotated = results[0].plot()

# Create output folder if needed
os.makedirs("outputs", exist_ok=True)

# Save output image
output_path = "outputs/detected_image.jpg"
cv2.imwrite(output_path, annotated)

print(f"Detection completed!")
print(f"Output saved to: {output_path}")