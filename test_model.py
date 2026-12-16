from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

results = model.predict(
    source="dataset/yolo_dataset/images/test",
    save=True,
    conf=0.5
)

print("Testing completed")