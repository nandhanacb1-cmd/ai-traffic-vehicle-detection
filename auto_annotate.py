from ultralytics import YOLO
import os

model = YOLO("yolo11x.pt")

input_folder = "dataset/extracted_frames/day"
output_folder = "dataset/auto_labels"

os.makedirs(output_folder, exist_ok=True)

for image in os.listdir(input_folder):

    if image.endswith(".jpg"):

        image_path = os.path.join(input_folder, image)

        results = model(image_path, conf=0.25)

        label_file = os.path.join(
            output_folder,
            image.replace(".jpg", ".txt")
        )

        with open(label_file, "w") as f:

            for r in results:
                for box in r.boxes:

                    cls = int(box.cls[0])

                    x, y, w, h = box.xywhn[0]

                    f.write(
                        f"{cls} {x} {y} {w} {h}\n"
                    )

print("Auto annotation completed")