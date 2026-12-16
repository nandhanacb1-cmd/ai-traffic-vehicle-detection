import os
import shutil

splits = ["train", "val", "test"]

image_source = "dataset/extracted_frames/day"
label_source = "dataset/converted_labels"

for split in splits:

    image_folder = f"dataset/yolo_dataset/images/{split}"
    label_folder = f"dataset/yolo_dataset/labels/{split}"

    os.makedirs(label_folder, exist_ok=True)

    for image in os.listdir(image_folder):

        if image.endswith(".jpg"):

            label_name = image.replace(".jpg", ".txt")

            source_label = os.path.join(label_source, label_name)
            destination_label = os.path.join(label_folder, label_name)

            if os.path.exists(source_label):
                shutil.copy(source_label, destination_label)

print("YOLO labels prepared successfully!")