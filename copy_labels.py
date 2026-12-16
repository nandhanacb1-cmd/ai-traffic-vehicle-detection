import os
import shutil


source_labels = "dataset/auto_labels"

image_folders = [
    "train",
    "val",
    "test"
]


for folder in image_folders:

    image_path = f"dataset/yolo_dataset/images/{folder}"
    label_path = f"dataset/yolo_dataset/labels/{folder}"

    os.makedirs(label_path, exist_ok=True)


    for image in os.listdir(image_path):

        if image.endswith(".jpg"):

            label = image.replace(".jpg",".txt")

            source = os.path.join(
                source_labels,
                label
            )

            destination = os.path.join(
                label_path,
                label
            )


            if os.path.exists(source):

                shutil.copy(
                    source,
                    destination
                )


print("Labels copied successfully")