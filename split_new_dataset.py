import os
import random
import shutil

images_folder = r"dataset/extracted_frames/day"
labels_folder = r"dataset/converted_labels"

output_folder = r"dataset/yolo_dataset"

splits = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1
}

for split in splits:
    os.makedirs(
        f"{output_folder}/images/{split}",
        exist_ok=True
    )
    os.makedirs(
        f"{output_folder}/labels/{split}",
        exist_ok=True
    )


images = [
    f for f in os.listdir(images_folder)
    if f.endswith(".jpg")
]


random.seed(42)
random.shuffle(images)


total = len(images)

train_end = int(total * 0.8)
val_end = int(total * 0.9)


train_images = images[:train_end]
val_images = images[train_end:val_end]
test_images = images[val_end:]


dataset = {
    "train": train_images,
    "val": val_images,
    "test": test_images
}


for split, files in dataset.items():

    for image in files:

        image_src = os.path.join(
            images_folder,
            image
        )

        label_src = os.path.join(
            labels_folder,
            image.replace(".jpg",".txt")
        )

        image_dst = os.path.join(
            output_folder,
            "images",
            split,
            image
        )

        label_dst = os.path.join(
            output_folder,
            "labels",
            split,
            image.replace(".jpg",".txt")
        )


        shutil.copy(image_src, image_dst)

        if os.path.exists(label_src):
            shutil.copy(label_src, label_dst)


print("Dataset split completed")
print("Train:", len(train_images))
print("Val:", len(val_images))
print("Test:", len(test_images))