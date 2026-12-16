import os

input_folder = r"dataset/auto_labels"
output_folder = r"dataset/converted_labels"

os.makedirs(output_folder, exist_ok=True)

# YOLO COCO IDs -> our project IDs
class_map = {
    2: 0,   # car -> car
    1: 1,   # bicycle -> bike
    3: 1,   # motorcycle -> bike
    5: 3,   # bus -> bus
    7: 4    # truck -> lorry

}

converted_count = 0

for file in os.listdir(input_folder):

    if file.endswith(".txt"):

        input_path = os.path.join(input_folder, file)
        output_path = os.path.join(output_folder, file)

        new_labels = []

        with open(input_path, "r") as f:
            lines = f.readlines()

        for line in lines:

            values = line.strip().split()

            if len(values) < 5:
                continue

            old_class = int(values[0])

            if old_class in class_map:

                new_class = class_map[old_class]

                new_line = (
                    f"{new_class} "
                    + " ".join(values[1:])
                    + "\n"
                )

                new_labels.append(new_line)

        with open(output_path, "w") as f:
            f.writelines(new_labels)

        converted_count += 1


print("Label conversion completed")
print("Converted files:", converted_count)