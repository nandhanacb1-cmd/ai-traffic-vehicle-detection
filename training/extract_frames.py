import cv2
import os


# Input folder containing videos

input_folder = "dataset/raw/day/videos"


# Output folder for extracted images

output_folder = "dataset/raw/day/images"


os.makedirs(
    output_folder,
    exist_ok=True
)


frame_number = 0


print("Starting frame extraction...")


# Read all files

for file in os.listdir(input_folder):

    if file.endswith(".mp4"):

        video_path = os.path.join(
            input_folder,
            file
        )

        print("Processing:", file)


        cap = cv2.VideoCapture(video_path)


        count = 0


        while True:

            ret, frame = cap.read()


            if not ret:
                break


            # Save every 15th frame

            if count % 15 == 0:


                image_name = (
                    f"{output_folder}/"
                    f"frame_{frame_number}.jpg"
                )


                cv2.imwrite(
                    image_name,
                    frame
                )


                frame_number += 1


            count += 1


        cap.release()



print("Frame extraction completed!")
print(
    "Total images created:",
    frame_number
)