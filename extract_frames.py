import cv2
import os

video_folder = r"dataset/raw/day/videos"
output_folder = r"dataset/extracted_frames/day"

os.makedirs(output_folder, exist_ok=True)

frame_interval = 1
image_count = 0

for video in os.listdir(video_folder):

    if video.endswith(".mp4"):

        video_path = os.path.join(video_folder, video)

        cap = cv2.VideoCapture(video_path)

        frame_number = 0

        print("Processing:", video)

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if frame_number % frame_interval == 0:

                filename = f"frame_{image_count}.jpg"

                save_path = os.path.join(output_folder, filename)

                cv2.imwrite(save_path, frame)

                image_count += 1

            frame_number += 1

        cap.release()

print("Total extracted images:", image_count)