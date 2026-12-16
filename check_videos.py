import cv2
import os

folder = r"dataset/raw/day/videos"

for file in os.listdir(folder):
    if file.endswith(".mp4"):

        path = os.path.join(folder, file)

        cap = cv2.VideoCapture(path)

        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        duration = frames / fps

        print("\nVideo:", file)
        print("FPS:", fps)
        print("Total Frames:", int(frames))
        print("Duration:", round(duration, 2), "seconds")

        cap.release()