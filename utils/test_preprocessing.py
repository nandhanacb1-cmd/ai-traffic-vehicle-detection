import cv2

from preprocessing import (
    adjust_brightness,
    gamma_correction,
    apply_clahe
)


image_path = "uploads/night.jpg"


image = cv2.imread(image_path)


if image is None:
    print("Image not found!")
    print("Check uploads/night.jpg")
    exit()


bright = adjust_brightness(image)

gamma = gamma_correction(image)

clahe = apply_clahe(image)


cv2.imwrite(
    "outputs/bright.jpg",
    bright
)

cv2.imwrite(
    "outputs/gamma.jpg",
    gamma
)

cv2.imwrite(
    "outputs/clahe.jpg",
    clahe
)


print("Enhancement completed")