import cv2
import numpy as np


def adjust_brightness(image, value=30):

    """
    Increase brightness
    """

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    h, s, v = cv2.split(hsv)

    v = np.clip(
        v + value,
        0,
        255
    )

    final = cv2.merge(
        (h, s, v)
    )

    return cv2.cvtColor(
        final,
        cv2.COLOR_HSV2BGR
    )



def gamma_correction(image, gamma=1.5):

    """
    Improve dark images
    """

    inv_gamma = 1.0 / gamma


    table = np.array(
        [
            ((i / 255.0) ** inv_gamma) * 255
            for i in np.arange(0,256)
        ]
    ).astype("uint8")


    return cv2.LUT(
        image,
        table
    )



def apply_clahe(image):

    """
    Improve contrast
    """

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )


    l,a,b = cv2.split(lab)


    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8,8)
    )


    cl = clahe.apply(l)


    merged = cv2.merge(
        (cl,a,b)
    )


    return cv2.cvtColor(
        merged,
        cv2.COLOR_LAB2BGR
    )