# ---------------------------------------------------------------------------
# chest/image.py
# Image pre-processing utilities: deblur, smart crop.
# ---------------------------------------------------------------------------

import cv2
import numpy as np


def deblur_image(img: np.ndarray) -> np.ndarray:
    logger.debug("[Image] Applying deblur_image (unsharp mask)")
    """Apply sharpening kernel. Used when Laplacian variance < 80."""
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)


def smart_crop_stickers(img: np.ndarray) -> np.ndarray:
    logger.debug("[Image] Applying smart_crop_stickers")
    """
    Finds all prominent white/light stickers on the image and crops the image
    to a bounding box that encompasses all of them.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)

    # Adaptive thresholding to find light regions on dark background
    _, thresh = cv2.threshold(blurred, 180, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 50))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h_img, w_img = img.shape[:2]
    min_area = (h_img * w_img) * 0.02

    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]

    if not valid_contours:
        # Fallback to Otsu if fixed threshold failed to find large bright spots
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]

    if not valid_contours:
        return img

    x_min, y_min = w_img, h_img
    x_max, y_max = 0, 0

    for cnt in valid_contours:
        x, y, w, h = cv2.boundingRect(cnt)
        x_min = min(x_min, x)
        y_min = min(y_min, y)
        x_max = max(x_max, x + w)
        y_max = max(y_max, y + h)

    pad = 50
    x_min = max(0, x_min - pad)
    y_min = max(0, y_min - pad)
    x_max = min(w_img, x_max + pad)
    y_max = min(h_img, y_max + pad)

    return img[y_min:y_max, x_min:x_max]
