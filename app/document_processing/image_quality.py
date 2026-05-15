import cv2
import numpy as np
from PIL import Image
from .schemas import PageQuality


def pil_to_cv(image: Image.Image) -> np.ndarray:
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def assess_image_quality(image: Image.Image) -> PageQuality:
    cv_img = pil_to_cv(image)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape[:2]

    # Laplacian variance: lower means blurrier.
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    flags = []

    if width < 1000 or height < 1000:
        flags.append("low_resolution")

    if blur_score < 80:
        flags.append("blurry_or_soft_text")

    if contrast < 35:
        flags.append("low_contrast")

    if brightness < 70:
        flags.append("too_dark")

    if brightness > 220:
        flags.append("too_bright")

    return PageQuality(
        width=width,
        height=height,
        blur_score=round(blur_score, 2),
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
        quality_flags=flags,
    )