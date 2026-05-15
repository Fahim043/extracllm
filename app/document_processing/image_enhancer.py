import cv2
import numpy as np
from PIL import Image
from .image_quality import pil_to_cv
from .schemas import PageQuality


def cv_to_pil(cv_img: np.ndarray) -> Image.Image:
    if len(cv_img.shape) == 2:
        return Image.fromarray(cv_img)
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def upscale_if_needed(gray: np.ndarray, quality: PageQuality) -> np.ndarray:
    if "low_resolution" in quality.quality_flags:
        return cv2.resize(gray, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
    return gray


def apply_clahe(gray: np.ndarray) -> np.ndarray:
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def denoise_if_needed(gray: np.ndarray, quality: PageQuality) -> np.ndarray:
    if "blurry_or_soft_text" in quality.quality_flags or "low_contrast" in quality.quality_flags:
        return cv2.fastNlMeansDenoising(gray, h=12)
    return gray


def sharpen(gray: np.ndarray) -> np.ndarray:
    
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(gray, -1, kernel)


def threshold_if_needed(gray: np.ndarray, quality: PageQuality) -> np.ndarray:
    
    if "low_contrast" in quality.quality_flags or "too_dark" in quality.quality_flags:
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )
    return gray


def enhance_for_ocr(image: Image.Image, quality: PageQuality) -> Image.Image:
    
    cv_img = pil_to_cv(image)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    gray = upscale_if_needed(gray, quality)

    if "low_contrast" in quality.quality_flags or "too_dark" in quality.quality_flags or "too_bright" in quality.quality_flags:
        gray = apply_clahe(gray)

    gray = denoise_if_needed(gray, quality)
    gray = sharpen(gray)
    gray = threshold_if_needed(gray, quality)

    return cv_to_pil(gray)