from typing import Tuple, Dict, Any
from PIL import Image
import pytesseract

from app.config import OCR_LANGUAGES, OCR_PSM, OCR_OEM


def run_tesseract_ocr(image: Image.Image) -> Tuple[str, float]:
    """
    Runs multilingual OCR using Tesseract.

    Default language:
        eng+ben

    This supports English + Bangla if both language packs are installed.
    """
    config = f"--oem {OCR_OEM} --psm {OCR_PSM}"

    text = pytesseract.image_to_string(
        image,
        lang=OCR_LANGUAGES,
        config=config,
    )

    data = pytesseract.image_to_data(
        image,
        lang=OCR_LANGUAGES,
        config=config,
        output_type=pytesseract.Output.DICT,
    )

    confidences = []
    for conf in data.get("conf", []):
        try:
            value = float(conf)
            if value >= 0:
                confidences.append(value)
        except Exception:
            continue

    avg_conf = sum(confidences) / len(confidences) / 100.0 if confidences else 0.0

    return text.strip(), round(avg_conf, 4)


def get_available_tesseract_languages() -> Dict[str, Any]:
    """
    Helper for debugging OCR language availability.
    """
    try:
        langs = pytesseract.get_languages(config="")
        return {
            "ok": True,
            "languages": langs,
            "configured_languages": OCR_LANGUAGES,
            "missing_configured_languages": [
                lang for lang in OCR_LANGUAGES.split("+") if lang not in langs
            ],
        }
    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
            "configured_languages": OCR_LANGUAGES,
        }