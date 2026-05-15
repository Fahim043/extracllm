import json
import shutil
import uuid
from pathlib import Path
from typing import List

from PIL import Image

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover - exercised in lean local environments
    fitz = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

try:
    from docx import Document as DocxDocument
except ImportError:  # pragma: no cover
    DocxDocument = None

from app.config import (
    RAW_DIR,
    PROCESSED_DIR,
    OUTPUTS_DIR,
    MIN_NATIVE_TEXT_CHARS,
    LOW_OCR_CONFIDENCE,
    SUPPORTED_EXTENSIONS,
)

from .schemas import (
    ExtractedPage,
    DocumentExtractionResult,
    ProcessingSummary,
)

from .image_quality import assess_image_quality
from .image_enhancer import enhance_for_ocr
from .ocr_engine import run_tesseract_ocr
from .structured_extractor import extract_structured_data


def save_upload_to_disk(upload_file) -> tuple[str, Path]:
    original_name = upload_file.filename or "uploaded_file"
    ext = Path(original_name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")

    document_id = f"doc_{uuid.uuid4().hex[:12]}"
    doc_dir = RAW_DIR / document_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    raw_path = doc_dir / original_name

    with raw_path.open("wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)

    return document_id, raw_path


def is_native_text_usable(text: str) -> bool:
    cleaned = text.strip()
    if len(cleaned) < MIN_NATIVE_TEXT_CHARS:
        return False

    alpha_num = sum(ch.isalnum() for ch in cleaned)
    ratio = alpha_num / max(len(cleaned), 1)

    if ratio < 0.45:
        return False

    return True


def render_pdf_page_to_image(page, zoom: float = 2.5) -> Image.Image:
    """
    zoom=2.5 roughly gives OCR-friendly resolution.
    """
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def save_processed_image(image: Image.Image, document_id: str, page_number: int) -> str:
    out_dir = PROCESSED_DIR / document_id
    out_dir.mkdir(parents=True, exist_ok=True)

    image_path = out_dir / f"page_{page_number}_enhanced.png"
    image.save(image_path)

    return str(image_path)


def process_image_page(
    image: Image.Image,
    document_id: str,
    page_number: int,
) -> ExtractedPage:
    quality = assess_image_quality(image)
    enhanced_image = enhance_for_ocr(image, quality)
    processed_image_path = save_processed_image(enhanced_image, document_id, page_number)

    text, confidence = run_tesseract_ocr(enhanced_image)

    flags = list(quality.quality_flags)

    if confidence < LOW_OCR_CONFIDENCE:
        flags.append("manual_review_required")

    if not text.strip():
        flags.append("no_text_extracted")

    return ExtractedPage(
        page_number=page_number,
        extraction_method="ocr_enhanced",
        text=text,
        confidence=confidence,
        quality=quality,
        quality_flags=flags,
        processed_image_path=processed_image_path,
    )


def process_pdf(raw_path: Path, document_id: str) -> List[ExtractedPage]:
    pages: List[ExtractedPage] = []

    if fitz is None:
        if PdfReader is None:
            raise RuntimeError(
                "PDF support requires PyMuPDF or pypdf. Install requirements.txt first."
            )

        reader = PdfReader(str(raw_path))
        for idx, page in enumerate(reader.pages, start=1):
            native_text = (page.extract_text() or "").strip()
            pages.append(
                ExtractedPage(
                    page_number=idx,
                    extraction_method="native_pdf_text_pypdf",
                    text=native_text,
                    confidence=1.0 if native_text else 0.0,
                    quality=None,
                    quality_flags=[] if native_text else ["no_text_extracted", "ocr_unavailable"],
                    processed_image_path=None,
                )
            )
        return pages

    pdf = fitz.open(raw_path)

    for idx, page in enumerate(pdf, start=1):
        native_text = page.get_text("text").strip()

        if is_native_text_usable(native_text):
            pages.append(
                ExtractedPage(
                    page_number=idx,
                    extraction_method="native_pdf_text",
                    text=native_text,
                    confidence=1.0,
                    quality=None,
                    quality_flags=[],
                    processed_image_path=None,
                )
            )
        else:
            image = render_pdf_page_to_image(page)
            extracted_page = process_image_page(
                image=image,
                document_id=document_id,
                page_number=idx,
            )
            pages.append(extracted_page)

    pdf.close()
    return pages


def process_docx(raw_path: Path) -> List[ExtractedPage]:
    if DocxDocument is None:
        raise RuntimeError("DOCX support requires python-docx. Install requirements.txt first.")

    doc = DocxDocument(raw_path)

    paragraphs = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            paragraphs.append(text)

    # Also extract table text.
    table_texts = []
    for table in doc.tables:
        for row in table.rows:
            row_values = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_values:
                table_texts.append(" | ".join(row_values))

    full_text = "\n".join(paragraphs + table_texts).strip()

    return [
        ExtractedPage(
            page_number=1,
            extraction_method="docx_text",
            text=full_text,
            confidence=1.0 if full_text else 0.0,
            quality=None,
            quality_flags=[] if full_text else ["no_text_extracted"],
            processed_image_path=None,
        )
    ]


def process_txt(raw_path: Path) -> List[ExtractedPage]:
    text = raw_path.read_text(encoding="utf-8", errors="ignore").strip()

    return [
        ExtractedPage(
            page_number=1,
            extraction_method="txt_text",
            text=text,
            confidence=1.0 if text else 0.0,
            quality=None,
            quality_flags=[] if text else ["no_text_extracted"],
            processed_image_path=None,
        )
    ]


def process_image_file(raw_path: Path, document_id: str) -> List[ExtractedPage]:
    image = Image.open(raw_path).convert("RGB")
    page = process_image_page(
        image=image,
        document_id=document_id,
        page_number=1,
    )
    return [page]


def build_processing_summary(pages: List[ExtractedPage]) -> ProcessingSummary:
    total_pages = len(pages)
    native_text_pages = sum(1 for p in pages if p.extraction_method in ["native_pdf_text", "docx_text", "txt_text"])
    ocr_pages = sum(1 for p in pages if p.extraction_method == "ocr_enhanced")
    enhanced_pages = ocr_pages

    low_confidence_pages = [
        p.page_number
        for p in pages
        if p.confidence < LOW_OCR_CONFIDENCE or "manual_review_required" in p.quality_flags
    ]

    ocr_confidences = [
        p.confidence
        for p in pages
        if p.extraction_method == "ocr_enhanced"
    ]

    average_ocr_confidence = None
    if ocr_confidences:
        average_ocr_confidence = round(sum(ocr_confidences) / len(ocr_confidences), 4)

    has_some_text = any(p.text.strip() for p in pages)

    return ProcessingSummary(
        total_pages=total_pages,
        native_text_pages=native_text_pages,
        ocr_pages=ocr_pages,
        enhanced_pages=enhanced_pages,
        low_confidence_pages=low_confidence_pages,
        average_ocr_confidence=average_ocr_confidence,
        ready_for_retrieval=has_some_text,
    )


def save_extraction_output(result: DocumentExtractionResult) -> str:
    out_path = OUTPUTS_DIR / f"{result.document_id}_extraction.json"

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result.model_dump(), f, ensure_ascii=False, indent=2)

    return str(out_path)


def process_document_from_upload(upload_file) -> dict:
    document_id, raw_path = save_upload_to_disk(upload_file)

    ext = raw_path.suffix.lower()

    if ext == ".pdf":
        pages = process_pdf(raw_path, document_id)
    elif ext == ".docx":
        pages = process_docx(raw_path)
    elif ext == ".txt":
        pages = process_txt(raw_path)
    elif ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]:
        pages = process_image_file(raw_path, document_id)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    structured_data = extract_structured_data(
        document_id=document_id,
        filename=raw_path.name,
        pages=pages,
    )

    summary = build_processing_summary(pages)

    result = DocumentExtractionResult(
        document_id=document_id,
        filename=raw_path.name,
        file_type=ext.replace(".", ""),
        original_path=str(raw_path),
        processing_summary=summary,
        pages=pages,
        structured_data=structured_data,
    )

    output_path = save_extraction_output(result)

    response = result.model_dump()
    response["output_json_path"] = output_path

    return response
