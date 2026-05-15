import re
from typing import List, Dict, Any
from .schemas import EvidenceChunk


def detect_language_hint(text: str) -> str:
    bangla_chars = sum(1 for ch in text if "\u0980" <= ch <= "\u09FF")
    latin_chars = sum(1 for ch in text if ch.isalpha() and ch.isascii())

    if bangla_chars > 20 and bangla_chars > latin_chars:
        return "bn"
    if latin_chars > 20:
        return "en"
    if bangla_chars > 0 and latin_chars > 0:
        return "mixed"
    return "unknown"


def clean_text_for_chunking(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text_with_overlap(text: str, max_chars: int = 900, overlap: int = 120) -> List[str]:
    text = clean_text_for_chunking(text)

    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end]

        boundary_candidates = [
            chunk.rfind(". "),
            chunk.rfind("? "),
            chunk.rfind("! "),
            chunk.rfind("\n"),
            chunk.rfind("। "),  
        ]
        boundary = max(boundary_candidates)

        if boundary > max_chars * 0.55:
            end = start + boundary + 1
            chunk = text[start:end]

        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(0, end - overlap)

    return chunks


def build_chunks_from_extraction(extraction_result: Dict[str, Any]) -> List[EvidenceChunk]:
    document_id = extraction_result["document_id"]
    filename = extraction_result["filename"]

    chunks: List[EvidenceChunk] = []

    for page in extraction_result.get("pages", []):
        page_number = page["page_number"]
        text = page.get("text", "") or ""

        text_chunks = split_text_with_overlap(text)

        for idx, chunk_text in enumerate(text_chunks):
            chunk_id = f"{document_id}_p{page_number}_c{idx}"

            chunks.append(
                EvidenceChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    filename=filename,
                    page_number=page_number,
                    text=chunk_text,
                    extraction_method=page.get("extraction_method", "unknown"),
                    page_confidence=float(page.get("confidence", 0.0)),
                    quality_flags=page.get("quality_flags", []) or [],
                    language_hint=detect_language_hint(chunk_text),
                )
            )

    return chunks