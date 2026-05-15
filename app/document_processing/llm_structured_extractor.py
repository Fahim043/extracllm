import re
from typing import Any, Dict, Iterable, List, Optional

from app.llm.ollama_client import OllamaError, ollama_json_generate

from .schemas import ExtractedField, ExtractedPage, SourceRef
from .structured_extractor import compact_quote


SUPPORTED_FIELD_TYPES = {
    "party",
    "date",
    "money_amount",
    "address",
    "obligation",
    "document_type",
}


def normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def find_source_quote(page_text: str, quote: str, value: str) -> tuple[Optional[str], str]:
    normalized_page = normalize_for_match(page_text)
    normalized_quote = normalize_for_match(quote)
    normalized_value = normalize_for_match(value)

    if normalized_quote and normalized_quote in normalized_page:
        return quote.strip(), "llm_quote_exact"

    if normalized_value:
        value_index = normalized_page.find(normalized_value)
        if value_index != -1:
            raw_index = page_text.lower().find(value.lower())
            if raw_index == -1:
                raw_index = 0
            return compact_quote(page_text, raw_index, raw_index + len(value)), "llm_value_match"

    return None, "llm_quote_unverified"


def make_llm_prompt(pages: List[ExtractedPage]) -> str:
    page_blocks = []
    for page in pages:
        text = page.text[:4000]
        page_blocks.append(
            f"PAGE {page.page_number} | confidence={page.confidence} | method={page.extraction_method}\n{text}"
        )

    return f"""
Extract reusable structured fields from the document pages below.

Return JSON only with this schema:
{{
  "fields": [
    {{
      "field_type": "party | date | money_amount | address | obligation | document_type",
      "value": "short normalized value",
      "page_number": 1,
      "source_quote": "exact short quote from the page supporting the value",
      "confidence": 0.0
    }}
  ]
}}

Rules:
- Use only facts stated in the pages.
- Every field must include a short quote copied from the source page.
- Do not infer legal conclusions.
- For unclear OCR, lower confidence.
- Preserve Bangla text where it appears.

Document pages:
{chr(10).join(page_blocks)}
""".strip()


def iter_candidates(payload: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    fields = payload.get("fields", [])
    if isinstance(fields, list):
        for item in fields:
            if isinstance(item, dict):
                yield item


def llm_extract_structured_fields(
    document_id: str,
    filename: str,
    pages: List[ExtractedPage],
) -> List[ExtractedField]:
    text_pages = [page for page in pages if page.text.strip()]
    if not text_pages:
        return []

    prompt = make_llm_prompt(text_pages)

    try:
        payload = ollama_json_generate(
            system=(
                "You are a careful legal document extraction engine. "
                "Extract only source-supported fields and return valid JSON."
            ),
            prompt=prompt,
            temperature=0.0,
            max_tokens=1800,
        )
    except (OllamaError, Exception):
        return []

    page_by_number = {page.page_number: page for page in text_pages}
    extracted: List[ExtractedField] = []

    for item in iter_candidates(payload):
        field_type = str(item.get("field_type", "")).strip()
        if field_type not in SUPPORTED_FIELD_TYPES:
            continue

        value = str(item.get("value", "")).strip()
        source_quote = str(item.get("source_quote", "")).strip()
        if not value:
            continue

        try:
            page_number = int(item.get("page_number"))
        except (TypeError, ValueError):
            continue

        page = page_by_number.get(page_number)
        if not page:
            continue

        validated_quote, validation_method = find_source_quote(
            page_text=page.text,
            quote=source_quote,
            value=value,
        )
        if not validated_quote:
            continue

        try:
            llm_confidence = float(item.get("confidence", 0.7))
        except (TypeError, ValueError):
            llm_confidence = 0.7

        extracted.append(
            ExtractedField(
                value=value,
                field_type=field_type,
                confidence=round(min(max(llm_confidence, 0.0), page.confidence, 1.0), 4),
                source=SourceRef(
                    document_id=document_id,
                    filename=filename,
                    page_number=page.page_number,
                    quote=validated_quote,
                    extraction_method=page.extraction_method,
                    confidence=page.confidence,
                    quote_validated=True,
                    validation_method=validation_method,
                ),
            )
        )

    return extracted
