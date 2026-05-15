import re
from typing import List
from .schemas import (
    ExtractedPage,
    StructuredData,
    ExtractedField,
    SourceRef,
    UnclearSection,
)
from app.config import LOW_OCR_CONFIDENCE
from app.config import ENABLE_LLM_STRUCTURED_EXTRACTION


DATE_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b",
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+day\s+of\s+(?:January|February|March|April|May|June|July|August|September|October|November|December),?\s+\d{4}\b",
]

MONEY_PATTERN = (
    r"(?:USD|BDT|EUR|GBP)\s*[\$৳€£]?\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?"
    r"|[\$৳€£]\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?"
    r"|\b\d{1,3}(?:,\d{3})*(?:\.\d{2})?\s+(?:dollars|taka|bdt)\b"
)

ADDRESS_PATTERN = r"\b\d{1,6}\s+[A-Za-z0-9\s.,'-]+(?:Street|St\.|Road|Rd\.|Avenue|Ave\.|Boulevard|Blvd\.|Lane|Ln\.|Drive|Dr\.|Court|Ct\.)\b"

DOCUMENT_TYPE_KEYWORDS = {
    "lease agreement": "Lease Agreement",
    "notice of default": "Notice of Default",
    "notice to quit": "Notice to Quit",
    "purchase agreement": "Purchase Agreement",
    "affidavit": "Affidavit",
    "addendum": "Addendum",
    "amendment": "Amendment",
    "complaint": "Complaint",
    "summons": "Summons",
    "contract": "Contract",
}

OBLIGATION_KEYWORDS = [
    "shall",
    "must",
    "is required to",
    "are required to",
    "agrees to",
    "agree to",
    "responsible for",
    "obligated to",
    "no later than",
    "within",
]


PARTY_PATTERNS = [
    r"(?:Landlord|Tenant|Buyer|Seller|Borrower|Lender|Plaintiff|Defendant|Employer|Employee)\s*[:\-]\s*([A-Z][A-Za-z0-9\s.,&'-]{2,80})",
    r"between\s+([A-Z][A-Za-z0-9\s.,&'-]{2,80})\s+and\s+([A-Z][A-Za-z0-9\s.,&'-]{2,80})",
]


def compact_quote(text: str, start: int, end: int, window: int = 80) -> str:
    left = max(0, start - window)
    right = min(len(text), end + window)
    quote = text[left:right].replace("\n", " ")
    quote = re.sub(r"\s+", " ", quote).strip()
    return quote


def make_field(
    value: str,
    field_type: str,
    document_id: str,
    filename: str,
    page: ExtractedPage,
    quote: str,
    confidence: float,
) -> ExtractedField:
    return ExtractedField(
        value=value.strip(),
        field_type=field_type,
        confidence=confidence,
        source=SourceRef(
            document_id=document_id,
            filename=filename,
            page_number=page.page_number,
            quote=quote,
            extraction_method=page.extraction_method,
            confidence=page.confidence,
        ),
    )


def dedupe_fields(fields: List[ExtractedField]) -> List[ExtractedField]:
    seen = set()
    unique = []

    for field in fields:
        key = (field.field_type, field.value.lower(), field.source.page_number)
        if key not in seen:
            seen.add(key)
            unique.append(field)

    return unique


def merge_llm_fields(
    existing: StructuredData,
    document_id: str,
    filename: str,
    pages: List[ExtractedPage],
) -> StructuredData:
    if not ENABLE_LLM_STRUCTURED_EXTRACTION:
        return existing

    from .llm_structured_extractor import llm_extract_structured_fields

    llm_fields = llm_extract_structured_fields(
        document_id=document_id,
        filename=filename,
        pages=pages,
    )

    if not llm_fields:
        return existing

    by_type = {
        "party": list(existing.parties),
        "date": list(existing.dates),
        "money_amount": list(existing.money_amounts),
        "address": list(existing.addresses),
        "obligation": list(existing.obligations),
        "document_type": list(existing.document_types),
    }

    for field in llm_fields:
        if field.field_type in by_type:
            by_type[field.field_type].append(field)

    return StructuredData(
        parties=dedupe_fields(by_type["party"]),
        dates=dedupe_fields(by_type["date"]),
        money_amounts=dedupe_fields(by_type["money_amount"]),
        addresses=dedupe_fields(by_type["address"]),
        obligations=dedupe_fields(by_type["obligation"]),
        document_types=dedupe_fields(by_type["document_type"]),
        unclear_sections=existing.unclear_sections,
    )


def extract_dates(document_id: str, filename: str, page: ExtractedPage) -> List[ExtractedField]:
    fields = []

    for pattern in DATE_PATTERNS:
        for match in re.finditer(pattern, page.text, flags=re.IGNORECASE):
            quote = compact_quote(page.text, match.start(), match.end())
            fields.append(
                make_field(
                    value=match.group(0),
                    field_type="date",
                    document_id=document_id,
                    filename=filename,
                    page=page,
                    quote=quote,
                    confidence=min(page.confidence + 0.08, 1.0),
                )
            )

    return fields


def extract_money(document_id: str, filename: str, page: ExtractedPage) -> List[ExtractedField]:
    fields = []

    for match in re.finditer(MONEY_PATTERN, page.text, flags=re.IGNORECASE):
        quote = compact_quote(page.text, match.start(), match.end())
        fields.append(
            make_field(
                value=match.group(0),
                field_type="money_amount",
                document_id=document_id,
                filename=filename,
                page=page,
                quote=quote,
                confidence=min(page.confidence + 0.08, 1.0),
            )
        )

    return fields


def extract_addresses(document_id: str, filename: str, page: ExtractedPage) -> List[ExtractedField]:
    fields = []

    for match in re.finditer(ADDRESS_PATTERN, page.text, flags=re.IGNORECASE):
        quote = compact_quote(page.text, match.start(), match.end())
        fields.append(
            make_field(
                value=match.group(0),
                field_type="address",
                document_id=document_id,
                filename=filename,
                page=page,
                quote=quote,
                confidence=min(page.confidence + 0.05, 1.0),
            )
        )

    return fields


def extract_document_types(document_id: str, filename: str, page: ExtractedPage) -> List[ExtractedField]:
    fields = []
    text_lower = page.text.lower()

    for keyword, label in DOCUMENT_TYPE_KEYWORDS.items():
        idx = text_lower.find(keyword)
        if idx != -1:
            quote = compact_quote(page.text, idx, idx + len(keyword))
            fields.append(
                make_field(
                    value=label,
                    field_type="document_type",
                    document_id=document_id,
                    filename=filename,
                    page=page,
                    quote=quote,
                    confidence=min(page.confidence + 0.1, 1.0),
                )
            )

    return fields


def extract_parties(document_id: str, filename: str, page: ExtractedPage) -> List[ExtractedField]:
    fields = []

    for pattern in PARTY_PATTERNS:
        for match in re.finditer(pattern, page.text, flags=re.IGNORECASE):
            groups = [g for g in match.groups() if g]

            for group in groups:
                cleaned = re.sub(r"\s+", " ", group).strip(" .,\n\t")
                if len(cleaned) < 3:
                    continue

                quote = compact_quote(page.text, match.start(), match.end())
                fields.append(
                    make_field(
                        value=cleaned,
                        field_type="party",
                        document_id=document_id,
                        filename=filename,
                        page=page,
                        quote=quote,
                        confidence=min(page.confidence + 0.05, 1.0),
                    )
                )

    return fields


def extract_obligations(document_id: str, filename: str, page: ExtractedPage) -> List[ExtractedField]:
    fields = []

    # Split into sentence-like segments.
    sentences = re.split(r"(?<=[.!?])\s+|\n+", page.text)

    for sentence in sentences:
        clean = re.sub(r"\s+", " ", sentence).strip()
        if len(clean) < 25:
            continue

        lower = clean.lower()
        if any(keyword in lower for keyword in OBLIGATION_KEYWORDS):
            fields.append(
                make_field(
                    value=clean[:500],
                    field_type="obligation",
                    document_id=document_id,
                    filename=filename,
                    page=page,
                    quote=clean[:500],
                    confidence=max(min(page.confidence, 0.95), 0.4),
                )
            )

    return fields


def extract_unclear_sections(pages: List[ExtractedPage]) -> List[UnclearSection]:
    unclear = []

    for page in pages:
        if page.confidence < LOW_OCR_CONFIDENCE or "manual_review_required" in page.quality_flags:
            preview = re.sub(r"\s+", " ", page.text[:300]).strip()
            unclear.append(
                UnclearSection(
                    page_number=page.page_number,
                    reason="Low OCR/extraction confidence; manual review recommended",
                    text_preview=preview,
                    confidence=page.confidence,
                )
            )

    return unclear


def extract_structured_data(
    document_id: str,
    filename: str,
    pages: List[ExtractedPage],
) -> StructuredData:
    parties = []
    dates = []
    money_amounts = []
    addresses = []
    obligations = []
    document_types = []

    for page in pages:
        if not page.text.strip():
            continue

        parties.extend(extract_parties(document_id, filename, page))
        dates.extend(extract_dates(document_id, filename, page))
        money_amounts.extend(extract_money(document_id, filename, page))
        addresses.extend(extract_addresses(document_id, filename, page))
        obligations.extend(extract_obligations(document_id, filename, page))
        document_types.extend(extract_document_types(document_id, filename, page))

    structured = StructuredData(
        parties=dedupe_fields(parties),
        dates=dedupe_fields(dates),
        money_amounts=dedupe_fields(money_amounts),
        addresses=dedupe_fields(addresses),
        obligations=dedupe_fields(obligations),
        document_types=dedupe_fields(document_types),
        unclear_sections=extract_unclear_sections(pages),
    )

    return merge_llm_fields(
        existing=structured,
        document_id=document_id,
        filename=filename,
        pages=pages,
    )
