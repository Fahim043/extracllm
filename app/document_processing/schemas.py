from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class PageQuality(BaseModel):
    width: int
    height: int
    blur_score: float
    brightness: float
    contrast: float
    quality_flags: List[str] = Field(default_factory=list)


class ExtractedPage(BaseModel):
    page_number: int
    extraction_method: str
    text: str
    confidence: float
    quality: Optional[PageQuality] = None
    quality_flags: List[str] = Field(default_factory=list)
    processed_image_path: Optional[str] = None


class SourceRef(BaseModel):
    document_id: str
    filename: str
    page_number: int
    quote: str
    extraction_method: str
    confidence: float
    quote_validated: bool = True
    validation_method: str = "direct_extraction"


class ExtractedField(BaseModel):
    value: str
    field_type: str
    confidence: float
    source: SourceRef


class UnclearSection(BaseModel):
    page_number: int
    reason: str
    text_preview: str
    confidence: float


class StructuredData(BaseModel):
    parties: List[ExtractedField] = Field(default_factory=list)
    dates: List[ExtractedField] = Field(default_factory=list)
    money_amounts: List[ExtractedField] = Field(default_factory=list)
    addresses: List[ExtractedField] = Field(default_factory=list)
    obligations: List[ExtractedField] = Field(default_factory=list)
    document_types: List[ExtractedField] = Field(default_factory=list)
    unclear_sections: List[UnclearSection] = Field(default_factory=list)


class ProcessingSummary(BaseModel):
    total_pages: int
    native_text_pages: int
    ocr_pages: int
    enhanced_pages: int
    low_confidence_pages: List[int]
    average_ocr_confidence: Optional[float]
    ready_for_retrieval: bool


class DocumentExtractionResult(BaseModel):
    document_id: str
    filename: str
    file_type: str
    original_path: str
    processing_summary: ProcessingSummary
    pages: List[ExtractedPage]
    structured_data: StructuredData
