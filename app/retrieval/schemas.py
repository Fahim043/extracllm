from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class EvidenceChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    text: str
    extraction_method: str
    page_confidence: float
    quality_flags: List[str] = Field(default_factory=list)
    language_hint: str = "unknown"


class RetrievalRequest(BaseModel):
    query: str
    document_id: Optional[str] = None
    top_k: int = 5


class RetrievedEvidence(BaseModel):
    evidence_id: str
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    text: str
    score: float
    extraction_method: str
    page_confidence: float
    quality_flags: List[str] = Field(default_factory=list)


class RetrievalResponse(BaseModel):
    query: str
    document_id: Optional[str]
    evidence: List[RetrievedEvidence]