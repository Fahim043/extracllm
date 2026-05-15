from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.retrieval.schemas import RetrievedEvidence


class DraftGenerateRequest(BaseModel):
    query: str = "Generate a first-pass case fact summary from the available evidence."
    document_id: Optional[str] = None
    draft_type: str = "case_fact_summary"
    language: str = "bilingual"
    top_k: int = Field(default=8, ge=1, le=20)
    use_learning: bool = True


class CitationAudit(BaseModel):
    cited_evidence_ids: List[str] = Field(default_factory=list)
    uncited_evidence_ids: List[str] = Field(default_factory=list)
    unknown_citations: List[str] = Field(default_factory=list)
    citation_count: int = 0


class DraftResponse(BaseModel):
    draft_id: str
    document_id: Optional[str]
    draft_type: str
    query: str
    language: str
    draft_markdown: str
    evidence: List[RetrievedEvidence]
    used_preferences: List[Dict[str, Any]] = Field(default_factory=list)
    citation_audit: CitationAudit
    original_draft_path: str
    metadata_path: str
    created_at: str
    unsupported_claim_policy: str
