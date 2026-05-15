from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EditLearningRequest(BaseModel):
    edited_text: str
    draft_type: str = "case_fact_summary"
    operator_note: Optional[str] = None


class EditPattern(BaseModel):
    category: str
    rule: str
    confidence: float = Field(ge=0.0, le=1.0)
    example_before: str = ""
    example_after: str = ""
    applies_to: List[str] = Field(default_factory=list)


class StoredPreference(BaseModel):
    id: str
    scope: str = "global"
    category: str
    rule: str
    confidence: float
    times_observed: int = 1
    first_seen: str
    last_seen: str
    applies_to: List[str] = Field(default_factory=list)
    source_document_ids: List[str] = Field(default_factory=list)
    examples: List[Dict[str, str]] = Field(default_factory=list)


class EditLearningResponse(BaseModel):
    draft_id: str
    learned_patterns: List[EditPattern]
    updated_preferences: List[StoredPreference]
    edit_event_path: str
    edited_draft_path: str
    future_use: str
