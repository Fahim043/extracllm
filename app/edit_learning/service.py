import json
from pathlib import Path
from typing import Optional

from app.config import DRAFTS_DIR

from .diff_engine import summarize_edit
from .pattern_extractor import extract_patterns
from .preference_store import update_memory
from .schemas import EditLearningRequest, EditLearningResponse


def load_draft_metadata(draft_id: str) -> dict:
    metadata_path = DRAFTS_DIR / f"{draft_id}_metadata.json"
    if not metadata_path.exists():
        return {}
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def learn_from_edit(draft_id: str, request: EditLearningRequest) -> EditLearningResponse:
    original_path = DRAFTS_DIR / f"{draft_id}_original.md"
    if not original_path.exists():
        raise FileNotFoundError(f"Original draft not found for {draft_id}")

    original_text = original_path.read_text(encoding="utf-8")
    edited_path = DRAFTS_DIR / f"{draft_id}_edited.md"
    edited_path.write_text(request.edited_text, encoding="utf-8")

    metadata = load_draft_metadata(draft_id)
    draft_type = request.draft_type or metadata.get("draft_type", "case_fact_summary")
    document_id: Optional[str] = metadata.get("document_id")

    diff_summary = summarize_edit(original_text, request.edited_text)
    patterns = extract_patterns(
        original_text=original_text,
        edited_text=request.edited_text,
        diff_summary=diff_summary,
        draft_type=draft_type,
        operator_note=request.operator_note,
    )

    updated_preferences, edit_event_path = update_memory(
        draft_id=draft_id,
        document_id=document_id,
        draft_type=draft_type,
        original_draft_path=str(original_path),
        edited_draft_path=str(edited_path),
        patterns=patterns,
    )

    return EditLearningResponse(
        draft_id=draft_id,
        learned_patterns=patterns,
        updated_preferences=updated_preferences,
        edit_event_path=edit_event_path,
        edited_draft_path=str(edited_path),
        future_use=(
            "These global preferences are style, structure, caution, and grounding memory. "
            "They will be injected into future draft prompts for later documents without changing source evidence."
        ),
    )
