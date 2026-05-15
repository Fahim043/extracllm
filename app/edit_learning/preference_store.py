import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from app.config import EDIT_MEMORY_DIR

from .schemas import EditPattern, StoredPreference


PREFERENCES_PATH = EDIT_MEMORY_DIR / "preferences.json"
EXAMPLES_PATH = EDIT_MEMORY_DIR / "edit_examples.jsonl"
EVENTS_PATH = EDIT_MEMORY_DIR / "edit_events.jsonl"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_rule(rule: str) -> str:
    return re.sub(r"[^a-z0-9\u0980-\u09FF]+", " ", rule.lower()).strip()


def token_set(rule: str) -> set[str]:
    return set(normalize_rule(rule).split())


def similarity(left: str, right: str) -> float:
    left_tokens = token_set(left)
    right_tokens = token_set(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def ensure_store_files() -> None:
    EDIT_MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    if not PREFERENCES_PATH.exists():
        PREFERENCES_PATH.write_text(
            json.dumps({"global_preferences": []}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def load_preferences() -> List[StoredPreference]:
    ensure_store_files()
    data = json.loads(PREFERENCES_PATH.read_text(encoding="utf-8"))
    return [
        StoredPreference(**item)
        for item in data.get("global_preferences", [])
        if isinstance(item, dict)
    ]


def write_preferences(preferences: List[StoredPreference]) -> None:
    PREFERENCES_PATH.write_text(
        json.dumps(
            {"global_preferences": [item.model_dump() for item in preferences]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def merge_applies_to(existing: List[str], incoming: List[str]) -> List[str]:
    merged = []
    for value in existing + incoming:
        value = value.strip()
        if value and value not in merged:
            merged.append(value)
    return merged


def merge_unique(existing: List[str], incoming: List[str]) -> List[str]:
    merged = list(existing)
    for value in incoming:
        if value and value not in merged:
            merged.append(value)
    return merged


def merge_pattern(
    preferences: List[StoredPreference],
    pattern: EditPattern,
    document_id: str | None,
) -> StoredPreference:
    timestamp = now_iso()
    best_match = None
    best_score = 0.0

    for preference in preferences:
        if preference.category != pattern.category:
            continue
        score = similarity(preference.rule, pattern.rule)
        if score > best_score:
            best_score = score
            best_match = preference

    example = {
        "before": pattern.example_before[:500],
        "after": pattern.example_after[:500],
    }

    if best_match and best_score >= 0.55:
        total = best_match.times_observed + 1
        best_match.confidence = round(
            ((best_match.confidence * best_match.times_observed) + pattern.confidence) / total,
            4,
        )
        best_match.times_observed = total
        best_match.last_seen = timestamp
        best_match.applies_to = merge_applies_to(best_match.applies_to, pattern.applies_to)
        best_match.source_document_ids = merge_unique(
            best_match.source_document_ids,
            [document_id] if document_id else [],
        )
        if example not in best_match.examples:
            best_match.examples = (best_match.examples + [example])[-5:]
        return best_match

    preference = StoredPreference(
        id=f"pref_{uuid.uuid4().hex[:8]}",
        scope="global",
        category=pattern.category,
        rule=pattern.rule,
        confidence=pattern.confidence,
        times_observed=1,
        first_seen=timestamp,
        last_seen=timestamp,
        applies_to=pattern.applies_to,
        source_document_ids=[document_id] if document_id else [],
        examples=[example],
    )
    preferences.append(preference)
    return preference


def append_jsonl(path: Path, payload: Dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def update_memory(
    draft_id: str,
    document_id: str | None,
    draft_type: str,
    original_draft_path: str,
    edited_draft_path: str,
    patterns: List[EditPattern],
) -> Tuple[List[StoredPreference], str]:
    ensure_store_files()
    preferences = load_preferences()

    updated = [merge_pattern(preferences, pattern, document_id) for pattern in patterns]
    write_preferences(preferences)

    for pattern in patterns:
        append_jsonl(
            EXAMPLES_PATH,
            {
                "category": pattern.category,
                "before": pattern.example_before,
                "after": pattern.example_after,
                "draft_type": draft_type,
                "confidence": pattern.confidence,
            },
        )

    event = {
        "draft_id": draft_id,
        "document_id": document_id,
        "draft_type": draft_type,
        "timestamp": now_iso(),
        "original_draft_path": original_draft_path,
        "edited_draft_path": edited_draft_path,
        "patterns_extracted": [item.id for item in updated],
    }
    append_jsonl(EVENTS_PATH, event)

    return updated, str(EVENTS_PATH)
