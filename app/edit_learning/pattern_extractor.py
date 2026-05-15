import json
import re
from typing import Any, Dict, Iterable, List

from app.llm.ollama_client import OllamaError, ollama_json_generate

from .schemas import EditPattern


ALLOWED_CATEGORIES = {
    "tone",
    "structure",
    "legal_caution",
    "grounding",
    "formatting",
    "terminology",
    "detail_level",
    "missing_section",
    "other",
}


def clamp_confidence(value: Any, default: float = 0.75) -> float:
    try:
        return round(min(max(float(value), 0.0), 1.0), 4)
    except (TypeError, ValueError):
        return default


def clean_example(text: Any) -> str:
    text = str(text or "")
    text = re.sub(r"<\|[^>]+?\|>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:700]


def pattern_from_dict(item: Dict[str, Any], draft_type: str) -> EditPattern | None:
    category = str(item.get("category", "other")).strip()
    if category not in ALLOWED_CATEGORIES:
        category = "other"

    rule = re.sub(r"\s+", " ", str(item.get("rule", ""))).strip()
    if len(rule) < 18:
        return None

    applies_to = item.get("applies_to") or [draft_type]
    if not isinstance(applies_to, list):
        applies_to = [draft_type]

    return EditPattern(
        category=category,
        rule=rule,
        confidence=clamp_confidence(item.get("confidence")),
        example_before=clean_example(item.get("example_before", "")),
        example_after=clean_example(item.get("example_after", "")),
        applies_to=[str(value) for value in applies_to if str(value).strip()],
    )


def make_prompt(
    original_text: str,
    edited_text: str,
    diff_summary: Dict[str, Any],
    draft_type: str,
    operator_note: str | None,
) -> str:
    return f"""
You are analyzing how an operator edited an AI-generated legal-style draft.

Task:
Extract reusable drafting preferences from the edit.

Rules:
- Do not extract case-specific facts as reusable rules.
- Do not treat operator-added factual content as true unless it appears in source evidence.
- Focus on style, structure, caution level, citation behavior, terminology, formatting, and detail level.
- Return JSON only.

Categories:
- tone
- structure
- legal_caution
- grounding
- formatting
- terminology
- detail_level
- missing_section
- other

Return:
{{
  "patterns": [
    {{
      "category": "...",
      "rule": "...",
      "confidence": 0.0,
      "example_before": "...",
      "example_after": "...",
      "applies_to": ["{draft_type}"]
    }}
  ]
}}

Draft type: {draft_type}
Operator note: {operator_note or "none"}

Diff summary:
{json.dumps(diff_summary, ensure_ascii=False, indent=2)}

Original draft excerpt:
{original_text[:3000]}

Edited draft excerpt:
{edited_text[:3000]}
""".strip()


def fallback_patterns(original_text: str, edited_text: str, draft_type: str) -> List[EditPattern]:
    patterns: List[EditPattern] = []
    original_lower = original_text.lower()
    edited_lower = edited_text.lower()

    cautious_terms = ["suggest", "appears", "may indicate", "possible", "does not establish"]
    definitive_terms = ["breached", "violated", "liable", "must pay", "failed to", "has not paid", "unpaid"]
    if any(term in edited_lower for term in cautious_terms) and any(
        term in original_lower for term in definitive_terms
    ):
        patterns.append(
            EditPattern(
                category="legal_caution",
                rule=(
                    "Avoid definitive legal conclusions unless directly supported by cited evidence; "
                    "prefer cautious language such as 'appears', 'may indicate', or 'the documents suggest'."
                ),
                confidence=0.78,
                example_before=clean_example(original_text[:400]),
                example_after=clean_example(edited_text[:400]),
                applies_to=[draft_type],
            )
        )

    if "open questions" in edited_lower and "open questions" not in original_lower:
        patterns.append(
            EditPattern(
                category="missing_section",
                rule="Include an Open Questions section for unclear OCR, missing evidence, or unsupported inferences.",
                confidence=0.82,
                example_before="No Open Questions section was present.",
                example_after="Open Questions section added.",
                applies_to=[draft_type],
            )
        )

    ignored_heading_terms = ("operator refinement", "operator note", "সংশোধন")
    edited_headings = [
        heading
        for heading in re.findall(r"^#{1,3}\s+(.+)$", edited_text, flags=re.MULTILINE)
        if not any(term in heading.lower() for term in ignored_heading_terms)
    ]
    original_headings = [
        heading
        for heading in re.findall(r"^#{1,3}\s+(.+)$", original_text, flags=re.MULTILINE)
        if not any(term in heading.lower() for term in ignored_heading_terms)
    ]
    if len(edited_headings) >= 3 and edited_headings != original_headings:
        patterns.append(
            EditPattern(
                category="structure",
                rule=f"Prefer this section order for {draft_type}: {', '.join(edited_headings[:8])}.",
                confidence=0.72,
                example_before=clean_example(", ".join(original_headings[:8])),
                example_after=clean_example(", ".join(edited_headings[:8])),
                applies_to=[draft_type],
            )
        )

    original_citations = len(re.findall(r"\[E\d+\]", original_text))
    edited_citations = len(re.findall(r"\[E\d+\]", edited_text))
    if edited_citations > original_citations:
        patterns.append(
            EditPattern(
                category="grounding",
                rule="Cite every factual paragraph and key bullet with evidence IDs rather than citing only the evidence table.",
                confidence=0.74,
                example_before=f"{original_citations} evidence citations",
                example_after=f"{edited_citations} evidence citations",
                applies_to=[draft_type],
            )
        )

    if re.search(r"[\u0980-\u09FF]", edited_text) and not re.search(r"[\u0980-\u09FF]", original_text):
        patterns.append(
            EditPattern(
                category="formatting",
                rule="For bilingual drafts, pair concise English with Bangla summaries under the same major sections.",
                confidence=0.76,
                example_before="English-only draft.",
                example_after="Bilingual English and Bangla draft.",
                applies_to=[draft_type],
            )
        )

    return patterns


def extract_patterns(
    original_text: str,
    edited_text: str,
    diff_summary: Dict[str, Any],
    draft_type: str,
    operator_note: str | None = None,
) -> List[EditPattern]:
    prompt = make_prompt(
        original_text=original_text,
        edited_text=edited_text,
        diff_summary=diff_summary,
        draft_type=draft_type,
        operator_note=operator_note,
    )

    try:
        payload = ollama_json_generate(
            system=(
                "You extract reusable operator drafting preferences from edits. "
                "Never convert document-specific facts into reusable memory."
            ),
            prompt=prompt,
            temperature=0.0,
            max_tokens=1800,
        )
        patterns = [
            pattern
            for item in payload.get("patterns", [])
            if isinstance(item, dict)
            for pattern in [pattern_from_dict(item, draft_type)]
            if pattern is not None
        ]
    except (OllamaError, Exception):
        patterns = []

    fallback = fallback_patterns(original_text, edited_text, draft_type)
    existing_keys = {(pattern.category, pattern.rule.lower()) for pattern in patterns}
    for pattern in fallback:
        key = (pattern.category, pattern.rule.lower())
        if key not in existing_keys:
            patterns.append(pattern)
            existing_keys.add(key)

    return patterns
