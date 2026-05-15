from typing import Any, Dict, List, Tuple

from .preference_store import load_preferences


def preference_score(preference: Dict[str, Any], draft_type: str, query: str) -> float:
    applies_to = preference.get("applies_to") or []
    score = float(preference.get("confidence", 0.0))
    score += min(int(preference.get("times_observed", 1)), 5) * 0.04

    if draft_type in applies_to or "all" in applies_to:
        score += 0.25

    rule_lower = preference.get("rule", "").lower()
    query_lower = query.lower()
    for token in ["citation", "evidence", "open question", "chronology", "bangla", "cautious"]:
        if token in query_lower and token in rule_lower:
            score += 0.1

    return score


def get_prompt_preferences(
    draft_type: str,
    query: str,
    enabled: bool = True,
    limit: int = 8,
) -> Tuple[str, List[Dict[str, Any]]]:
    if not enabled:
        return "", []

    preferences = [item.model_dump() for item in load_preferences()]
    ranked = sorted(
        preferences,
        key=lambda preference: preference_score(preference, draft_type, query),
        reverse=True,
    )
    selected = ranked[:limit]

    lines = []
    for idx, preference in enumerate(selected, start=1):
        lines.append(
            f"{idx}. ({preference['category']}, confidence {preference['confidence']:.2f}) "
            f"{preference['rule']}"
        )

    return "\n".join(lines), selected
