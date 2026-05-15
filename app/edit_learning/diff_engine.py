import difflib
import re
from typing import Dict, List


def compact(text: str, limit: int = 700) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def compute_unified_diff(original_text: str, edited_text: str) -> str:
    original_lines = original_text.splitlines()
    edited_lines = edited_text.splitlines()
    return "\n".join(
        difflib.unified_diff(
            original_lines,
            edited_lines,
            fromfile="original_draft",
            tofile="edited_draft",
            lineterm="",
        )
    )


def changed_line_pairs(original_text: str, edited_text: str) -> List[Dict[str, str]]:
    matcher = difflib.SequenceMatcher(
        None,
        original_text.splitlines(),
        edited_text.splitlines(),
    )

    pairs: List[Dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        before = "\n".join(original_text.splitlines()[i1:i2])
        after = "\n".join(edited_text.splitlines()[j1:j2])
        pairs.append(
            {
                "change_type": tag,
                "before": compact(before),
                "after": compact(after),
            }
        )
    return pairs[:12]


def summarize_edit(original_text: str, edited_text: str) -> Dict[str, object]:
    return {
        "original_chars": len(original_text),
        "edited_chars": len(edited_text),
        "unified_diff": compute_unified_diff(original_text, edited_text)[:6000],
        "changed_pairs": changed_line_pairs(original_text, edited_text),
    }
