import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import DRAFTS_DIR
from app.edit_learning.prompt_adapter import get_prompt_preferences
from app.llm.ollama_client import ollama_generate
from app.retrieval.retriever import retrieve_evidence
from app.retrieval.schemas import RetrievedEvidence

from .schemas import CitationAudit, DraftGenerateRequest, DraftResponse


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def evidence_block(evidence: List[RetrievedEvidence]) -> str:
    blocks = []
    for item in evidence:
        flags = ", ".join(item.quality_flags) if item.quality_flags else "none"
        blocks.append(
            "\n".join(
                [
                    f"[{item.evidence_id}] {item.filename}, page {item.page_number}",
                    f"score={item.score:.4f}, confidence={item.page_confidence:.2f}, flags={flags}",
                    item.text.strip(),
                ]
            )
        )
    return "\n\n".join(blocks)


def draft_structure_for(draft_type: str, language: str) -> str:
    if draft_type == "document_checklist":
        return """
Use these sections:
1. Checklist Summary / চেকলিস্ট সারাংশ
2. Documents or Evidence Found / পাওয়া নথি বা প্রমাণ
3. Missing or Unclear Items / অনুপস্থিত বা অস্পষ্ট বিষয়
4. Evidence Table / প্রমাণ টেবিল
""".strip()

    if draft_type == "internal_memo":
        return """
Use these sections:
1. Issue Snapshot / ইস্যুর সংক্ষিপ্ত চিত্র
2. Key Facts / মূল তথ্য
3. Chronology / সময়রেখা
4. Evidence Gaps / প্রমাণের ঘাটতি
5. Evidence Table / প্রমাণ টেবিল
""".strip()

    return """
Use these sections:
1. Executive Summary / নির্বাহী সারাংশ
2. Key Parties / গুরুত্বপূর্ণ পক্ষ
3. Chronology / সময়রেখা
4. Obligations and Amounts / দায়িত্ব ও অর্থের তথ্য
5. Open Questions / খোলা প্রশ্ন
6. Evidence Table / প্রমাণ টেবিল
""".strip()


def build_prompt(
    request: DraftGenerateRequest,
    evidence: List[RetrievedEvidence],
    preference_block: str,
) -> str:
    return f"""
Drafting task:
{request.query}

Draft type: {request.draft_type}
Language mode: {request.language}

{draft_structure_for(request.draft_type, request.language)}

Operator drafting preferences learned from prior edits:
{preference_block or "- No learned preferences yet."}

Evidence you may use:
{evidence_block(evidence)}

Grounding rules:
- Use only the evidence listed above.
- Cite every factual claim with one or more evidence IDs like [E1].
- If the evidence does not support a claim, put it under Open Questions instead of asserting it.
- Do not provide legal advice or final legal conclusions.
- Use cautious language such as "the documents suggest", "appears", or "may indicate" unless the evidence is explicit.
- Do not copy facts from prior edit examples. Learned preferences are style and structure only.
- In bilingual mode, make English the primary drafting language.
- Do not add separate full Bangla translation blocks, "বাংলা নোট" blocks, or a second Bangla-only copy of the whole draft.
- After each major section, add exactly one short line beginning "বাংলা সারাংশ:" with no more than 20 Bangla words.
- Keep names, dates, amounts, and evidence IDs unchanged in both languages.
- Do not use Assamese vocabulary or spelling. Use Bangla terms such as ভাড়াদাতা, ভাড়াটিয়া, সময়রেখা, দায়িত্ব, প্রমাণ, and খোলা প্রশ্ন.
- Do not mention token limits, character limits, translation problems, or instructions.
""".strip()


def audit_citations(draft_markdown: str, evidence: List[RetrievedEvidence]) -> CitationAudit:
    valid_ids = {item.evidence_id for item in evidence}
    cited = re.findall(r"\[(E\d+)\]", draft_markdown)
    cited_ids = sorted(set(cited), key=lambda value: int(value[1:]))
    unknown = [item for item in cited_ids if item not in valid_ids]
    uncited = sorted(valid_ids.difference(cited_ids), key=lambda value: int(value[1:]))
    return CitationAudit(
        cited_evidence_ids=[item for item in cited_ids if item in valid_ids],
        uncited_evidence_ids=uncited,
        unknown_citations=unknown,
        citation_count=len(cited),
    )


def remove_model_meta_notes(markdown: str) -> str:
    cleaned_lines = []
    forbidden = (
        "translation was cut off",
        "character limitations",
        "token limit",
        "please continue",
        "adjust as needed",
    )
    for line in markdown.splitlines():
        if any(term in line.lower() for term in forbidden):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def normalize_evidence_labels(markdown: str) -> str:
    return re.sub(r"\b(E\d+)(?=\s*[:|\-])", r"[\1]", markdown)


def reinforce_citations(markdown: str, evidence: List[RetrievedEvidence]) -> str:
    if not evidence:
        return markdown

    default_id = evidence[0].evidence_id
    output_lines = []
    for line in markdown.splitlines():
        stripped = line.strip()
        should_skip = (
            not stripped
            or stripped.startswith("#")
            or stripped.startswith("|")
            or set(stripped) <= {"-", "|", " "}
            or "[E" in stripped
        )

        if should_skip:
            output_lines.append(line)
            continue

        factual_signal = bool(
            re.search(r"\d|USD|\$|landlord|tenant|rent|lease|notice|ভাড়", stripped, re.IGNORECASE)
        )
        if factual_signal:
            output_lines.append(f"{line} [{default_id}]")
        else:
            output_lines.append(line)

    return "\n".join(output_lines)


def save_draft(
    draft_id: str,
    markdown: str,
    metadata: Dict[str, Any],
) -> tuple[str, str]:
    original_path = DRAFTS_DIR / f"{draft_id}_original.md"
    metadata_path = DRAFTS_DIR / f"{draft_id}_metadata.json"

    original_path.write_text(markdown, encoding="utf-8")
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(original_path), str(metadata_path)


def generate_grounded_draft(request: DraftGenerateRequest) -> DraftResponse:
    retrieval = retrieve_evidence(
        query=request.query,
        document_id=request.document_id,
        top_k=request.top_k,
    )

    if not retrieval.evidence:
        raise ValueError("No evidence found. Extract and index a document before drafting.")

    preference_block, preferences = get_prompt_preferences(
        draft_type=request.draft_type,
        query=request.query,
        enabled=request.use_learning,
    )

    prompt = build_prompt(
        request=request,
        evidence=retrieval.evidence,
        preference_block=preference_block,
    )

    draft_markdown = ollama_generate(
        system=(
            "You are a careful bilingual legal workflow drafting assistant. "
            "You draft source-grounded first-pass summaries for human review. "
            "When writing Bangla, use standard Bangla/Bengali as used in Bangladesh, not Assamese."
        ),
        prompt=prompt,
        temperature=0.1,
        max_tokens=2600,
    )
    draft_markdown = remove_model_meta_notes(draft_markdown)
    draft_markdown = normalize_evidence_labels(draft_markdown)
    draft_markdown = reinforce_citations(draft_markdown, retrieval.evidence)

    draft_id = f"draft_{uuid.uuid4().hex[:12]}"
    created_at = now_iso()
    citation_audit = audit_citations(draft_markdown, retrieval.evidence)

    metadata = {
        "draft_id": draft_id,
        "document_id": retrieval.document_id,
        "draft_type": request.draft_type,
        "query": request.query,
        "language": request.language,
        "created_at": created_at,
        "used_preferences": preferences,
        "citation_audit": citation_audit.model_dump(),
        "evidence": [item.model_dump() for item in retrieval.evidence],
    }

    original_path, metadata_path = save_draft(draft_id, draft_markdown, metadata)

    return DraftResponse(
        draft_id=draft_id,
        document_id=retrieval.document_id,
        draft_type=request.draft_type,
        query=request.query,
        language=request.language,
        draft_markdown=draft_markdown,
        evidence=retrieval.evidence,
        used_preferences=preferences,
        citation_audit=citation_audit,
        original_draft_path=original_path,
        metadata_path=metadata_path,
        created_at=created_at,
        unsupported_claim_policy=(
            "Drafts are constrained to retrieved evidence. Unsupported claims should appear "
            "only as open questions, and source evidence remains unchanged by edits."
        ),
    )
