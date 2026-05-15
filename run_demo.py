import json
import os
import re
from pathlib import Path

os.environ.setdefault("EMBEDDING_BACKEND", "hash")

from app.config import SAMPLE_OUTPUTS_DIR
from app.document_processing.processor import process_document_from_upload
from app.drafting.generator import generate_grounded_draft
from app.drafting.schemas import DraftGenerateRequest
from app.edit_learning.schemas import EditLearningRequest
from app.edit_learning.service import learn_from_edit
from app.retrieval.chunker import build_chunks_from_extraction
from app.retrieval.retriever import retrieve_evidence
from app.retrieval.vector_store import index_chunks


ROOT = Path(__file__).resolve().parent
SAMPLE_PATH = ROOT / "samples" / "sample_lease_notice.txt"


class LocalUpload:
    def __init__(self, path: Path):
        self.filename = path.name
        self.file = path.open("rb")

    def close(self):
        self.file.close()


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def make_operator_edit(markdown: str) -> str:
    edited = markdown
    edited = re.sub(
        r"\b[Tt]he tenant breached\b",
        "the documents suggest a possible non-payment issue under the lease",
        edited,
    )
    edited = re.sub(
        r"\b[Tt]he tenant failed to pay\b",
        "the ledger appears to show unpaid rent",
        edited,
    )
    edited = re.sub(
        r"\b[Tt]he tenant has not paid\b",
        "the ledger appears to show unpaid rent for",
        edited,
    )

    if "Open Questions" not in edited:
        edited += (
            "\n\n## Open Questions / খোলা প্রশ্ন\n"
            "- Confirm whether the handwritten initials beside the May 2 note can be read from the original scan. [E1]\n"
            "- Confirm the exact cure deadline before any final legal conclusion is made. [E1]\n"
        )

    if "documents suggest" not in edited.lower():
        edited += (
            "\n\nThe documents suggest a possible non-payment issue, but the available records do not establish a final legal conclusion. [E1]\n"
            "নথিগুলো সম্ভাব্য বকেয়া ভাড়ার ইঙ্গিত দেয়, তবে চূড়ান্ত সিদ্ধান্তের আগে মূল প্রমাণ যাচাই দরকার। [E1]\n"
        )

    return edited


def quality_metrics(markdown: str) -> dict:
    assertive_phrases = [
        "breached",
        "violated",
        "liable",
        "must pay",
        "failed to pay",
        "defaulted",
    ]
    lower = markdown.lower()
    paragraphs = [line for line in markdown.splitlines() if line.strip() and not line.startswith("#")]
    cited_paragraphs = [line for line in paragraphs if re.search(r"\[E\d+\]", line)]
    coverage = len(cited_paragraphs) / max(len(paragraphs), 1)

    return {
        "assertive_legal_phrase_count": sum(lower.count(phrase) for phrase in assertive_phrases),
        "has_open_questions_section": "open questions" in lower,
        "citation_count": len(re.findall(r"\[E\d+\]", markdown)),
        "cited_paragraphs": len(cited_paragraphs),
        "total_non_heading_lines": len(paragraphs),
        "citation_coverage": round(coverage, 4),
    }


def main() -> None:
    SAMPLE_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    upload = LocalUpload(SAMPLE_PATH)
    try:
        extraction = process_document_from_upload(upload)
    finally:
        upload.close()

    chunks = build_chunks_from_extraction(extraction)
    indexing = index_chunks(chunks)

    query = (
        "Generate a case fact summary with chronology, obligations, rent amounts, "
        "open questions, and cited evidence."
    )
    retrieval = retrieve_evidence(query=query, document_id=extraction["document_id"], top_k=6)

    first_draft = generate_grounded_draft(
        DraftGenerateRequest(
            query=query,
            document_id=extraction["document_id"],
            draft_type="case_fact_summary",
            language="bilingual",
            top_k=6,
            use_learning=False,
        )
    )

    edited_text = make_operator_edit(first_draft.draft_markdown)
    learning = learn_from_edit(
        first_draft.draft_id,
        EditLearningRequest(
            edited_text=edited_text,
            draft_type="case_fact_summary",
            operator_note="Prefer cautious language, open questions, and bilingual section pairing.",
        ),
    )

    second_draft = generate_grounded_draft(
        DraftGenerateRequest(
            query=query,
            document_id=extraction["document_id"],
            draft_type="case_fact_summary",
            language="bilingual",
            top_k=6,
            use_learning=True,
        )
    )

    evaluation = {
        "document_id": extraction["document_id"],
        "indexing": indexing,
        "retrieved_evidence_count": len(retrieval.evidence),
        "learned_patterns": [item.model_dump() for item in learning.learned_patterns],
        "before_learning": quality_metrics(first_draft.draft_markdown),
        "after_learning": quality_metrics(second_draft.draft_markdown),
        "after_citation_audit": second_draft.citation_audit.model_dump(),
    }

    write_json(SAMPLE_OUTPUTS_DIR / "demo_extraction.json", extraction)
    write_json(SAMPLE_OUTPUTS_DIR / "demo_retrieval.json", retrieval.model_dump())
    write_json(SAMPLE_OUTPUTS_DIR / "demo_edit_learning.json", learning.model_dump())
    write_json(SAMPLE_OUTPUTS_DIR / "evaluation_results.json", evaluation)
    (SAMPLE_OUTPUTS_DIR / "demo_draft_before.md").write_text(
        first_draft.draft_markdown,
        encoding="utf-8",
    )
    (SAMPLE_OUTPUTS_DIR / "demo_operator_edit.md").write_text(
        edited_text,
        encoding="utf-8",
    )
    (SAMPLE_OUTPUTS_DIR / "demo_draft_after.md").write_text(
        second_draft.draft_markdown,
        encoding="utf-8",
    )

    print("Demo complete")
    print(f"Document ID: {extraction['document_id']}")
    print(f"Chunks indexed: {indexing.get('indexed_chunks')}")
    print(f"Evidence retrieved: {len(retrieval.evidence)}")
    print(f"Learned patterns: {len(learning.learned_patterns)}")
    print(f"Outputs: {SAMPLE_OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
